"""Compose real Mol input handling with SDK JobService and durable delivery."""

from __future__ import annotations

import asyncio
import base64
from contextlib import AsyncExitStack, asynccontextmanager
import hashlib
import json
from pathlib import Path
import time
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from typing import TYPE_CHECKING
from urllib.parse import urlsplit

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives.serialization import Encoding, PrivateFormat, PublicFormat, NoEncryption
from provider_core.adapters.nmr.v1.signing import SigningIdentity
from provider_core.api import ProviderAPI
from provider_core.api_config import ApiPublicationMaterial
from provider_core.attempt_record import AcknowledgedAttempt, TerminalOperation
from provider_core.delivery_client import DeliveryEndpoint
from provider_core.delivery_store import DeliveryOutcome, DeliveryQueue, QueueLimits
from provider_core.diagnostic_reporting import ReportingSettings
from provider_core.execution import ConditionRecovery, ObservationRecovery
from provider_core.interpreter_settings import InterpreterSettings
from provider_core.job_service import HostFailurePolicy, JobOffering, JobService, JobServicePolicy
from provider_core.ownership import LiveAttemptLimits
from provider_core.shared_delivery_client import SharedDeliveryClient
from provider_core.shared_delivery_ipc import SharedDeliveryInbox, SharedDeliverySocket
from provider_core.transport import HttpResponse
from provider_core.validation.upstream.nmr.v1.attempt_request import read_fail_body
from provider_core.validation.upstream.nmr.v1.hello import AnalysisOffering

from application import Session
from job_input import JobInput
from job_input_fixtures import AcquiredSources, JobInputCase
from wire import PredictionResult

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Callable

    from httpx import Request


class ScriptedProviderTransport:
    """Answer SDK API exchanges from one bounded, in-process Job fixture."""

    def __init__(self, service_fixture: ServiceFixture) -> None:
        """Bind one controlled API fixture without replacing SDK behavior."""
        self.service_fixture = service_fixture
        self.last_failure: BaseException | None = None
        self.exchange_seconds: float = 1
        self.retirement_seconds: float = 1
        self.retirement_confirmed: bool = True
        self.pending_owner: object | None = None

    async def exchange(
        self,
        signed_request: Request,
        *,
        maximum_bytes: int,
        owner: object | None = None,
    ) -> HttpResponse:
        del maximum_bytes, owner

        if not (signed_request.headers.get("signature-input") and signed_request.headers.get("signature")):
            raise AssertionError("ProviderAPI did not sign its controlled request.")

        self.service_fixture.signed_routes.append((signed_request.method, urlsplit(str(signed_request.url)).path))
        request_path = urlsplit(str(signed_request.url)).path
        request_body = signed_request.content

        if request_path.endswith("/hello"):
            response_fields = {
                "schema_id": "nmr.provider.hello_response.v1",
                "provider_ref": self.service_fixture.provider_ref,
                "accepted_at": "2026-12-04T00:00:00Z",
            }
        elif request_path.endswith("/jobs"):
            response_fields = self.service_fixture.feed_page()
        elif request_path.endswith("/input"):
            job_ref = request_path.split("/")[-2]
            response_fields = self.service_fixture.input_document(job_ref)
        elif request_path.endswith("/execution-attempts/start"):
            request_fields = json.loads(request_body)
            job_ref = request_fields["job_ref"]
            attempt_ref = self.service_fixture.start(job_ref)

            response_fields = {
                "schema_id": "nmr.provider.execution_attempt_start_response.v1",
                "execution_attempt_ref": attempt_ref,
                "job_ref": job_ref,
                "analysis_kind_ref": self.service_fixture.analysis_kind_ref,
                "provider_ref": self.service_fixture.provider_ref,
                "state": "in_progress",
                "started_at": "2026-12-04T00:00:00Z",
                "replayed": False,
            }
        elif request_path.endswith("/progress"):
            request_fields = json.loads(request_body)
            attempt_ref = request_path.split("/")[-2]

            response_fields = {
                "schema_id": "nmr.provider.execution_attempt_progress_response.v1",
                "execution_attempt_ref": attempt_ref,
                "phase": request_fields["phase"],
                "condition_code": request_fields["condition_code"],
                "updated_at": "2026-12-04T00:00:00Z",
            }
        elif "/execution-attempts/" in request_path:
            attempt_ref = request_path.split("/")[-1]
            job_ref = self.service_fixture.attempts[attempt_ref]

            response_fields = {
                "schema_id": "nmr.provider.execution_attempt_read_response.v1",
                "execution_attempt_ref": attempt_ref,
                "job_ref": job_ref,
                "state": "in_progress",
                "job_state": "open",
            }
        else:
            raise AssertionError(f"Unexpected controlled ProviderAPI route: {signed_request.method} {request_path}.")

        return HttpResponse(
            200,
            (
                (b"content-type", b"application/json"),
                (b"cache-control", b"no-store"),
                (b"nmr-api-topology", b"dev-local"),
            ),
            json.dumps(response_fields, separators=(",", ":")).encode(),
        )

    async def retire(self, *, owner: object | None = None) -> None:
        del owner
        self.retirement_confirmed = True
        self.pending_owner = None


class ServiceFixture:
    """Supply API facts while SDK signing, validation and lifecycle stay active."""

    api_origin = "https://api.example.test"
    provider_ref = "provider:moldetr-fixture"
    analysis_kind_ref = "mol_from_1h_peaks"

    def __init__(self) -> None:
        self.job_specifications = {
            "job:refused": b"Use the proton spectrum at 400 MHz from 3 to 0 ppm.",
            "job:reported": b"Choose a proton spectrum if these instructions identify one.",
            "job:following": b"For the later analysis, use the proton spectrum at 400 MHz from 3 to 0 ppm.",
        }

        self.reported_problem = "MODEL-REPORTED-CHOICE: the instructions do not choose a proton spectrum."
        self.initial_model_contexts: dict[str, str] = {}
        self.started: list[str] = []
        self.events: list[tuple[str, str]] = []
        self.attempts: dict[str, str] = {}
        self.signed_routes: list[tuple[str, str]] = []
        self.input_documents: list[tuple[str, str]] = []
        self.retained_inputs: list[JobInput] = []
        self.current_job_ref: str | None = None
        self.key = Ed25519PrivateKey.generate()
        self.identity = SigningIdentity(self.api_origin, "credential:fixture", self.key)

    def new_api(self) -> ProviderAPI:
        """Build the SDK API client over the controlled transport."""

        return ProviderAPI(
            self.identity,
            ScriptedProviderTransport(self),
            expected_topology="dev-local",
        )

    def feed_page(self) -> dict[str, object]:
        """Return open Jobs with distinct input byte identities."""
        feed_jobs = []

        for (job_ref, canonical_job_specification) in self.job_specifications.items():
            if job_ref in self.started:
                continue

            feed_jobs.append(
                {
                    "job_ref": job_ref,
                    "input_schema_id": "nmr.job.specification.text.v1",
                    "input_fingerprint": "sha256:" + hashlib.sha256(canonical_job_specification).hexdigest(),
                    "input_byte_length": len(canonical_job_specification),
                    "analysis_kind_ref": self.analysis_kind_ref,
                    "created_at": "2026-12-04T00:00:00Z",
                }
            )

        return {
            "schema_id": "nmr.provider.jobs.list.response.v1",
            "analysis_kind_ref": self.analysis_kind_ref,
            "has_provider_execution_attempt": False,
            "jobs": feed_jobs,
            "next_cursor": None,
        }

    def input_document(self, job_ref: str) -> dict[str, object]:
        """Return the exact source identity read for this Job."""
        canonical_job_specification = self.job_specifications[job_ref]
        input_fingerprint = "sha256:" + hashlib.sha256(canonical_job_specification).hexdigest()

        self.input_documents.append((job_ref, input_fingerprint))

        return {
            "schema_id": "nmr.provider.job_input.read.response.v1",
            "job_ref": job_ref,
            "input_schema_id": "nmr.job.specification.text.v1",
            "input_fingerprint": input_fingerprint,
            "input_byte_length": len(canonical_job_specification),
            "canonical_input_base64": base64.b64encode(canonical_job_specification).decode("ascii"),
        }

    def start(self, job_ref: str) -> str:
        """Record a Job's actual START and return its unique Attempt ref."""
        self.started.append(job_ref)
        self.events.append(("start", job_ref))
        attempt_ref = "execution_attempt:sha256:" + hashlib.sha256(job_ref.encode()).hexdigest()
        self.attempts[attempt_ref] = job_ref

        return attempt_ref

    def model_settings(self, job_ref: str) -> InterpreterSettings:
        ppm_left = 4.0 if job_ref == "job:refused" else 3.0
        service_fixture = self

        class ModelEndpoint:
            def __init__(self) -> None:
                """Track one controlled model visit."""
                self.turns = 0
                self.retirement_confirmed = False
                self.identity = b'{"configuration_id":"fixture","model":"controlled","configuration_sha256":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"}'

            # The SDK ModelEndpoint port supplies messages and tools positionally.
            async def complete(
                self,
                messages: list[dict[str, object]],
                tools: list[dict[str, object]],
                *,
                not_after: float
            ) -> dict[str, object]:
                """Report an obstacle or inspect actual input before selecting it."""

                if not (time.monotonic() < not_after):
                    raise AssertionError("Controlled model response exceeded its admitted deadline.")

                if not (self.retirement_confirmed is False):
                    raise AssertionError("A retired fixture model visit cannot accept another request.")

                self.turns += 1

                if self.turns == 1:
                    service_fixture.initial_model_contexts[job_ref] = json.dumps(messages)

                if job_ref == "job:reported":
                    tool_name = "report_interpretation_problem"
                    tool_arguments = {"explanation": service_fixture.reported_problem}
                elif self.turns == 1:
                    tool_name = "inspect_source"
                    tool_arguments = {"upload_ref": "upload:fixture"}
                else:
                    inspection_message = next(
                        message["content"]
                        for message in messages
                        if (message.get("role") == "tool") and ("representations" in message.get("content", ""))
                    )

                    inventory = json.loads(inspection_message)["value"]
                    tool_name = "prepare_input"

                    tool_arguments = {
                        "selection": {
                            "representation_id": inventory["representations"][0]["id"],
                            "processing": "as_stored",
                            "frequency_mhz": 400.0,
                            "window": {
                                "ppm_left": ppm_left,
                                "ppm_right": 0.0,
                                "sampling": "linear",
                                "padding_before": 0,
                            },
                        },
                        "evidence": {
                            "frequency": "400 MHz",
                            "region": "from 3 to 0 ppm",
                            "interval_quote": "from 3 to 0 ppm",
                        },
                    }

                advertised_tools = {item["function"]["name"] for item in tools}

                if not (tool_name in advertised_tools):
                    raise AssertionError(f"Controlled model selected an unadvertised tool: {tool_name!r}.")

                service_fixture.events.append((tool_name, job_ref))

                return {
                    "role": "assistant",
                    "tool_calls": [
                        {
                            "id": f"fixture-{self.turns}",
                            "type": "function",
                            "function": {"name": tool_name, "arguments": json.dumps(tool_arguments)},
                        }
                    ],
                }

            async def retire(self) -> None:
                """Confirm that this controlled endpoint holds no external resource."""
                self.retirement_confirmed = True

                service_fixture.events.append(("model_retired", job_ref))

        endpoint = ModelEndpoint()

        return InterpreterSettings(
            (lambda **_grant: endpoint,),
            policy={
                "interpretation_budget_seconds": 10,
                "reject_combined_messages_and_tools_over_bytes": 262144,
                "end_model_visit_after_turns": 3,
                "end_model_visit_after_rejections": 2,
                "total_http_attempts_per_turn": 1,
                "connection_timeout_seconds": 1,
                "retain_history_up_to_bytes": 262144,
                "retain_history_up_to_records": 16,
            },
            secrets=(),
        )


class ServiceBoundaryConformanceTests(JobInputCase):
    """Prove local FAIL acceptance and following Job progress together.

    The scripted API uses a generated fixture key; this case makes no HTTPS or
    credential-redaction claim.
    """

    async def test_refusal_is_durably_accepted_before_following_job_succeeds(self) -> None:
        """Run reader refusal, model report and success through the same SDK service."""
        await self.inputs.retire()

        temporary = Path(self.enterContext(TemporaryDirectory()))
        ipc_directory = temporary / "ipc"
        queue_directory = temporary / "outbox"

        ipc_directory.mkdir(mode=0o700)
        queue_directory.mkdir(mode=0o700)
        socket_path = ipc_directory / "delivery.sock"
        queue_limits = QueueLimits(4, 131072, 8, 262144)
        queue = DeliveryQueue(queue_directory, limits=queue_limits)

        self.addCleanup(queue.close)
        stopping = asyncio.Event()
        service_fixture = ServiceFixture()
        local_acceptances: list[DeliveryOutcome] = []
        delivery_failures: list[tuple[type[BaseException], dict[str, object]]] = []

        def on_accepted(outcome: DeliveryOutcome) -> None:
            local_acceptances.append(outcome)
            service_fixture.events.append(("accepted", outcome.job_ref))

            if len(local_acceptances) == len(service_fixture.job_specifications):
                stopping.set()

        def on_delivery_failure(error: BaseException, facts: dict[str, object]) -> None:
            delivery_failures.append((type(error), facts))
            stopping.set()

        inbox = SharedDeliveryInbox(
            queue,
            SharedDeliverySocket(socket_path, None),
            request_seconds=2,
            on_accepted=on_accepted,
            on_failure=on_delivery_failure,
        )

        await inbox.start()
        self.addAsyncCleanup(inbox.close)
        private_key_pem = service_fixture.key.private_bytes(Encoding.PEM, PrivateFormat.PKCS8, NoEncryption())
        public_key_der = service_fixture.key.public_key().public_bytes(Encoding.DER, PublicFormat.SubjectPublicKeyInfo)

        private_signing_credential = (
            json
            .dumps(
                {
                    "schema_id": "nmr.provider.private_signing_credential.v1",
                    "profile": "dev-local",
                    "principal_ref": service_fixture.provider_ref,
                    "credential_ref": "credential:fixture",
                    "algorithm": "ed25519",
                    "public_key_spki_der_b64": base64.b64encode(public_key_der).decode("ascii"),
                    "private_key_pkcs8_pem": private_key_pem.decode("ascii"),
                },
                sort_keys=True,
                separators=(",", ":"),
            )
            .encode()
            + b"\n"
        )

        publication = ApiPublicationMaterial(
            service_fixture.api_origin,
            "dev-local",
            "dev-local",
            service_fixture.provider_ref,
            1,
            1,
            private_signing_credential,
            None,
        )

        delivery_endpoint = DeliveryEndpoint(service_fixture.api_origin, service_fixture.provider_ref, socket_path)

        def new_delivery() -> SharedDeliveryClient:
            return SharedDeliveryClient(delivery_endpoint, publication, exchange_seconds=2, retirement_seconds=1)

        reporting_configuration = ReportingSettings().as_config()

        reporting_configuration["diagnostics"]["job"].append("external")
        reporting = ReportingSettings.from_config(reporting_configuration)
        batches = ServiceBatchOwner(service_fixture)
        input_hosts = []

        @asynccontextmanager
        async def new_input(
            acknowledged: AcknowledgedAttempt,
            *,
            reporting: ReportingSettings,
        ) -> AsyncIterator[tuple[JobInput, float]]:
            job_ref = acknowledged.start.input.job_ref
            service_fixture.current_job_ref = job_ref

            for previous_input in service_fixture.retained_inputs:
                self.assertFalse(previous_input.workspace.directory.exists())

            self.assertTrue(all(host.retired for host in input_hosts))
            self.assertFalse(self.host.retiring)

            uploads = AcquiredSources()
            uploads.job_ref = job_ref

            async with AsyncExitStack() as reader_resources:
                (_, _, reader_host, reader_contribution) = await self.start_input_reader(reader_resources)

                input_hosts.append(reader_host)

                input_owner = JobInput(
                    acknowledged=acknowledged,
                    reporting=reporting,
                    diagnostic_secrets=(),
                    uploads=uploads,
                    host=reader_host,
                    contribution=reader_contribution,
                    operation_policy=self.policy,
                    retirement_seconds=5,
                    expires_at=asyncio.get_running_loop().time() + 60,
                )

                service_fixture.retained_inputs.append(input_owner)

                yield (input_owner, input_owner.workspace.expires_at - 5)

        def new_session() -> Session:
            return Session(
                SimpleNamespace(batches=batches),
                new_interpreter=lambda **settings: service_fixture
                .model_settings(
                    service_fixture.current_job_ref
                )
                .new_interpreter(**settings),
                new_input=new_input,
                diagnostic_secrets=(),
                maximum_feedback_bytes=262144,
                load_reporting=lambda: reporting,
            )

        service = JobService(
            provider_ref=service_fixture.provider_ref,
            offerings=(
                JobOffering(
                    AnalysisOffering(service_fixture.analysis_kind_ref, "Mol input conformance fixture"),
                    self.host,
                    "moldetr-test",
                    "service-conformance",
                    new_session,
                ),
            ),
            host_failure_policy=HostFailurePolicy.STOP,
            limits=LiveAttemptLimits(1, 262144, 131072),
            maximum_preparations=1,
            display_name="Mol conformance fixture",
            description="Controlled local SDK service test",
            policy=JobServicePolicy(0.01, 10, 0.05, 0.02, 1),
            new_api=service_fixture.new_api,
            new_delivery=new_delivery,
            stopping=stopping,
            execution_stopping=asyncio.Event(),
            allowed_job_states=frozenset({"open"}),
            delivery_retry_initial_seconds=0.01,
            delivery_retry_max_seconds=0.01,
            observation_recovery=ObservationRecovery(1, 0.01, JobService.retry_notice, JobService.recovery_notice),
            condition_recovery=ConditionRecovery(1, 0.01, JobService.retry_notice, JobService.recovery_notice),
            new_hello_retry_policy=no_hello_retries,
            on_hello_accepted=None,
            pre_start_delay_seconds=None,
            diagnostic_secrets=(),
            reporting=reporting,
        )

        try:
            await asyncio.wait_for(service.serve(), timeout=60)
        finally:
            stopping.set()

        await inbox.close()

        self.assertTrue(service.shutdown_ready)
        self.assertFalse(self.host.retiring)
        self.assertEqual(3, len({id(host) for host in input_hosts}))
        self.assertTrue(all(((host is not self.host) and host.retired) for host in input_hosts))
        self.assertEqual([], delivery_failures)
        self.assertEqual(["job:refused", "job:reported", "job:following"], service_fixture.started)

        self.assertLess(
            service_fixture.events.index(("accepted", "job:refused")),
            service_fixture.events.index(("start", "job:reported")),
        )

        self.assertLess(
            service_fixture.events.index(("accepted", "job:reported")),
            service_fixture.events.index(("start", "job:following")),
        )

        self.assertEqual(3, len(local_acceptances))
        self.assertEqual(3, len({accepted_outcome.execution_attempt_ref for accepted_outcome in local_acceptances}))
        self.assertGreater(len(service_fixture.signed_routes), 2)
        self.assertEqual(["job:following"], batches.prepared_jobs)
        self.assertEqual(1, batches.executions)
        self.assertEqual(3, len(service_fixture.retained_inputs))
        self.assertTrue(all(input_owner.uploads.retired for input_owner in service_fixture.retained_inputs))

        for job_ref in service_fixture.job_specifications:
            self.assertIn(("model_retired", job_ref), service_fixture.events)

        reported_tools = [
            model_event
            for (model_event, job_ref) in service_fixture.events
            if
            (job_ref == "job:reported") and
            (model_event in {"inspect_source", "prepare_input", "report_interpretation_problem"})
        ]

        self.assertEqual(["report_interpretation_problem"], reported_tools)
        self.assertNotIn(service_fixture.reported_problem, service_fixture.initial_model_contexts["job:following"])

        self.assertFalse(
            any(
                input_owner.workspace.directory.exists()
                for input_owner in service_fixture.retained_inputs
            )
        )

        self.assertTrue(
            any(
                ((method == "POST") and path.endswith("/start"))
                for (method, path) in service_fixture.signed_routes
            )
        )

        queue.close()
        queue = DeliveryQueue(queue_directory, limits=queue_limits)

        self.addCleanup(queue.close)
        rows = queue.inventory(service_fixture.api_origin, service_fixture.provider_ref)

        self.assertEqual(3, len(rows))

        self.assertEqual(
            {
                "job:refused": TerminalOperation.FAIL.value,
                "job:reported": TerminalOperation.FAIL.value,
                "job:following": TerminalOperation.COMPLETE.value,
            },
            {
                row["job_ref"]: row["operation"]
                for row in rows
            },
        )

        stored_outcomes = {stored_outcome["job_ref"]: stored_outcome for stored_outcome in rows}

        for accepted_outcome in local_acceptances:
            stored_outcome = stored_outcomes[accepted_outcome.job_ref]

            self.assertEqual(accepted_outcome.execution_attempt_ref, stored_outcome["execution_attempt_ref"])
            self.assertEqual(accepted_outcome.body_sha256, stored_outcome["body_sha256"])
            self.assertEqual(len(accepted_outcome.body), stored_outcome["body_bytes"])

        reported_outcome = next(
            accepted_outcome
            for accepted_outcome in local_acceptances
            if accepted_outcome.job_ref == "job:reported"
        )

        (reported_code, reported_message, reported_diagnostic) = read_fail_body(
            reported_outcome.body,
            execution_attempt_ref=reported_outcome.execution_attempt_ref,
        )

        self.assertIs(reported_outcome.operation, TerminalOperation.FAIL)
        self.assertEqual("interpretation_failed", reported_code)
        self.assertIn(service_fixture.reported_problem, reported_message)
        self.assertIsNotNone(reported_diagnostic)

        self.assertTrue(
            any(
                (node["error_type"] == "ModelReportedInterpretationProblem")
                for node in reported_diagnostic["nodes"]
            )
        )

        self.assertNotIn(service_fixture.reported_problem, json.dumps(reported_diagnostic))
        self.assertFalse(any((node["error_type"] == "InputReadError") for node in reported_diagnostic["nodes"]))

        failed = queue.next_pending(service_fixture.api_origin, service_fixture.provider_ref)

        self.assertIsNotNone(failed)
        self.assertEqual("job:refused", failed.job_ref)
        self.assertIs(failed.operation, TerminalOperation.FAIL)
        self.assertEqual(local_acceptances[0].body, failed.body)
        self.assertEqual(local_acceptances[0].job_ref, failed.job_ref)
        self.assertEqual(local_acceptances[0].execution_attempt_ref, failed.execution_attempt_ref)
        self.assertNotEqual(local_acceptances[0].execution_attempt_ref, local_acceptances[1].execution_attempt_ref)

        (failure_code, failure_message, failure_diagnostic) = read_fail_body(
            failed.body,
            execution_attempt_ref=failed.execution_attempt_ref,
        )

        self.assertEqual("interpretation_failed", failure_code)
        self.assertIn("did not establish one complete", failure_message)
        self.assertIsNotNone(failure_diagnostic)
        diagnostic_nodes = failure_diagnostic["nodes"]

        self.assertTrue(any((node["error_type"] == "InputReadError") for node in diagnostic_nodes))

        self.assertFalse(
            any(
                (part == "Structured diagnostic projection unavailable")
                for node in diagnostic_nodes
                for part in node["message"]
            )
        )

        source_messages = [
            "".join(
                (part["text"] if (type(part) is dict) else part)
                for part in node["message"]
                if (type(part) is str) or ((type(part) is dict) and (part.get("category") == "input"))
            )
            for node in diagnostic_nodes
            if any(
                ((type(part) is dict) and (part.get("category") == "input"))
                for part in node["message"]
            )
        ]

        self.assertTrue(any(("ppm_left=4.0" in message) for message in source_messages))
        self.assertTrue(any(("source_ppm_left=3.0" in message) for message in source_messages))

        failed_input = next(
            input_owner.acknowledged.start.input
            for input_owner in service_fixture.retained_inputs
            if input_owner.acknowledged.start.input.job_ref == "job:refused"
        )

        following_input = next(
            input_owner.acknowledged.start.input
            for input_owner in service_fixture.retained_inputs
            if input_owner.acknowledged.start.input.job_ref == "job:following"
        )

        self.assertEqual(failed.job_ref, failed_input.job_ref)
        self.assertNotEqual(failed_input.input_fingerprint, following_input.input_fingerprint)

        self.assertEqual(
            {"job:refused", "job:reported", "job:following"},
            {
                job_ref
                for (job_ref, _fingerprint) in service_fixture.input_documents
            },
        )

        self.assertEqual(3, len(service_fixture.input_documents))
        self.assertEqual(3, len({fingerprint for (_job_ref, fingerprint) in service_fixture.input_documents}))

        reported_input = next(
            input_owner.acknowledged.start.input
            for input_owner in service_fixture.retained_inputs
            if input_owner.acknowledged.start.input.job_ref == "job:reported"
        )

        self.assertEqual(
            {
                "job:refused": failed_input.input_fingerprint,
                "job:reported": reported_input.input_fingerprint,
                "job:following": following_input.input_fingerprint,
            },
            dict(service_fixture.input_documents),
        )

        self.assertEqual(["job:following"], batches.executed_jobs)

        self.assertFalse(
            any(
                path.endswith(("/complete", "/fail"))
                for (_method, path) in service_fixture.signed_routes
            )
        )


class ServiceBatchOwner:
    """Stand in only for the expensive prediction batch after valid input."""

    def __init__(self, service_fixture: ServiceFixture) -> None:
        """Bind the Job context used by the real Session callback."""
        self.service_fixture = service_fixture
        self.preparations = 0
        self.executions = 0
        self.prepared_jobs: list[str] = []
        self.executed_jobs: list[str] = []

    async def prepare(self, _prediction_input: object) -> object:
        self.preparations += 1
        service_owner = self

        job_ref = self.service_fixture.current_job_ref

        if job_ref is None:
            raise AssertionError("The SDK Session must select a Job before batch preparation.")

        self.prepared_jobs.append(job_ref)

        class Participation:
            async def execute(self, *, require_execution: Callable[[], None]) -> PredictionResult:
                require_execution()
                service_owner.executions += 1

                current_job_ref = service_owner.service_fixture.current_job_ref

                if current_job_ref is None:
                    raise AssertionError("The SDK Session must select a Job before batch execution.")

                service_owner.executed_jobs.append(current_job_ref)

                return PredictionResult([])

            async def retire(self) -> None:
                """Retire the no-resource controlled participant."""

        return Participation()


def no_hello_retries(_api: ProviderAPI) -> Callable[[BaseException], None]:
    """Fail immediately if the scripted API rejects Hello."""

    def reject(failure: BaseException) -> None:
        raise failure

    return reject
