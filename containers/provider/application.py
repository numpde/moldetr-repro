"""Compose uploaded-spectrum preparation and one MolDeTr batch participation.

SDK scopes own transport, source-cache and native-process settlement. Preparation
retires its dedicated input worker before joining the resident prediction batch.
Only typed, completed model failures become public scientific failures.
"""

import asyncio
from contextlib import AsyncExitStack, asynccontextmanager
from dataclasses import dataclass, replace
from enum import auto
from functools import partial
from hashlib import sha256

from pydantic import JsonValue
from nmr_diagnostics import Sensitive, Sensitivity
from provider_core.analysis import AnalysisFailure, AnalysisOutcomeUnresolved, AnalysisSuccess, PreparedAnalysis
from provider_core.api_config import https_settings
from provider_core.attempt_record import ProtectedEvidence
from provider_core.contribution_errors import ErrorCode
from provider_core.execution_setup import ExecutionSettings
from provider_core.failure_collection import FailureCollector
from provider_core.interpreter import InterpretationFailed, InterpretationInputRejected
from provider_core.payload import EncodedPayload, JsonDataclassCodec
from provider_core.runner_session import RunnerSession
from provider_core.startup_file import read_startup_file
from provider_core.tools import require_positive_number
from provider_core.uploads import JobUploads, UploadLimits, require_store_origin
from provider_core.validation.errors import ValueRejected

if __package__:
    from model.binding import InputReader, construct_input
    from model.wire import ModelFailure, PreparedInput, PredictionResult
    from .job_input import JobInput, interpret
    from .provider import open_provider
else:
    from binding import InputReader, construct_input
    from wire import ModelFailure, PreparedInput, PredictionResult
    from job_input import JobInput, interpret
    from provider import open_provider


# This model's advertised identity is fixed by its scientific implementation.
# repo-check: allow-module-constant
DISPLAY_NAME = 'MolDeTr'

# SDK recovery scopes use this stable application identity.
# repo-check: allow-module-constant
CONSUMER_ID = 'moldetr'


class FailureCode(ErrorCode):
    """Reviewed public outcomes; transport and uncertain work stay unresolved."""

    INTERPRETATION_FAILED = auto()
    MODEL_FAILED = auto()


@dataclass
class PredictionReport:
    """Predictions and the source/calibration facts actually used."""

    prediction: PredictionResult
    provenance: dict[str, JsonValue]


class Session:
    """Own one Attempt's interpretation and participation in the shared batch."""

    def __init__(
        self,
        provider,
        *,
        new_interpreter,
        new_input,
        diagnostic_secrets,
        maximum_feedback_bytes,
        load_reporting
    ):
        # Read current settings for this Attempt. Its interpreter, input worker
        # and failure reports use the same copy until it finishes. The shared
        # prediction batch captures its own execution settings when it starts;
        # this Session's settings govern only its own output sinks. A batch
        # capture can discard details that this Session would otherwise allow.
        # Logging is set up separately for the whole provider process.
        self.reporting = load_reporting()

        self.provider = provider
        self.new_interpreter = new_interpreter
        self.new_input = new_input
        self.diagnostic_secrets = diagnostic_secrets
        self.maximum_feedback_bytes = maximum_feedback_bytes
        self.interpreter = None
        self.inputs = None
        self.resources = AsyncExitStack()
        self.supplied = None
        self.prepared = None
        self.participation = None

    async def prepare(self, acknowledged, instructions, *, report_condition) -> PreparedAnalysis | AnalysisFailure:
        """Return known input failures; settle successful input before prediction."""

        try:
            report_condition.require_execution()

            (self.inputs, not_after) = await self.resources.enter_async_context(
                self.new_input(acknowledged, reporting=self.reporting)
            )

            report_condition.require_execution()
            await self.inputs.open()
            self.interpreter = self.new_interpreter(reporting=self.reporting)

            self.supplied = await interpret(
                self.interpreter,
                instructions.specification_text,
                inputs=self.inputs,
                not_after=not_after,
                maximum_feedback_bytes=self.maximum_feedback_bytes,
                diagnostic_secrets=self.diagnostic_secrets,
                require_execution=report_condition.require_execution,
                reporting=self.reporting,
            )

        except (InterpretationFailed, InterpretationInputRejected) as error:
            # SDK execution retains this known outcome while it retires the
            # same Session; cleanup failure must not erase the diagnosis.
            return AnalysisFailure(
                code=FailureCode.INTERPRETATION_FAILED,
                message='The interpreter did not establish one complete, calibrated MolDeTr input.',
                error=error,
                reporting=self.reporting,
                diagnostic_secrets=self.diagnostic_secrets,
                input_diagnostics=() if self.inputs is None else self.inputs.input_diagnostics,
            )

        await self._retire_input()
        report_condition.require_execution()
        self.participation = await self.provider.batches.prepare(self.supplied.prediction_input)

        encoded = JsonDataclassCodec.for_type(PreparedInput).encode(self.supplied)

        self.prepared = PreparedAnalysis(
            ProtectedEvidence('moldetr.prepared_digest.v1', sha256(encoded).hexdigest().encode())
        )

        return self.prepared

    async def execute(self, prepared, *, report_condition):
        """Consume this session's handle once; publish only a verified entry."""
        same_prepared_object = (prepared is not None) and (prepared is self.prepared)

        if not (same_prepared_object):
            same_object = Sensitive(same_prepared_object, Sensitivity.OPERATOR)

            raise ValueRejected(t'Cannot execute MolDeTr: {same_object=}; this session requires its unused prepared input.')

        self.prepared = None

        try:
            prediction = await self.participation.execute(require_execution=report_condition.require_execution)
        except Exception as error:
            raise AnalysisOutcomeUnresolved('MolDeTr did not return a verified result') from error

        match prediction:
            case ModelFailure():
                return AnalysisFailure(
                    code=FailureCode.MODEL_FAILED,
                    message='MolDeTr could not complete this input.',
                    error=prediction.diagnostic,
                    reporting=self.reporting,
                    diagnostic_secrets=self.diagnostic_secrets,
                )

        codec = JsonDataclassCodec(format='moldetr.prediction_report.v1', value_type=PredictionReport)
        result_payload = EncodedPayload(codec=codec, value=PredictionReport(prediction, self.supplied.provenance))

        return AnalysisSuccess(
            result=result_payload,
            evidence=ProtectedEvidence('moldetr.result_digest.v1', sha256(result_payload.content).hexdigest().encode()),
        )

    async def _retire_input(self):
        failures = FailureCollector(message='MolDeTr input resources did not settle')

        with failures.capture():
            if self.interpreter is not None:
                await self.interpreter.retire()

        with failures.capture():
            if self.inputs is not None:
                await self.inputs.retire()

        with failures.capture():
            await self.resources.aclose()

        failures.raise_if_any()

    async def retire(self):
        """Settle the original input scopes and batch without replaying either."""
        self.prepared = None

        failures = FailureCollector(message='MolDeTr job resources did not settle')

        with failures.capture():
            await self._retire_input()

        with failures.capture():
            if self.participation is not None:
                await self.participation.retire()

        failures.raise_if_any()


def source_capacity(deployment):
    """Project this reader's real Upload policy before deployment changes.

    The deployment supplies working headroom; the installed native binding
    separately reports the parser staging allowance used by actual reads.
    """
    limits = UploadLimits(**deployment['input']['limits'])

    return {
        'service': 'input-worker',
        'retained_bytes': limits.total_bytes,
        'working_bytes': deployment['input']['working_bytes'],
    }


def open_application(deployment, *, clients, interpreter_settings, load_reporting):
    """Capture explicit input policy before opening the provider lifetime."""
    configured_provider = open_provider(deployment, load_reporting=load_reporting)
    required_preparations = 1
    maximum_preparations = deployment['service']['maximum_preparations']

    if not (maximum_preparations == required_preparations):
        raise ValueRejected(t'MolDeTr has one serial input runner; {maximum_preparations=} should equal {required_preparations=}.')

    reader_settings = ExecutionSettings(deployment['input_execution'])
    required_reader_backend = 'process'

    if not (reader_settings.backend == required_reader_backend):
        raise ValueRejected(t'MolDeTr source readers require native process retirement; {reader_settings.backend=} should equal {required_reader_backend=}.')

    policy = deployment['input']
    limits = UploadLimits(**policy['limits'])

    require_positive_number(policy['cache_seconds'])

    store_origin = require_store_origin(deployment['upload_store']['origin'])
    store_http = https_settings(deployment['upload_store'], 'MolDeTr Upload store', read_startup_file)

    if 'proxy_socket' in deployment['upload_store']:
        store_http = replace(store_http, proxy_socket=deployment['upload_store']['proxy_socket'])

    @asynccontextmanager
    async def new_input(acknowledged, *, reporting):
        job_ref = acknowledged.start.input.job_ref
        session = RunnerSession.from_config(deployment['input_runner'])

        try:
            host = reader_settings.create_host(process_session=session, load_reporting=lambda: reporting)
        except BaseException:
            session.close()

            raise

        async with host:
            contribution = await reader_settings.start_contribution(
                host=host,
                contribution_type=InputReader,
                constructor=construct_input,
                startup={},
            )

            retirement_seconds = (
                host.reader_retirement_seconds
                + clients.settings.http.retirement_seconds
                + store_http.retirement_seconds
                + host.session.retirement_seconds
            )

            uploads = JobUploads(
                job_ref,
                api=clients.new_api(),
                store=store_http.new_transport(),
                store_origin=store_origin,
                limits=limits,
            )

            expires_at = asyncio.get_running_loop().time() + policy['cache_seconds']

            inputs = JobInput(
                acknowledged=acknowledged,
                reporting=reporting,
                diagnostic_secrets=interpreter_settings.diagnostic_secrets,
                uploads=uploads,
                host=host,
                contribution=contribution,
                operation_policy=reader_settings.operation_policy,
                retirement_seconds=retirement_seconds,
                expires_at=expires_at,
            )

            # Session adopts the unopened workspace before its first await;
            # it keeps that original owner available after failed retirement.
            yield (inputs, expires_at - retirement_seconds)

    @asynccontextmanager
    async def resources():
        async with configured_provider as provider, provider.batches:
            yield (
                provider,
                partial(
                    Session,
                    provider,
                    new_interpreter=interpreter_settings.new_interpreter,
                    new_input=new_input,
                    diagnostic_secrets=interpreter_settings.diagnostic_secrets,
                    maximum_feedback_bytes=policy['maximum_feedback_bytes'],
                    load_reporting=load_reporting,
                ),
                lambda: min(
                    service.retry_seconds
                    for service in interpreter_settings.services
                ),
            )

    return resources()
