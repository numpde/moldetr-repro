"""Controlled acquisition around the real SDK analysis and input operations."""

import hashlib
import json
import time
from contextlib import AsyncExitStack
from unittest.mock import AsyncMock
import pathlib
from tempfile import TemporaryDirectory
import unittest

from provider_core.process_host import ProcessExecutionHost
from provider_core.runner_session import RunnerSession
import asyncio
import subprocess
import sys
from provider_core.hosting import OperationPolicy
from provider_core.scientific import HostedContribution
from provider_core.adapters.nmr.v1.attempt_request import start_body
from provider_core.attempt_record import AcknowledgedAttempt, RecoveryScope, StartPending, acknowledge_start
from provider_core.diagnostic_reporting import ReportingSettings
from provider_core.validation.upstream.nmr.v1.attempt_response import read_start
from provider_core.validation.upstream.nmr.v1.job_input import FeedInputFacts, INPUT_SCHEMA
from provider_core.upload_file import VerifiedUploadFile
from provider_core.uploads import UploadLimits
from provider_core.validation.upstream.nmr.v1.upload_response import UploadMember, UploadSet

from binding import InputReader
from input_fixtures import spectrum_bytes
from job_input import JobInput, SelectionEvidence
from wire import InputSelection


def acknowledged_job(
    job_ref: str = 'job:fixture',
    *,
    specification: bytes = b'Use the proton spectrum at 400 MHz from 3 to 0 ppm.'
) -> AcknowledgedAttempt:
    """Admit a contained Job fixture through the public SDK START contract."""

    identity = FeedInputFacts(
        job_ref,
        INPUT_SCHEMA,
        'sha256:' + hashlib.sha256(specification).hexdigest(),
        len(specification)
    )

    scope = RecoveryScope('https://api.example.test', 'provider:moldetr-fixture', 'moldetr', 'fixture-generation')
    analysis_kind = 'multiplets_from_1h_spectrum'
    attempt_key = 'moldetr-fixture:' + hashlib.sha256(job_ref.encode()).hexdigest()
    pending = StartPending(scope, analysis_kind, identity, start_body(job_ref, attempt_key))

    started = read_start(
        json
        .dumps(
            {
                'schema_id': 'nmr.provider.execution_attempt_start_response.v1',
                'execution_attempt_ref': 'execution_attempt:sha256:' + hashlib.sha256(job_ref.encode()).hexdigest(),
                'job_ref': job_ref,
                'analysis_kind_ref': analysis_kind,
                'provider_ref': scope.provider_ref,
                'state': 'in_progress',
                'started_at': '2026-10-18T00:00:00Z',
                'replayed': False,
            }
        )
        .encode(),
        job_ref=job_ref,
        analysis_kind_ref=analysis_kind,
        provider_ref=scope.provider_ref,
    )

    return acknowledge_start(pending, started)


class AcquiredSources:
    """Model admitted receipts; SDK transfer correctness has its own tests."""

    job_ref = 'job:fixture'

    def __init__(self):
        self.contents = spectrum_bytes()
        self.observed_membership = None
        self.additional_members = ()
        self.limits = UploadLimits(1048576, 1048576, 20, 60)

        self.member = UploadMember(
            'upload:fixture',
            'authored spectrum',
            len(self.contents),
            'sha256:' + hashlib.sha256(self.contents).hexdigest(),
        )

        self.transfers = 0
        self.retired = False

    async def inspect(self):
        self.observed_membership = UploadSet(self.job_ref, (self.member, *self.additional_members))

        return self.observed_membership

    async def _acquire_to(self, upload_ref, *, workspace, on_verified):
        self.transfers += 1
        digest = 'sha256:' + hashlib.sha256(self.contents).hexdigest()
        writer = workspace.incoming_file(expected_bytes=len(self.contents), expected_hash=digest)

        await writer.create()
        await writer.validate()
        await writer.write(self.contents)
        committed = await writer.finish()
        receipt = VerifiedUploadFile(self.job_ref, upload_ref, len(self.contents), digest, committed['name'])

        on_verified(receipt)

        return receipt

    async def retire(self):
        self.retired = True


class JobInputCase(unittest.IsolatedAsyncioTestCase):
    async def start_input_reader(
        self,
        reader_resources: AsyncExitStack
    ) -> tuple[pathlib.Path, subprocess.Popen[bytes], ProcessExecutionHost, HostedContribution]:
        """Own one real reader's runner, host and contribution in this scope."""
        root = pathlib.Path(reader_resources.enter_context(TemporaryDirectory()))

        (endpoint, scratch, status) = ((root / name) for name in ('endpoint', 'scratch', 'status'))

        for location in (endpoint, scratch, status):
            location.mkdir(mode=0o700)

        lease = endpoint / '.owner-session.lock'

        lease.touch(mode=0o600)
        socket = endpoint / 'runner.sock'

        runner = subprocess.Popen(
            [
                sys.executable,
                '-B',
                '-m',
                'provider_core.runner',
                '--role',
                'moldetr-unit',
                '--socket',
                str(socket),
                '--scratch',
                str(scratch),
                '--status-directory',
                str(status),
                '--owner-session-lifetime',
                '--source-cache',
                '--startup-seconds',
                '5',
                '--terminate-seconds',
                '.2',
                '--kill-seconds',
                '1',
                '--cleanup-seconds',
                '1',
                '--',
                sys.executable,
                '-B',
                '-m',
                'provider_core.process_worker',
            ],
            stdin=subprocess.DEVNULL,
        )

        reader_resources.push_async_callback(self.stop_runner, runner)

        async with asyncio.timeout(5):
            while not socket.exists():
                self.assertIsNone(runner.poll())
                await asyncio.sleep(0.01)

        identity = lease.stat()

        session = RunnerSession(
            socket,
            role='moldetr-unit',
            expected_lock_identity=(identity.st_dev, identity.st_ino),
            startup_seconds=5,
            retirement_seconds=3,
        )

        host = ProcessExecutionHost(
            session=session,
            input_bytes=1048576,
            result_bytes=1048576,
            state_values=1,
            progress_records=1,
            initialization_seconds=5,
            retirement_seconds=0.2,
        )

        await reader_resources.enter_async_context(host)

        contribution = await host.start(
            contribution_type=InputReader,
            constructor='binding:construct_input',
            startup={},
            requirements=frozenset()
        )

        return (root, runner, host, contribution)

    async def asyncSetUp(self) -> None:
        reader_resources = await self.enterAsyncContext(AsyncExitStack())
        (self.root, self.runner, self.host, self.contribution) = await self.start_input_reader(reader_resources)

        self.uploads = AcquiredSources()
        self.reporting = ReportingSettings()
        self.acknowledged = acknowledged_job(self.uploads.job_ref)

        self.policy = OperationPolicy(
            queue_stop_request_seconds=5,
            execution_stop_request_seconds=5,
            cleanup_overdue_flag_seconds=5,
            reject_encoded_input_over_bytes=1048576,
            reject_encoded_result_over_bytes=1048576,
        )

        self.inputs = JobInput(
            acknowledged=self.acknowledged,
            reporting=self.reporting,
            diagnostic_secrets=(),
            uploads=self.uploads,
            host=self.host,
            contribution=self.contribution,
            operation_policy=self.policy,
            retirement_seconds=5,
            expires_at=time.monotonic() + 60,
        )

        self.addAsyncCleanup(self.inputs.retire)

        self.evidence = SelectionEvidence(
            'Job specifies a 400 MHz spectrometer.',
            'Job requests 3 to 0 ppm.',
            'from 3 to 0 ppm',
        )

        await self.inputs.open()

    @property
    def directory(self):
        return self.inputs.workspace.directory

    async def stop_runner(self, runner: subprocess.Popen[bytes]) -> None:
        if runner.poll() is None:
            runner.terminate()

        await asyncio.to_thread(runner.wait, timeout=5)

    @staticmethod
    def require_execution():
        pass

    async def inspect_source(self):
        return await self.inputs.inspect_source('upload:fixture', require_execution=self.require_execution)

    async def select(self):
        inventory_result = await self.inspect_source()
        (representation,) = inventory_result.representations

        from wire import ExplicitWindow

        return InputSelection(representation.id, 'as_stored', 400.0, ExplicitWindow(3.0, 0.0, 'linear', 0))

    async def prepare_input(self, selection, evidence=None):
        return await self.inputs.prepare_input(
            selection,
            evidence=self.evidence if evidence is None else evidence,
            require_execution=self.require_execution,
        )
