"""Controlled acquisition around the real SDK analysis and input operations."""

import hashlib
import os
import time
from unittest.mock import AsyncMock
import pathlib
from tempfile import TemporaryDirectory
import unittest

from provider_core.process_host import ProcessExecutionHost
from provider_core.runner_session import RunnerSession
import asyncio
import subprocess
import sys
from provider_core.hosting import OperationPolicy, settle_cleanup
from provider_core.upload_file import VerifiedUploadFile
from provider_core.uploads import UploadLimits
from provider_core.validation.upstream.nmr.v1.upload_response import UploadMember, UploadSet

from binding import InputReader
from input_fixtures import spectrum_bytes
from job_input import JobInput, SelectionEvidence
from wire import InputSelection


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

    async def acquire_file(self, upload_ref, *, directory_fd, retirement_seconds):
        self.transfers += 1
        name = 'source-' + str(self.transfers)
        descriptor = os.open(name, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600, dir_fd=directory_fd)

        with os.fdopen(descriptor, 'wb') as stream:
            stream.write(self.contents)

        return VerifiedUploadFile(self.job_ref, upload_ref, len(self.contents), 'sha256:' + hashlib.sha256(self.contents).hexdigest(), name)

    async def retire(self):
        self.retired = True


class JobInputCase(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.directory = pathlib.Path(self.enterContext(TemporaryDirectory())) / 'sources'

        root = self.directory.parent
        (endpoint, scratch, status) = ((root / name) for name in ('endpoint', 'scratch', 'status'))

        for location in (endpoint, scratch, status):
            location.mkdir(mode=0o700)

        lease = endpoint / '.owner-session.lock'

        lease.touch(mode=0o600)
        socket = endpoint / 'runner.sock'

        self.runner = subprocess.Popen(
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

        self.addAsyncCleanup(self.stop_runner)

        async with asyncio.timeout(5):
            while not socket.exists():
                self.assertIsNone(self.runner.poll())
                await asyncio.sleep(.01)

        identity = lease.stat()
        session = RunnerSession(socket, role='moldetr-unit', expected_lock_identity=(identity.st_dev, identity.st_ino), startup_seconds=5, retirement_seconds=3)
        self.host = ProcessExecutionHost(session=session, input_bytes=1048576, result_bytes=1048576, state_values=1, progress_records=1, initialization_seconds=5, retirement_seconds=.2)

        self.addAsyncCleanup(self.retire_host)
        await self.host.__aenter__()
        self.contribution = await self.host.start(contribution_type=InputReader, constructor='binding:construct_input', startup={}, requirements=frozenset())

        self.uploads = AcquiredSources()

        self.policy = OperationPolicy(
            queue_stop_request_seconds=5,
            execution_stop_request_seconds=5,
            cleanup_overdue_flag_seconds=5,
            reject_encoded_input_over_bytes=1048576,
            reject_encoded_result_over_bytes=1048576,
        )

        self.inputs = JobInput(
            uploads=self.uploads,
            directory=self.directory,
            host=self.host,
            contribution=self.contribution,
            operation_policy=self.policy,
            retirement_seconds=5,
            file_retirement_seconds=1,
            expires_at=time.monotonic() + 60,
        )

        self.addAsyncCleanup(self.inputs.retire)
        self.evidence = SelectionEvidence('Job specifies a 400 MHz spectrometer.', 'Job requests 3 to 0 ppm.')

        await self.inputs.open()

    async def retire_host(self):
        await settle_cleanup(self.host.retire())

    async def stop_runner(self):
        if self.runner.poll() is None:
            self.runner.terminate()

        await asyncio.to_thread(self.runner.wait, timeout=5)

    @staticmethod
    def require_execution():
        pass

    async def inspect_source(self):
        return await self.inputs.inspect_source('upload:fixture', require_execution=self.require_execution)

    async def select(self):
        inventory_result = await self.inspect_source()
        (representation,) = inventory_result.representations

        return InputSelection(representation.id, 'as_stored', 3., 0., 400., 'linear', 0)

    async def prepare_input(self, selection, evidence=None):
        return await self.inputs.prepare_input(
            selection,
            evidence=self.evidence if evidence is None else evidence,
            require_execution=self.require_execution,
        )
