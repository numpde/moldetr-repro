"""Controlled acquisition around the real SDK analysis and input operations."""

import hashlib
import os
import time
from unittest.mock import AsyncMock
import pathlib
from tempfile import TemporaryDirectory
import unittest

from provider_core.embedded_host import InProcessExecutionHost
from provider_core.scientific import AssetAccess
from provider_core.hosting import OperationPolicy, settle_cleanup
from provider_core.upload_file import VerifiedUploadFile
from provider_core.validation.upstream.nmr.v1.upload_response import UploadMember, UploadSet

from binding import Inference
from input_fixtures import spectrum_bytes
from job_input import JobInput, SelectionEvidence
from wire import InputSelection


class InputOnlyInference(Inference):
    def initialize(self, *, assets: AssetAccess) -> None:
        pass


class AcquiredSources:
    """Model admitted receipts; SDK transfer correctness has its own tests."""

    job_ref = 'job:fixture'

    def __init__(self):
        self.contents = spectrum_bytes()

        self.member = UploadMember(
            'upload:fixture',
            'authored spectrum',
            len(self.contents),
            'sha256:' + hashlib.sha256(self.contents).hexdigest(),
        )

        self.transfers = 0
        self.retired = False

    async def inspect(self):
        return UploadSet(self.job_ref, (self.member,))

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

        self.host = InProcessExecutionHost(
            input_bytes=1048576,
            result_bytes=1048576,
            state_values=1,
            progress_records=1,
            initialization_seconds=5,
            retirement_seconds=5,
        )

        # Cooperative thread fixtures exercise call ownership; the native expiry
        # proof separately requires actual kill/reap before file deletion.
        async def retire_readers(*, analysis, deadline):
            await settle_cleanup(analysis.close())

        self.host.retire_readers = AsyncMock(side_effect=retire_readers)

        self.addAsyncCleanup(self.retire_host)

        self.contribution = self.host.adopt(
            contribution=InputOnlyInference(checkpoint_path='/unused', device='cpu'),
            requirements=frozenset(),
        )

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
            maximum_bytes=1048576,
            maximum_total_bytes=1048576,
            retirement_seconds=5,
            file_retirement_seconds=1,
            expires_at=time.monotonic() + 60,
        )

        self.addAsyncCleanup(self.inputs.retire)
        self.evidence = SelectionEvidence('Job specifies a 400 MHz spectrometer.', 'Job requests 3 to 0 ppm.')

        await self.inputs.open()

    async def retire_host(self):
        await settle_cleanup(self.host.retire())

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
