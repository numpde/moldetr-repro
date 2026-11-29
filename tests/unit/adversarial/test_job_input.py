"""Changed membership and uncertain work cannot silently reuse a scientific choice."""

import asyncio
import time
from dataclasses import replace
from unittest.mock import patch

from provider_core.conversation import ToolRejected
from provider_core.submission import Submission
from provider_core.upload_file import UploadFailed
from provider_core.validation.errors import ValueRejected
from nmr_input.inspection import InspectionIssue
from nmr_input.refs import SourceRef
from provider_core.validation.upstream.nmr.v1.upload_response import UploadSet

from job_input import JobInput, SelectionEvidence
from job_input_fixtures import AcquiredSources, JobInputCase
from input_fixtures import spectrum_bytes


class JobInputAdversarialTests(JobInputCase):
    async def assert_foreign_inventory_refused(self, *, issue):
        second = replace(self.uploads.member, upload_ref='upload:second')
        membership = UploadSet(self.uploads.job_ref, (self.uploads.member, second))

        with patch.object(self.uploads, 'inspect', return_value=membership):
            with self.assertRaises(ToolRejected):
                await self.select()

            inventory = await self.inspect_source()

            await self.inputs.inspect_source(second.upload_ref, require_execution=self.require_execution)

            if issue:
                foreign = replace(inventory, issues=(InspectionIssue(SourceRef(second.upload_ref), 'Fixture issue'),))
            else:
                representation = replace(inventory.representations[0], sources=(SourceRef(second.upload_ref),))
                foreign = replace(inventory, representations=(representation,))

            with patch.object(self.inputs, '_invoke', return_value=foreign):
                with self.assertRaisesRegex(ValueRejected, 'source references include another Upload'):
                    await self.inspect_source()

            with self.assertRaisesRegex(RuntimeError, 'settled Job input session'):
                await self.select()

    async def test_foreign_representation_cannot_redirect_preparation_to_another_cached_upload(self):
        await self.assert_foreign_inventory_refused(issue=False)

    async def test_foreign_issue_cannot_borrow_another_current_uploads_disclosure(self):
        await self.assert_foreign_inventory_refused(issue=True)

    async def test_failed_open_cannot_admit_inspection_and_can_retire(self):
        await self.inputs.retire()
        uploads = AcquiredSources()

        inputs = JobInput(
            uploads=uploads,
            directory=self.directory.parent / 'failed-open',
            host=self.host,
            contribution=self.contribution,
            operation_policy=self.policy,
            maximum_bytes=1048576,
            maximum_total_bytes=1048576,
            retirement_seconds=5,
            file_retirement_seconds=1,
            expires_at=time.monotonic() + 60,
        )

        self.addAsyncCleanup(inputs.retire)

        with patch.object(uploads, 'inspect', side_effect=RuntimeError('membership unavailable')):
            with self.assertRaisesRegex(RuntimeError, 'membership unavailable'):
                await inputs.open()

        self.assertFalse(inputs.workspace.directory.exists())
        self.assertTrue(uploads.retired)

        with self.assertRaises(UploadFailed):
            await inputs.inspect_source('upload:fixture', require_execution=self.require_execution)

        await inputs.retire()
        self.assertFalse(inputs.workspace.directory.exists())

    async def test_reverted_membership_cannot_restore_an_old_receipt(self):
        self.uploads.member = replace(self.uploads.member, content_hash=None)
        initial = self.uploads.member

        with self.assertRaisesRegex(ToolRejected, 'Uploads changed'):
            await self.select()

        selection = await self.select()
        prepared = await self.prepare_input(selection)
        initial_hash = prepared.provenance['sources'][0]['sha256']
        self.uploads.member = replace(initial, description='intermediate membership')

        with self.assertRaisesRegex(ToolRejected, 'Uploads changed'):
            await self.prepare_input(selection)

        self.uploads.member = initial
        self.uploads.contents = spectrum_bytes(intensities=(0., 3., 0., 1.))

        with self.assertRaisesRegex(ToolRejected, 'Uploads changed'):
            await self.prepare_input(selection)

        selection = await self.select()
        prepared = await self.prepare_input(selection)

        self.assertEqual(self.uploads.transfers, 2)
        self.assertNotEqual(prepared.provenance['sources'][0]['sha256'], initial_hash)

    async def test_membership_change_invalidates_old_choices_until_reinspection(self):
        selection = await self.select()
        self.uploads.member = replace(self.uploads.member, description='changed instructions')

        with self.assertRaisesRegex(ToolRejected, 'Uploads changed'):
            await self.prepare_input(selection)

        with self.assertRaisesRegex(ToolRejected, 'Inspect the representation'):
            await self.prepare_input(selection)

        selection = await self.select()

        await self.prepare_input(selection)
        self.assertEqual(self.uploads.transfers, 2)

    async def test_missing_evidence_and_unlisted_upload_do_not_dispatch(self):
        selection = await self.select()
        original = self.inputs.submission

        with self.assertRaisesRegex(ToolRejected, 'evidence'):
            await self.prepare_input(selection, SelectionEvidence('', 'region'))

        with self.assertRaisesRegex(ToolRejected, 'current Job Upload list'):
            await self.inputs.inspect_source('upload:other', require_execution=self.require_execution)

        self.assertIs(self.inputs.submission, original)
        self.assertEqual(self.uploads.transfers, 1)

    async def test_cancelled_observer_blocks_more_work_until_retirement(self):
        with patch.object(Submission, 'wait', side_effect=asyncio.CancelledError):
            with self.assertRaises(asyncio.CancelledError):
                await self.inspect_source()

        with self.assertRaisesRegex(RuntimeError, 'settled Job input session'):
            await self.inspect_source()

        await self.inputs.retire()
        self.assertFalse(self.directory.exists())

    async def test_unconfirmed_readers_keep_sources_for_retirement_retry(self):
        await self.select()

        with patch.object(self.inputs.analysis, 'close', side_effect=RuntimeError('reader cleanup failed')):
            with self.assertRaises(BaseExceptionGroup):
                await self.inputs.retire()

        self.assertTrue(self.directory.is_dir())

        with self.assertRaises(UploadFailed):
            await self.inspect_source()

        await self.inputs.retire()
        self.assertFalse(self.directory.exists())

    async def test_permission_is_rechecked_after_acquisition_before_dispatch(self):
        checks = 0

        def require_execution():
            nonlocal checks
            checks += 1

            if not (checks != 3):
                raise RuntimeError(f'Job cancelled at permission check {checks=}')

        with self.assertRaisesRegex(RuntimeError, 'Job cancelled'):
            await self.inputs.inspect_source('upload:fixture', require_execution=require_execution)

        self.assertEqual(self.uploads.transfers, 1)
        self.assertIsNone(self.inputs.submission.operation)
