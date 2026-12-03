"""Changed membership and uncertain work cannot silently reuse a scientific choice."""

import time
from dataclasses import replace
from itertools import count
from unittest.mock import patch

from provider_core.conversation import ToolRejected
from provider_core.upload_file import UploadFailed
from provider_core.upload_workspace import UploadWorkspaceExpired
from provider_core.validation.errors import ValueRejected
from nmr_input.inspection import InspectionIssue
from nmr_input.refs import SourceRef
from provider_core.validation.upstream.nmr.v1.upload_response import UploadSet

from job_input import JobInput, SelectionEvidence
from job_input_fixtures import AcquiredSources, JobInputCase, acknowledged_job
from input_fixtures import spectrum_bytes


class JobInputAdversarialTests(JobInputCase):
    async def test_foreign_job_cannot_admit_input_diagnostics_or_open_analysis(self):
        with patch('job_input.AnalysisCalls') as calls:
            with self.assertRaisesRegex(ValueError, 'another Job'):
                JobInput(
                    acknowledged=acknowledged_job('job:foreign'), reporting=self.reporting,
                    diagnostic_secrets=(), uploads=self.uploads, host=self.host,
                    contribution=self.contribution, operation_policy=self.policy,
                    retirement_seconds=5, expires_at=time.monotonic() + 60,
                )
        calls.assert_not_called()
    async def assert_foreign_inventory_refused(self, *, issue):
        second = replace(self.uploads.member, upload_ref='upload:second')
        self.uploads.additional_members = (second,)

        with patch.object(self.uploads, 'additional_members', (second,)):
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

            self.assertEqual((), self.inputs.input_diagnostics)

            with self.assertRaisesRegex(ValueRejected, 'source references include another Upload'):
                await self.select()

    async def test_foreign_representation_cannot_redirect_preparation_to_another_cached_upload(self):
        await self.assert_foreign_inventory_refused(issue=False)

    async def test_foreign_issue_cannot_borrow_another_current_uploads_disclosure(self):
        await self.assert_foreign_inventory_refused(issue=True)

    async def test_failed_open_cannot_admit_inspection_and_can_retire(self):
        await self.inputs.retire()
        uploads = AcquiredSources()

        inputs = JobInput(
            acknowledged=self.acknowledged,
            reporting=self.reporting,
            diagnostic_secrets=(),
            uploads=uploads,
            host=self.host,
            contribution=self.contribution,
            operation_policy=self.policy,
            retirement_seconds=5,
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

        selection = await self.select()
        prepared = await self.prepare_input(selection)
        initial_hash = prepared.provenance['sources'][0]['sha256']
        self.uploads.member = replace(initial, description='intermediate membership')

        with self.assertRaisesRegex(ToolRejected, 'Uploads changed'):
            await self.prepare_input(selection)

        self.uploads.member = initial
        self.uploads.contents = spectrum_bytes(intensities=(0., 3., 0., 1.))

        with self.assertRaisesRegex(ToolRejected, 'Inspect the representation'):
            await self.prepare_input(selection)

        selection = await self.select()
        prepared = await self.prepare_input(selection)

        self.assertEqual(self.uploads.transfers, 2)
        self.assertNotEqual(prepared.provenance['sources'][0]['sha256'], initial_hash)

    async def test_membership_change_invalidates_old_choices_until_reinspection(self):
        selection = await self.select()
        self.uploads.member = replace(self.uploads.member, description='changed instructions')
        original_diagnostics = self.inputs.input_diagnostics

        with self.assertRaisesRegex(ToolRejected, 'Uploads changed'):
            await self.prepare_input(selection)

        with self.assertRaisesRegex(ToolRejected, 'Inspect the representation'):
            await self.prepare_input(selection)

        self.assertIs(original_diagnostics, self.inputs.input_diagnostics)

        selection = await self.select()

        await self.prepare_input(selection)
        self.assertEqual(self.uploads.transfers, 2)

    async def test_missing_evidence_and_unlisted_upload_do_not_dispatch(self):
        selection = await self.select()
        original = self.inputs.calls

        with self.assertRaisesRegex(ToolRejected, 'evidence'):
            await self.prepare_input(selection, SelectionEvidence('', 'region'))

        with self.assertRaisesRegex(ToolRejected, 'Upload selection is unavailable'):
            await self.inputs.inspect_source('upload:other', require_execution=self.require_execution)

        self.assertIs(self.inputs.calls, original)
        self.assertEqual(self.uploads.transfers, 1)

    async def test_unopened_input_retires_without_source_acquisition(self):
        await self.check_unopened_retirement(expired=False)

    async def test_insufficient_lifetime_preserves_the_original_expiry_refusal(self):
        await self.check_unopened_retirement(expired=True)

    async def check_unopened_retirement(self, *, expired):
        await self.inputs.retire()
        uploads = AcquiredSources()

        inputs = JobInput(
            acknowledged=self.acknowledged,
            reporting=self.reporting,
            diagnostic_secrets=(),
            uploads=uploads,
            host=self.host,
            contribution=self.contribution,
            operation_policy=self.policy,
            retirement_seconds=5,
            expires_at=time.monotonic() + (4 if expired else 60),
        )

        self.addAsyncCleanup(inputs.retire)

        if expired:
            with self.assertRaises(UploadWorkspaceExpired):
                await inputs.open()

        await inputs.retire()
        self.assertIsNone(uploads.observed_membership)
        self.assertEqual(uploads.transfers, 0)
        self.assertTrue(uploads.retired)
        self.assertFalse(self.host.retiring)

    async def test_permission_is_rechecked_after_acquisition_before_dispatch(self):
        checks = count(1)

        def require_execution():
            check_number = next(checks)

            if not (check_number != 3):
                raise RuntimeError(f'Job cancelled at permission check {check_number=}')

        with self.assertRaisesRegex(RuntimeError, 'Job cancelled') as held:
            await self.inputs.inspect_source('upload:fixture', require_execution=require_execution)

        self.assertEqual(self.uploads.transfers, 1)
        self.assertIs(self.inputs.calls.last_failure, held.exception)
        await self.inspect_source()
        self.assertEqual(self.uploads.transfers, 1)
