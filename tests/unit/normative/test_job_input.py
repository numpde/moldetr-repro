"""Job input sessions preserve decisions, reuse receipts and retire readers first."""

from dataclasses import asdict, replace

from provider_core.conversation import ToolRejected
from provider_core.validation.upstream.nmr.v1.upload_response import UploadSet
from unittest.mock import patch

from job_input_fixtures import JobInputCase


class JobInputNormativeTests(JobInputCase):
    async def test_duplicate_open_preserves_the_original_input_session(self):
        with self.assertRaisesRegex(RuntimeError, 'Cannot open this Job input session again'):
            await self.inputs.open()

        await self.select()
        self.assertFalse(self.host.retiring)

    async def test_inspection_and_preparation_read_only_the_selected_uploads(self):
        second = replace(self.uploads.member, upload_ref='upload:second')
        self.uploads.additional_members = (second,)
        self.uploads.limits = replace(self.uploads.limits, total_bytes=len(self.uploads.contents))
        selection = await self.select()

        await self.inputs.inspect_source(second.upload_ref, require_execution=self.require_execution)
        prepared = await self.prepare_input(selection)

        self.assertEqual(self.uploads.transfers, 2)
        self.assertEqual(len(prepared.prediction_input.amplitudes), 6144)

        self.assertEqual(
            [source['source']['upload_ref'] for source in prepared.provenance['sources']],
            [self.uploads.member.upload_ref],
        )

    async def test_inspect_prepare_retire_preserves_provenance_and_cache(self):
        selection = await self.select()

        await self.inspect_source()
        prepared = await self.prepare_input(selection)

        self.assertEqual(len(prepared.prediction_input.amplitudes), 6144)
        self.assertEqual(prepared.provenance['selection_evidence'], asdict(self.evidence))
        self.assertEqual(self.uploads.transfers, 1)
        await self.inputs.retire()
        self.assertTrue(self.uploads.retired)
        self.assertFalse(self.directory.exists())
        self.assertFalse(self.host.retiring)

    async def test_confirmed_rejection_allows_correction_in_the_same_analysis(self):
        selection = await self.select()
        calls = self.inputs.calls

        with self.assertRaises(ToolRejected) as rejected:
            await self.prepare_input(replace(selection, frequency_mhz=-9876.))

        self.assertNotIn('-9876', str(rejected.exception))
        self.assertEqual(rejected.exception.input_origins, frozenset())

        await self.prepare_input(selection)
        self.assertIs(self.inputs.calls, calls)
