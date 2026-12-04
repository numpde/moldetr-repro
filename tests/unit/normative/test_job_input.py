"""Job input sessions preserve decisions, reuse receipts and retire readers first."""

from dataclasses import asdict, replace

from provider_core.conversation import ToolRejected
from nmr_diagnostics import render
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
            [
                source['source']['upload_ref']
                for source in prepared.provenance['sources']
            ],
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
            await self.prepare_input(replace(selection, frequency_mhz=-9876.0))

        self.assertNotIn('-9876', str(rejected.exception))
        (source,) = self.inputs.input_diagnostics

        self.assertEqual(rejected.exception.input_origins, frozenset({source.failure_snapshot.origin}))

        feedback = render(
            rejected.exception.retained_diagnostic(),
            allowed=self.reporting.diagnostic_categories.model_categories,
            origins=rejected.exception.input_origins,
        )

        self.assertIn('-9876', feedback)

        await self.prepare_input(selection)
        self.assertIs(self.inputs.calls, calls)

    async def test_worker_coverage_bounds_survive_correction_and_reader_retirement(self):
        selection = await self.select()

        with self.assertRaises(ToolRejected) as rejected:
            await self.prepare_input(replace(selection, window=replace(selection.window, ppm_left=4.0)))

        (source,) = self.inputs.input_diagnostics

        feedback = render(
            rejected.exception.retained_diagnostic(),
            allowed=self.reporting.diagnostic_categories.model_categories,
            origins=rejected.exception.input_origins,
        )

        await self.inputs.retire()
        terminal = source.job_text(self.acknowledged, outcome_summary='Cannot prepare the selected region.')

        for surface in (feedback, terminal):
            self.assertIn('source_ppm_left=3.0', surface)
            self.assertIn('source_ppm_right=0.0', surface)
            self.assertIn('ppm_left=4.0', surface)
            self.assertNotIn('unsupported value', surface)

        self.assertFalse(self.directory.exists())
        self.assertIs(source, self.inputs.input_diagnostics[0])
