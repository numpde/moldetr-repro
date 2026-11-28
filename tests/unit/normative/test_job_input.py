"""Job input sessions preserve decisions, reuse receipts and retire readers first."""

from dataclasses import asdict, replace

from provider_core.contribution_errors import CallRejected

from job_input_fixtures import JobInputCase


class JobInputNormativeTests(JobInputCase):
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
        analysis = self.inputs.analysis

        with self.assertRaises(CallRejected):
            await self.prepare_input(replace(selection, frequency_mhz=0.))

        await self.prepare_input(selection)
        self.assertIs(self.inputs.analysis, analysis)
