"""Input readers settle before the actual calibrated request joins a batch."""

import json
from provider_core.analysis import AnalysisSuccess
from application_fixtures import ApplicationCase


class ApplicationTests(ApplicationCase):
    async def test_prepare_execute_and_retire_preserve_actual_input_provenance(self):
        prepared = await self.prepare_application()

        self.assertEqual(self.events, ['input_enter', 'input_exit', 'reserve'])
        self.assertEqual(len(self.application.supplied.prediction_input.amplitudes), 6144)
        outcome = await self.application.execute(prepared, report_condition=self.condition)

        self.assertIsInstance(outcome, AnalysisSuccess)
        report = json.loads(outcome.result.content)

        self.assertEqual(report['prediction']['predictions'], [])
        self.assertEqual(report['provenance']['sources'][0]['sha256'], self.uploads.member.content_hash)
        await self.application.retire()
        self.participation.retire.assert_awaited_once()
