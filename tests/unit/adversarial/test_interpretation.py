"""Operational faults and expired model windows do not invite new preparation."""

from types import SimpleNamespace
from provider_core.diagnostic_reporting import ReportingSettings
import time
from unittest.mock import AsyncMock, Mock, patch

from provider_core.interpreter import ModelReportedInterpretationProblem, ModelWindowExpired

from job_input import interpret
from job_input_fixtures import JobInputCase


class InputInterpretationRefusalTests(JobInputCase):
    async def test_expired_start_window_allows_same_analysis_after_confirmed_no_start(self):
        calls = self.inputs.calls

        with self.assertRaises(ModelWindowExpired):
            await self.inputs.inspect_source('upload:fixture', require_execution=self.require_execution, start_not_after=time.monotonic() - 1)

        self.assertTrue(calls.last_call_start_deadline_expired)
        await self.inspect_source()
        self.assertIs(self.inputs.calls, calls)
        self.assertEqual(self.uploads.transfers, 1)

    async def test_expired_model_window_stops_before_download(self):
        async def conduct_interpretation(*, messages, tools, dispatch, not_after):
            return await dispatch('inspect_source', {'upload_ref': self.uploads.member.upload_ref}, not_after=time.monotonic() - 1)

        with self.assertRaises(ModelWindowExpired):
            await interpret(
                SimpleNamespace(run=AsyncMock(side_effect=conduct_interpretation)),
                'Inspect the Upload.',
                inputs=self.inputs,
                not_after=time.monotonic() + 30,
                maximum_feedback_bytes=262144,
                diagnostic_secrets=(),
                reporting=ReportingSettings.load(),
                require_execution=self.require_execution,
            )

        self.assertEqual(self.uploads.transfers, 0)
        self.assertIsNone(self.inputs.calls.last_failure)

    async def test_operational_reader_failure_escapes_the_tool_correction_path(self):
        async def conduct_interpretation(*, messages, tools, dispatch, not_after):
            with patch.object(self.inputs, 'inspect_source', side_effect=OSError('fixture storage failure')):
                return await dispatch('inspect_source', {'upload_ref': self.uploads.member.upload_ref}, not_after=not_after)

        with self.assertRaisesRegex(OSError, 'fixture storage failure'):
            await interpret(
                SimpleNamespace(run=AsyncMock(side_effect=conduct_interpretation)),
                'Inspect the Upload.',
                inputs=self.inputs,
                not_after=time.monotonic() + 30,
                maximum_feedback_bytes=262144,
                diagnostic_secrets=(),
                reporting=ReportingSettings.load(),
                require_execution=self.require_execution,
            )

    async def test_model_problem_remains_an_unverified_interpretation_report(self):
        async def conduct_interpretation(*, messages, tools, dispatch, not_after):
            return await dispatch('report_interpretation_problem', {'explanation': 'Two suitable proton spectra; the Job does not select one.'}, not_after=not_after)

        with self.assertRaises(ModelReportedInterpretationProblem) as report:
            await interpret(
                SimpleNamespace(run=AsyncMock(side_effect=conduct_interpretation)),
                'Choose a spectrum.',
                inputs=self.inputs,
                not_after=time.monotonic() + 30,
                maximum_feedback_bytes=262144,
                diagnostic_secrets=(),
                reporting=ReportingSettings.load(),
                require_execution=self.require_execution,
            )

        self.assertIn('Two suitable proton spectra', report.exception.model_summary)
        self.assertIsNone(self.inputs.calls.last_failure)
