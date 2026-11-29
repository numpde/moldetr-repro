"""Operational faults and expired model windows do not invite new preparation."""

from types import SimpleNamespace
import time
from unittest.mock import AsyncMock, Mock, patch

from provider_core.interpreter import ModelReportedInterpretationProblem, ModelWindowExpired
from provider_core.hosting import DispatchState, Failure, Observation, ResourceState, StartDeadlineExpired
from provider_core.submission import Submission

from job_input import interpret
from job_input_fixtures import JobInputCase


class InputInterpretationRefusalTests(JobInputCase):
    async def test_submit_deadline_expiry_before_admission_allows_another_model(self):
        expired = StartDeadlineExpired('Fixture start window expired')

        with patch.object(Submission, 'submit', side_effect=expired):
            with self.assertRaises(ModelWindowExpired) as handed_off:
                await self.inspect_source()

        self.assertIs(handed_off.exception.__cause__, expired)
        self.assertIsNone(self.inputs.submission.operation)
        await self.inspect_source()

    async def test_only_settled_unstarted_deadline_failure_allows_another_model(self):
        expired = StartDeadlineExpired('Fixture start window expired')

        observation = SimpleNamespace(
            finished=True,
            dispatch=DispatchState.NOT_STARTED,
            resources=ResourceState.RELEASED,
            failures=(Failure('start', expired),),
        )

        submission = SimpleNamespace(
            operation=object(),
            submit=Mock(return_value=object()),
            wait=AsyncMock(return_value=observation),
        )

        with patch.object(Submission, 'from_call', return_value=submission):
            with self.assertRaises(ModelWindowExpired) as handed_off:
                await self.inspect_source()

        self.assertIs(handed_off.exception.__cause__, expired)
        await self.inspect_source()

    async def assert_deadline_failure_stays_unresolved(self, *, failures, dispatch):
        observation = SimpleNamespace(
            finished=True,
            dispatch=dispatch,
            resources=ResourceState.RELEASED,
            failures=failures,
        )

        observation.require_result = lambda: Observation.require_result(observation)

        submission = SimpleNamespace(
            operation=object(),
            submit=Mock(return_value=object()),
            wait=AsyncMock(return_value=observation),
        )

        with patch.object(Submission, 'from_call', return_value=submission):
            with self.assertRaises((StartDeadlineExpired, BaseExceptionGroup)):
                await self.inspect_source()

        with self.assertRaisesRegex(RuntimeError, 'settled Job input session'):
            await self.inspect_source()

    async def test_body_deadline_exception_does_not_authorize_replay(self):
        await self.assert_deadline_failure_stays_unresolved(
            failures=(Failure('call', StartDeadlineExpired('Fixture body failure')),),
            dispatch=DispatchState.STARTED,
        )

    async def test_start_deadline_with_cleanup_failure_does_not_authorize_replay(self):
        await self.assert_deadline_failure_stays_unresolved(
            failures=(Failure('start', StartDeadlineExpired('Fixture start expiry')), Failure('cleanup', RuntimeError('Fixture cleanup failure'))),
            dispatch=DispatchState.NOT_STARTED,
        )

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
                require_execution=self.require_execution,
            )

        self.assertEqual(self.uploads.transfers, 0)
        self.assertIsNone(self.inputs.submission)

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
                require_execution=self.require_execution,
            )

        self.assertIn('Two suitable proton spectra', report.exception.model_summary)
        self.assertIsNone(self.inputs.submission)
