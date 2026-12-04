"""The interpreter selects actual Upload representations through typed SDK tools."""

from dataclasses import asdict
from types import SimpleNamespace
from provider_core.diagnostic_reporting import ReportingSettings
import time
from unittest.mock import AsyncMock, patch

from provider_core.conversation import ToolFinished, ToolRejected
from provider_core.model_feedback import feedback_document

from job_input import interpret
from job_input_fixtures import JobInputCase
from wire import ExplicitWindow, InputSelection


class InputInterpretationTests(JobInputCase):
    async def test_list_inspect_correct_and_prepare_use_the_same_analysis(self):
        calls = self.inputs.calls

        async def conduct_interpretation(*, messages, tools, dispatch, not_after):
            self.assertIn('untrusted scientific', messages[0]['content'])

            self.assertEqual(
                {
                    tool['function']['name']
                    for tool in tools
                },
                {
                    'list_uploads',
                    'inspect_source',
                    'prepare_input',
                    'report_interpretation_problem',
                },
            )

            prepare_schema = next(
                tool['function']['parameters']
                for tool in tools
                if tool['function']['name'] == 'prepare_input'
            )

            emitted_schema = str(prepare_schema)

            self.assertIn('CenterWindow', emitted_schema)
            self.assertIn('ExplicitWindow', emitted_schema)
            self.assertIn('interval_quote', emitted_schema)

            listed = await dispatch('list_uploads', {}, not_after=not_after)
            membership = feedback_document(listed.value)

            self.assertEqual(membership['members'][0]['upload_ref'], self.uploads.member.upload_ref)

            inspected = await dispatch(
                'inspect_source',
                {'upload_ref': self.uploads.member.upload_ref},
                not_after=not_after
            )

            inventory = feedback_document(inspected.value)
            identity = inventory['representations'][0]['id']

            proposal = {
                'selection': {
                    'representation_id': identity,
                    'processing': 'as_stored',
                    'frequency_mhz': -1.0,
                    'window': {'ppm_left': 3.0, 'ppm_right': 0.0, 'sampling': 'linear', 'padding_before': 0},
                },
                'evidence': asdict(self.evidence),
            }

            for interval_quote in ('from 2 to 1 ppm', None):
                evidence = {**proposal['evidence']}

                if interval_quote is None:
                    evidence.pop('interval_quote')
                else:
                    evidence['interval_quote'] = interval_quote

                with patch.object(self.inputs, 'prepare_input', wraps=self.inputs.prepare_input) as prepare_input:
                    with self.assertRaises(ToolRejected):
                        await dispatch('prepare_input', {**proposal, 'evidence': evidence}, not_after=not_after)

                    prepare_input.assert_not_awaited()

            with self.assertRaises(ToolRejected):
                await dispatch('prepare_input', proposal, not_after=not_after)

            proposal['selection']['frequency_mhz'] = 400.0
            accepted = await dispatch('prepare_input', proposal, not_after=not_after)

            self.assertIsInstance(accepted, ToolFinished)

            return SimpleNamespace(value=accepted.value)

        interpreter = SimpleNamespace(run=AsyncMock(side_effect=conduct_interpretation))

        prepared = await interpret(
            interpreter,
            'Use the proton spectrum at 400 MHz from 3 to 0 ppm.',
            inputs=self.inputs,
            not_after=time.monotonic() + 30,
            maximum_feedback_bytes=262144,
            diagnostic_secrets=(),
            reporting=ReportingSettings.load(),
            require_execution=self.require_execution,
        )

        self.assertEqual(len(prepared.prediction_input.amplitudes), 6144)
        self.assertIs(self.inputs.calls, calls)
        self.assertEqual(self.uploads.transfers, 1)

    async def test_malformed_tool_arguments_do_not_reach_science(self):
        async def conduct_interpretation(*, messages, tools, dispatch, not_after):
            with self.assertRaises(ToolRejected):
                await dispatch('inspect_source', {'upload_ref': 123}, not_after=not_after)

            self.assertIsNone(self.inputs.calls.last_failure)
            self.assertEqual(self.uploads.transfers, 0)

            return SimpleNamespace(value='fixture stop')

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

    async def test_feedback_budget_refusal_does_not_remove_the_inspected_choice(self):
        async def conduct_interpretation(*, messages, tools, dispatch, not_after):
            observed = []
            original = self.inputs.inspect_source

            async def record_inspection(*args, **kwargs):
                inventory = await original(*args, **kwargs)

                observed.append(inventory)

                return inventory

            with patch.object(self.inputs, 'inspect_source', side_effect=record_inspection):
                with self.assertRaises(ToolRejected):
                    await dispatch(
                        'inspect_source',
                        {'upload_ref': self.uploads.member.upload_ref},
                        not_after=not_after
                    )

            (representation,) = observed[0].representations
            selection = InputSelection(representation.id, 'as_stored', 400.0, ExplicitWindow(3.0, 0.0, 'linear', 0))
            prepared = await self.prepare_input(selection)

            self.assertEqual(len(prepared.prediction_input.amplitudes), 6144)
            self.assertEqual(self.uploads.transfers, 1)

            return SimpleNamespace(value='fixture stop')

        await interpret(
            SimpleNamespace(run=AsyncMock(side_effect=conduct_interpretation)),
            'Inspect the Upload.',
            inputs=self.inputs,
            not_after=time.monotonic() + 30,
            maximum_feedback_bytes=1,
            diagnostic_secrets=(),
            reporting=ReportingSettings.load(),
            require_execution=self.require_execution,
        )
