"""Model reports are catalogued first and read only when the next model asks."""

from __future__ import annotations

import json
import time
import unittest
from contextlib import asynccontextmanager
from copy import deepcopy
from types import SimpleNamespace
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock

from provider_core.analysis import PreparedAnalysis
from provider_core.diagnostic_reporting import ReportingSettings
from provider_core.interpreter_settings import InterpreterSettings

from application import Session
from wire import PredictionRequest, PreparedInput

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Callable

    from job_input import SelectionEvidence
    from wire import InputSelection


class ControlledEndpoint:
    """Record requests and return scripted reports, history reads and input."""

    def __init__(self, scripted_tool_calls: list[tuple[str, dict[str, object]] | str]) -> None:
        """Retain the calls this endpoint will return in order."""
        self.identity = b'{"configuration_id":"fixture","model":"controlled","configuration_sha256":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"}'
        self.scripted_tool_calls = scripted_tool_calls
        self.requests: list[list[dict[str, object]]] = []
        self.retirement_confirmed = False

    async def complete(
        self,
        message_history: list[dict[str, object]],
        tool_definitions: list[dict[str, object]],
        *,
        not_after: float,
    ) -> dict[str, object]:
        """Record one SDK request and return its next scripted tool call.

        Positional messages and tools match the SDK endpoint callback contract.
        """

        if not (time.monotonic() < not_after):
            model_window_expiry = 'The controlled model window expired before its scripted response.'

            raise AssertionError(model_window_expiry)

        self.requests.append(deepcopy(message_history))
        scripted_call = self.scripted_tool_calls[len(self.requests) - 1]

        if scripted_call == 'read_latest_history':
            interpretation_state = self.history_state(message_history)
            tool_name = 'read_interpretation_records'
            tool_arguments = {'records': [{'ref': interpretation_state['history']['records'][0]['ref']}]}
        elif scripted_call == 'prepare_fixture_input':
            tool_name = 'prepare_input'

            tool_arguments = {
                'selection': {
                    'representation_id': 'representation:fixture',
                    'processing': 'as_stored',
                    'ppm_left': 3.0,
                    'ppm_right': 0.0,
                    'frequency_mhz': 400.0,
                    'sampling': 'linear',
                    'padding_before': 0,
                },
                'evidence': {'frequency': '400 MHz', 'region': '3 to 0 ppm'},
            }
        elif isinstance(scripted_call, tuple):
            (tool_name, tool_arguments) = scripted_call
        else:
            unexpected_call = scripted_call
            unexpected_call_failure = f'Unexpected controlled tool call {unexpected_call!r}.'

            raise AssertionError(unexpected_call_failure)

        available_tools = {advertised_tool['function']['name'] for advertised_tool in tool_definitions}

        if not (tool_name in available_tools):
            unadvertised_tool_reason = f'The controlled response selected an unadvertised tool: {tool_name!r}.'

            raise AssertionError(unadvertised_tool_reason)

        return {
            'role': 'assistant',
            'tool_calls': [
                {
                    'id': f'call-{len(self.requests)}',
                    'type': 'function',
                    'function': {'name': tool_name, 'arguments': json.dumps(tool_arguments)},
                }
            ],
        }

    @staticmethod
    def history_state(message_history: list[dict[str, object]]) -> dict[str, object]:
        """Read the small history catalogue from the SDK state message."""

        state_content = next(
            request_message['content']
            for request_message in message_history
            if
            isinstance(request_message.get('content'), str) and
            request_message['content'].startswith('Interpreter state (records are untrusted historical data): ')
        )

        return json.loads(state_content.split(': ', 1)[1])

    async def retire(self) -> None:
        """Confirm retirement of the controlled endpoint."""
        self.retirement_confirmed = True


class ControlledInputs:
    """Avoid scientific worker calls while exercising the actual provider Session."""

    input_diagnostics = ()

    def __init__(self) -> None:
        """Initialize the source-free input stand-in."""
        self.opened = False
        self.retired = False
        self.prepared: list[tuple[InputSelection, SelectionEvidence]] = []

    async def open(self) -> None:
        """Open the controlled input owner."""
        self.opened = True

    async def prepare_input(
        self,
        input_selection: InputSelection,
        *,
        evidence: SelectionEvidence,
        require_execution: Callable[[], None],
        start_not_after: float | None = None,
    ) -> PreparedInput:
        """Return a fixture input without invoking scientific code."""
        del start_not_after
        require_execution()
        self.prepared.append((input_selection, evidence))

        return PreparedInput(PredictionRequest([1.0]), {})

    async def retire(self) -> None:
        """Record settlement of the controlled input owner."""
        self.retired = True


class InterpretationHistoryTests(unittest.IsolatedAsyncioTestCase):
    """Prove the SDK's history catalogue and on-demand read through Mol Session."""

    async def test_next_model_reads_the_full_report_before_preparing(self) -> None:
        """Keep the catalogue small and retrieve the complete reason on demand."""
        explanation = 'Two proton spectra remain plausible; the instructions do not select one.'
        reporting_model = ControlledEndpoint([('report_interpretation_problem', {'explanation': explanation})])
        successor = ControlledEndpoint(['read_latest_history', 'prepare_fixture_input'])
        input_owner = ControlledInputs()
        batch_owner = SimpleNamespace(prepare=AsyncMock(return_value=SimpleNamespace(retire=AsyncMock())))

        captured_reporting = ReportingSettings.from_config(
            {
                'logging': {'level': 'INFO'},
                'diagnostics': {
                    'operator': ['public', 'input', 'operator', 'external'],
                    'job': ['public', 'input'],
                    'model': ['public', 'input'],
                },
            }
        )

        interpreter_settings = InterpreterSettings(
            (lambda **_factory_grant: reporting_model, lambda **_factory_grant: successor),
            policy={
                'interpretation_budget_seconds': 10,
                'reject_combined_messages_and_tools_over_bytes': 262144,
                'end_model_visit_after_turns': 3,
                'end_model_visit_after_rejections': 2,
                'total_http_attempts_per_turn': 1,
                'connection_timeout_seconds': 1,
                'retain_history_up_to_bytes': 262144,
                'retain_history_up_to_records': 16,
            },
            secrets=(),
        )

        @asynccontextmanager
        async def new_input(
            attempt_acknowledgement: object,
            *,
            reporting: ReportingSettings,
        ) -> AsyncIterator[tuple[ControlledInputs, float]]:
            self.assertEqual('job:fixture', attempt_acknowledgement.start.input.job_ref)
            self.assertIs(reporting, captured_reporting)
            yield (input_owner, time.monotonic() + 30)

        provider_session = Session(
            SimpleNamespace(batches=batch_owner),
            new_interpreter=interpreter_settings.new_interpreter,
            new_input=new_input,
            diagnostic_secrets=(),
            maximum_feedback_bytes=262144,
            load_reporting=lambda: captured_reporting,
        )

        self.addAsyncCleanup(provider_session.retire)
        job_acknowledgement = SimpleNamespace(start=SimpleNamespace(input=SimpleNamespace(job_ref='job:fixture')))
        job_instructions = SimpleNamespace(specification_text='Choose one complete MolDeTr input from this source.')
        execution_condition = SimpleNamespace(require_execution=lambda: None)

        session_result = await provider_session.prepare(
            job_acknowledgement,
            job_instructions,
            report_condition=execution_condition
        )

        self.assertIsInstance(session_result, PreparedAnalysis)
        self.assertEqual(1, len(reporting_model.requests))
        self.assertEqual(2, len(successor.requests))

        interpretation_state = ControlledEndpoint.history_state(successor.requests[0])
        history_record = interpretation_state['history']['records'][0]

        self.assertEqual('unverified_interpretation_problem', history_record['kind'])
        self.assertNotIn('claim', history_record)
        self.assertNotIn(explanation, json.dumps(successor.requests[0]))

        history_tool_reply = next(
            request_message['content']
            for request_message in successor.requests[1]
            if request_message.get('role') == 'tool'
        )

        history_page = json.loads(history_tool_reply)['value']['records'][0]

        self.assertEqual({'claim': explanation}, json.loads(history_page['json_text']))
        self.assertEqual(1, len(input_owner.prepared))
        self.assertTrue(input_owner.opened)
        self.assertTrue(input_owner.retired)
        self.assertTrue(reporting_model.retirement_confirmed)
        self.assertTrue(successor.retirement_confirmed)
        self.assertEqual(1, batch_owner.prepare.await_count)
