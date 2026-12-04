"""Real input interpretation with a controlled prediction participant."""

from contextlib import asynccontextmanager
from dataclasses import asdict
from copy import deepcopy
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

from provider_core.model_feedback import feedback_document
from provider_core.diagnostic_reporting import ReportingSettings
from provider_core.interpreter_settings import InterpreterSettings
from provider_core.attempt_record import AcknowledgedAttempt
from provider_core.validation.upstream.nmr.v1.job_input import VerifiedJobInput

from application import Session
from job_input_fixtures import JobInputCase
from wire import PredictionResult


class ApplicationCase(JobInputCase):
    async def asyncSetUp(self):
        await super().asyncSetUp()
        self.events = []
        self.participation = SimpleNamespace(execute=AsyncMock(return_value=PredictionResult([])), retire=AsyncMock())

        async def reserve(prediction):
            self.assertFalse(self.directory.exists())
            self.assertTrue(self.uploads.retired)
            self.events.append('reserve')

            return self.participation

        @asynccontextmanager
        async def new_input(acknowledged: AcknowledgedAttempt, *, reporting: ReportingSettings):
            self.assertIs(acknowledged, self.acknowledged)
            self.assertEqual(acknowledged.start.input.job_ref, self.uploads.job_ref)
            self.assertIs(reporting, self.reporting)
            self.events.append('input_enter')

            yield (self.inputs, self.inputs.workspace.expires_at - 5)
            self.events.append('input_exit')

        async def conduct_interpretation(*, messages, tools, dispatch, not_after):
            inspected = await dispatch(
                'inspect_source',
                {'upload_ref': self.uploads.member.upload_ref},
                not_after=not_after
            )

            inventory = feedback_document(inspected.value)

            proposal = {
                'selection': {
                    'representation_id': inventory['representations'][0]['id'],
                    'processing': 'as_stored',
                    'frequency_mhz': 400.0,
                    'window': {'ppm_left': 3.0, 'ppm_right': 0.0, 'sampling': 'linear', 'padding_before': 0},
                },
                'evidence': asdict(self.evidence),
            }

            accepted = await dispatch('prepare_input', proposal, not_after=not_after)

            return SimpleNamespace(value=accepted.value)

        self.interpreter = SimpleNamespace(run=AsyncMock(side_effect=conduct_interpretation), retire=AsyncMock())

        self.application = Session(
            SimpleNamespace(batches=SimpleNamespace(prepare=AsyncMock(side_effect=reserve))),
            new_interpreter=lambda **settings: self.interpreter,
            new_input=new_input,
            diagnostic_secrets=(),
            maximum_feedback_bytes=262144,
            load_reporting=lambda: self.reporting,
        )

        self.addAsyncCleanup(self.application.retire)

        # JobInputCase opens the real SDK fixture; production Session owns open.
        self.inputs.open = AsyncMock()

        self.instructions = VerifiedJobInput(
            self.acknowledged.start.input,
            b'Use the proton spectrum at 400 MHz from 3 to 0 ppm.'
        )

        self.condition = SimpleNamespace(require_execution=self.require_execution)

    async def prepare_application(self):
        return await self.application.prepare(self.acknowledged, self.instructions, report_condition=self.condition)

    def use_region_script(self, *, ppm_left: float) -> list[list[dict]]:
        """Select real worker observations through the installed SDK interpreter."""
        requests = []

        async def complete(messages: list[dict], tools: list[dict], *, not_after: float) -> dict:
            requests.append(deepcopy(messages))

            if len(requests) == 1:
                (name, arguments) = ('inspect_source', {'upload_ref': self.uploads.member.upload_ref})
            else:
                inspection = next(item['content'] for item in messages if item.get('role') == 'tool')
                inventory = json.loads(inspection)['value']

                self.assertIn('representations', inventory)
                name = 'prepare_input'

                arguments = {
                    'selection': {
                        'representation_id': inventory['representations'][0]['id'],
                        'processing': 'as_stored',
                        'frequency_mhz': 400.0,
                        'window': {'ppm_left': ppm_left, 'ppm_right': 0.0, 'sampling': 'linear', 'padding_before': 0},
                    },
                    'evidence': asdict(self.evidence),
                }

            return {
                'role': 'assistant',
                'tool_calls': [
                    {
                        'id': f'call-{len(requests)}',
                        'type': 'function',
                        'function': {'name': name, 'arguments': json.dumps(arguments)},
                    }
                ],
            }

        model = SimpleNamespace(
            identity=b'{"configuration_id":"fixture","model":"fixture","configuration_sha256":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"}',
            complete=complete,
            retire=AsyncMock(),
            retirement_confirmed=True,
        )

        settings = InterpreterSettings(
            (lambda **grant: model,),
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
            secrets=self.application.diagnostic_secrets,
        )

        self.application.new_interpreter = settings.new_interpreter

        return requests
