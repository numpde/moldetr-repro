"""Real input interpretation with a controlled prediction participant."""

from contextlib import asynccontextmanager
from dataclasses import asdict
from types import SimpleNamespace
from unittest.mock import AsyncMock

from provider_core.model_feedback import feedback_document
from provider_core.diagnostic_reporting import ReportingSettings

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
        async def new_input(job_ref, *, reporting):
            self.assertEqual(job_ref, self.uploads.job_ref)
            self.events.append('input_enter')

            yield (self.inputs, self.inputs.workspace.expires_at - 5)
            self.events.append('input_exit')

        async def conduct_interpretation(*, messages, tools, dispatch, not_after):
            inspected = await dispatch('inspect_source', {'upload_ref': self.uploads.member.upload_ref}, not_after=not_after)
            inventory = feedback_document(inspected.value)

            proposal = {
                'selection': {
                    'representation_id': inventory['representations'][0]['id'],
                    'processing': 'as_stored',
                    'ppm_left': 3.,
                    'ppm_right': 0.,
                    'frequency_mhz': 400.,
                    'sampling': 'linear',
                    'padding_before': 0,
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
            load_reporting=ReportingSettings.load,
        )

        self.addAsyncCleanup(self.application.retire)

        # JobInputCase opens the real SDK fixture; production Session owns open.
        self.inputs.open = AsyncMock()

        self.instructions = SimpleNamespace(job_ref=self.uploads.job_ref, specification_text='Use the proton spectrum at 400 MHz from 3 to 0 ppm.')
        self.condition = SimpleNamespace(require_execution=self.require_execution)

    async def prepare_application(self):
        return await self.application.prepare(None, self.instructions, report_condition=self.condition)
