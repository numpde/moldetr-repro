"""Only a verified completed entry can become a public scientific failure."""

from unittest.mock import AsyncMock
from provider_core.analysis import AnalysisFailure, AnalysisOutcomeUnresolved
from provider_core.diagnostic_reporting import AttemptDiagnostic, ReportingSettings
from provider_core.interpreter import InterpretationFailed
from nmr_diagnostics import DiagnosticError, snapshot
from application import FailureCode
from application_fixtures import ApplicationCase
from wire import ModelFailure


class ApplicationRefusalTests(ApplicationCase):
    async def test_actual_worker_refusal_reaches_model_correction_and_terminal_after_retirement(self) -> None:
        import json

        requests = self.use_region_script(ppm_left=4.)
        outcome = await self.prepare_application()
        self.assertIsInstance(outcome, AnalysisFailure)
        self.assertIs(outcome.code, FailureCode.INTERPRETATION_FAILED)
        await self.application.retire()
        self.assertFalse(self.directory.exists())
        self.assertTrue(self.uploads.retired)
        self.application.provider.batches.prepare.assert_not_awaited()
        self.assertEqual(2, len(outcome.input_diagnostics))
        correction = next(item['content'] for item in reversed(requests[-1]) if item.get('role') == 'tool')
        terminal = AttemptDiagnostic(self.acknowledged, outcome.error, reporting=self.reporting, input_diagnostics=outcome.input_diagnostics)
        document = terminal.job_diagnostic(self.acknowledged)
        text = terminal.job_text(self.acknowledged, outcome_summary=outcome.message, maximum_characters=768)
        for surface in (correction, text):
            self.assertIn('InputReadError', surface)
            for fact in ('ppm_left=4.0', 'ppm_right=0.0', 'source_ppm_left=3.0', 'source_ppm_right=0.0'):
                self.assertIn(fact, surface)
            self.assertNotIn('unsupported value', surface)
        self.assertLessEqual(len(text), 768)
        self.assertIn('"value": 3.0', json.dumps(document))
        self.assertIn('"value": 0.0', json.dumps(document))
        self.assertEqual(outcome.error.occurrence, document['nodes'][0]['occurrence'])
        self.assertIs(outcome.input_diagnostics[0], self.inputs.input_diagnostics[0])

        from provider_core.analysis import AnalysisSuccess, PreparedAnalysis
        from provider_core.validation.upstream.nmr.v1.job_input import VerifiedJobInput
        from application import Session
        from job_input import JobInput
        from job_input_fixtures import AcquiredSources, acknowledged_job
        import time

        previous = self.application
        await previous.retire()
        self.uploads = AcquiredSources()
        self.uploads.job_ref = 'job:following'
        self.acknowledged = acknowledged_job(self.uploads.job_ref)
        self.inputs = JobInput(
            acknowledged=self.acknowledged, reporting=self.reporting, diagnostic_secrets=(),
            uploads=self.uploads, host=self.host, contribution=self.contribution,
            operation_policy=self.policy, retirement_seconds=5, expires_at=time.monotonic() + 60,
        )
        self.addAsyncCleanup(self.inputs.retire)
        self.instructions = VerifiedJobInput(self.acknowledged.start.input, b'Use the proton spectrum at 400 MHz from 3 to 0 ppm.')
        self.application = Session(
            previous.provider, new_interpreter=previous.new_interpreter, new_input=previous.new_input,
            diagnostic_secrets=(), maximum_feedback_bytes=previous.maximum_feedback_bytes,
            load_reporting=lambda: self.reporting,
        )
        self.addAsyncCleanup(self.application.retire)
        self.use_region_script(ppm_left=3.)
        prepared = await self.prepare_application()
        self.assertIsInstance(prepared, PreparedAnalysis)
        success = await self.application.execute(prepared, report_condition=self.condition)
        self.assertIsInstance(success, AnalysisSuccess)
        previous.provider.batches.prepare.assert_awaited_once()
        self.assertEqual((), self.inputs.input_diagnostics)
        self.assertFalse(self.host.retiring)
        with self.assertRaises(ValueError):
            AttemptDiagnostic(self.acknowledged, outcome.error, reporting=self.reporting, input_diagnostics=outcome.input_diagnostics)

    async def test_completed_model_failure_keeps_its_original_occurrence(self):
        diagnostic = snapshot(DiagnosticError(t'Fixture model rejected the selected spectrum.'))
        self.participation.execute.return_value = ModelFailure(diagnostic)
        prepared = await self.prepare_application()
        outcome = await self.application.execute(prepared, report_condition=self.condition)

        self.assertIsInstance(outcome, AnalysisFailure)
        self.assertIs(outcome.code, FailureCode.MODEL_FAILED)
        self.assertEqual(outcome.error.occurrence, diagnostic.occurrence)

    async def test_unknown_model_result_is_not_published_or_replayed(self):
        original = OSError('Fixture reply lost after dispatch')
        self.participation.execute.side_effect = original
        prepared = await self.prepare_application()

        with self.assertRaises(AnalysisOutcomeUnresolved) as held:
            await self.application.execute(prepared, report_condition=self.condition)

        self.assertIs(held.exception.__cause__, original)
        self.participation.execute.assert_awaited_once()

        with self.assertRaisesRegex(ValueError, 'unused prepared input'):
            await self.application.execute(prepared, report_condition=self.condition)

    async def test_interpreter_exhaustion_retires_sources_without_reserving_model_work(self) -> None:
        original = InterpretationFailed((), ())
        self.interpreter.run.side_effect = original
        outcome = await self.prepare_application()

        self.assertIsInstance(outcome, AnalysisFailure)
        self.assertIs(outcome.code, FailureCode.INTERPRETATION_FAILED)
        self.application.provider.batches.prepare.assert_not_awaited()
        await self.application.retire()
        self.assertFalse(self.directory.exists())

    async def test_retirement_failure_keeps_the_selected_input_failure_and_original_owner(self) -> None:
        self.use_region_script(ppm_left=4.)
        original_retire = self.inputs.retire
        self.inputs.retire = AsyncMock(side_effect=OSError('Fixture reader retirement unconfirmed'))

        try:
            outcome = await self.prepare_application()
            self.assertIsInstance(outcome, AnalysisFailure)
            self.assertTrue(outcome.input_diagnostics)
            with self.assertRaises(OSError):
                await self.application.retire()

            self.assertIs(self.application.inputs, self.inputs)
            self.assertTrue(self.inputs.input_diagnostics)
            self.application.provider.batches.prepare.assert_not_awaited()
        finally:
            self.inputs.retire = original_retire
            await self.application.retire()
        self.assertFalse(self.directory.exists())
        self.assertIs(outcome.input_diagnostics[0], self.inputs.input_diagnostics[0])

    async def test_revoked_permission_after_reader_startup_prevents_upload_inspection(self):
        from contextlib import asynccontextmanager
        from types import SimpleNamespace

        permission = SimpleNamespace(admitted=True)

        def require_execution():
            if not (permission.admitted):
                raise RuntimeError(f'Fixture phase revoked during reader startup: {permission.admitted=}')

        @asynccontextmanager
        async def started_reader(acknowledged, *, reporting):
            permission.admitted = False

            yield (self.inputs, self.inputs.workspace.expires_at - 5)

        self.application.new_input = started_reader

        self.inputs.open.reset_mock()

        with self.assertRaisesRegex(RuntimeError, 'revoked during reader startup'):
            await self.application.prepare(self.acknowledged, self.instructions, report_condition=SimpleNamespace(require_execution=require_execution))

        self.inputs.open.assert_not_awaited()
        self.application.provider.batches.prepare.assert_not_awaited()

    async def test_host_constructor_refusal_closes_the_untransferred_runner_socket(self):
        from contextlib import asynccontextmanager
        from types import SimpleNamespace
        from unittest.mock import Mock, patch
        import pathlib

        from application import open_application
        from provider_core.runner_session import RunnerSession

        runner = RunnerSession(pathlib.Path('/tmp/unused-input.sock'), role='input-refusal', expected_lock_identity=(1, 1), startup_seconds=1, retirement_seconds=1)

        self.addCleanup(runner.close)
        self.assertGreaterEqual(runner.control.fileno(), 0)
        original = ValueError('Fixture host capacity refused')
        reader_settings = SimpleNamespace(backend='process', create_host=Mock(side_effect=original))
        batches = AsyncMock()

        @asynccontextmanager
        async def configured_provider():
            yield SimpleNamespace(batches=batches)

        clients = SimpleNamespace(new_api=Mock())
        interpreter_settings = SimpleNamespace(new_interpreter=Mock(), diagnostic_secrets=())

        deployment = {
            'service': {'maximum_preparations': 1},
            'input_execution': {},
            'input_runner': {},
            'input': {
                'limits': {'per_source_bytes': 1024, 'total_bytes': 1024, 'requests': 20, 'seconds': 60},
                'cache_seconds': 60,
                'maximum_feedback_bytes': 262144,
            },
            'upload_store': {'origin': 'https://store.example'},
        }

        with (
            patch('application.open_provider', return_value=configured_provider()),
            patch('application.ExecutionSettings', return_value=reader_settings),
            patch('application.RunnerSession.from_config', return_value=runner),
            patch('application.https_settings'),
        ):
            async with open_application(deployment, clients=clients, interpreter_settings=interpreter_settings, load_reporting=ReportingSettings.load) as (_, new_session, _pre_start_delay):
                session = new_session()

                try:
                    with self.assertRaises(ValueError) as refused:
                        await session.prepare(self.acknowledged, self.instructions, report_condition=self.condition)

                    self.assertIs(refused.exception, original)
                finally:
                    await session.retire()

        self.assertEqual(runner.control.fileno(), -1)
        clients.new_api.assert_not_called()
        interpreter_settings.new_interpreter.assert_not_called()
