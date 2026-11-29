"""Only a verified completed entry can become a public scientific failure."""

from unittest.mock import AsyncMock
from provider_core.analysis import AnalysisFailure, AnalysisOutcomeUnresolved
from provider_core.interpreter import InterpretationFailed
from nmr_diagnostics import DiagnosticError, snapshot
from application import FailureCode
from application_fixtures import ApplicationCase
from wire import ModelFailure


class ApplicationRefusalTests(ApplicationCase):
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

    async def test_interpreter_exhaustion_retires_sources_without_reserving_model_work(self):
        original = InterpretationFailed((), ())
        self.interpreter.run.side_effect = original
        outcome = await self.prepare_application()

        self.assertIsInstance(outcome, AnalysisFailure)
        self.assertIs(outcome.code, FailureCode.INTERPRETATION_FAILED)
        self.application.provider.batches.prepare.assert_not_awaited()
        self.assertFalse(self.directory.exists())

    async def test_retirement_failure_does_not_erase_input_owner_or_select_public_failure(self):
        self.interpreter.run.side_effect = InterpretationFailed((), ())
        original_retire = self.inputs.retire
        self.inputs.retire = AsyncMock(side_effect=OSError('Fixture reader retirement unconfirmed'))

        with self.assertRaises(BaseExceptionGroup):
            await self.prepare_application()

        self.assertIs(self.application.inputs, self.inputs)
        self.application.provider.batches.prepare.assert_not_awaited()
        self.inputs.retire = original_retire

        await self.application.retire()
        self.assertFalse(self.directory.exists())

    async def test_revoked_permission_after_reader_startup_prevents_upload_inspection(self):
        from contextlib import asynccontextmanager
        from types import SimpleNamespace

        admitted = True

        def require_execution():
            if not (admitted):
                raise RuntimeError(f'Fixture phase revoked during reader startup: {admitted=}')

        @asynccontextmanager
        async def started_reader(job_ref):
            nonlocal admitted
            admitted = False

            yield (self.inputs, self.inputs.workspace.expires_at - 5)

        self.application.new_input = started_reader

        self.inputs.open.reset_mock()

        with self.assertRaisesRegex(RuntimeError, 'revoked during reader startup'):
            await self.application.prepare(None, self.instructions, report_condition=SimpleNamespace(require_execution=require_execution))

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
                'directory': str(self.directory.parent),
                'limits': {'per_source_bytes': 1024, 'total_bytes': 1024, 'requests': 20, 'seconds': 60},
                'cache_seconds': 60,
                'file_retirement_seconds': 1,
                'filesystem_retirement_seconds': 1,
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
            async with open_application(deployment, clients=clients, interpreter_settings=interpreter_settings) as (_, new_session, _pre_start_delay):
                session = new_session()

                try:
                    with self.assertRaises(ValueError) as refused:
                        await session.prepare(None, self.instructions, report_condition=self.condition)

                    self.assertIs(refused.exception, original)
                finally:
                    await session.retire()

        self.assertEqual(runner.control.fileno(), -1)
        clients.new_api.assert_not_called()
        interpreter_settings.new_interpreter.assert_not_called()
