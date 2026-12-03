"""Shared native execution and individual Session outputs keep separate policies."""

import asyncio
import json
import logging
import unittest
from types import SimpleNamespace
from unittest.mock import Mock

from nmr_diagnostics import Sensitivity, render
from provider_core.analysis import AnalysisFailure, PreparedAnalysis
from provider_core.attempt_record import ProtectedEvidence
from provider_core.diagnostic_reporting import ReportingSettings

from application import Session
from reporting_batch_fixtures import start_reporting_batch
from wire import PredictionRequest


class SessionReportingTests(unittest.IsolatedAsyncioTestCase):
    async def test_one_native_batch_keeps_participant_output_policies_independent(self):
        restricted = ReportingSettings.from_config(
            {
                'logging': {'level': 'INFO'},
                'diagnostics': {'operator': ['public'], 'job': ['public'], 'model': ['public']},
            }
        )

        permissive = ReportingSettings.from_config(
            {
                'logging': {'level': 'DEBUG'},
                'diagnostics': {'operator': ['public', 'external'], 'job': ['public'], 'model': ['public']},
            }
        )

        execution = ReportingSettings.from_config(
            {
                'logging': {'level': 'ERROR'},
                'diagnostics': {'operator': ['public', 'external'], 'job': ['public'], 'model': ['public']},
            }
        )

        loader = Mock(return_value=restricted)
        (witness, call, batches) = await start_reporting_batch(self, loader)

        loader.reset_mock()
        original_loader = call.host.load_reporting
        sessions = []
        prepared = []

        async with batches:
            for (index, policy) in enumerate((restricted, permissive)):
                session = Session(
                    SimpleNamespace(batches=batches),
                    new_interpreter=None,
                    new_input=None,
                    diagnostic_secrets=(),
                    maximum_feedback_bytes=65536,
                    load_reporting=lambda policy=policy: policy,
                )

                self.addAsyncCleanup(session.retire)
                session.participation = await batches.prepare(PredictionRequest([1.0], noise_seed=index))
                session.prepared = PreparedAnalysis(ProtectedEvidence('fixture.prepared.v1', b'prepared'))

                prepared.append(session.prepared)
                sessions.append(session)

            loader.return_value = execution

            outcomes = await asyncio.gather(
                *(
                    session.execute(ready, report_condition=SimpleNamespace(require_execution=lambda: None))
                    for (session, ready) in zip(sessions, prepared, strict=True)
                )
            )

        loader.assert_called_once_with()
        self.assertIs(original_loader, call.host.load_reporting)
        self.assertIs(restricted, sessions[0].reporting)
        self.assertIs(permissive, sessions[1].reporting)
        observations = [json.loads(line) for line in witness.read_text().splitlines()]

        self.assertEqual([{'order': [0, 1], 'logging_level': logging.ERROR}], observations)
        self.assertTrue(all(isinstance(outcome, AnalysisFailure) for outcome in outcomes))
        self.assertEqual(outcomes[0].error.occurrence, outcomes[1].error.occurrence)

        for (outcome, session) in zip(outcomes, sessions, strict=True):
            self.assertIs(session.reporting, outcome.reporting)

            for categories in (
                session.reporting.diagnostic_categories.job_categories,
                session.reporting.diagnostic_categories.model_categories,
            ):
                self.assertNotIn('BATCH-NATIVE-EXTERNAL-CANARY', render(outcome.error, allowed=categories))

        allowed = frozenset({Sensitivity.PUBLIC, Sensitivity.EXTERNAL})

        self.assertNotIn('BATCH-NATIVE-EXTERNAL-CANARY', render(outcomes[0].error, allowed=allowed))
        self.assertIn('BATCH-NATIVE-EXTERNAL-CANARY', render(outcomes[1].error, allowed=allowed))
