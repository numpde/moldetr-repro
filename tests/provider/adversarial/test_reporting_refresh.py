"""New Sessions read current reporting settings; active Sessions keep their snapshot."""

from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import IsolatedAsyncioTestCase
from unittest.mock import Mock

from application import Session
from nmr_diagnostics import Sensitivity
from provider_core.diagnostic_reporting import ReportingSettings


class ReportingRefreshTests(IsolatedAsyncioTestCase):
    """Capture reporting exactly once for each real provider Session."""

    async def test_atomic_replacement_changes_only_the_next_session_snapshot(self) -> None:
        """Replace public settings without reconfiguring an active Session."""
        configuration_root = Path(self.enterContext(TemporaryDirectory()))
        configuration_path = configuration_root / "provider.toml"

        configuration_path.write_text('[logging]\n'
            'level="INFO"\n'
            '[diagnostics]\n'
            'job=["public"]\n')

        configuration_path.chmod(0o600)
        load_reporting = partial(ReportingSettings.load, configuration_path)
        interpreter_factory = Mock()

        first_session = Session(
            None,
            new_interpreter=interpreter_factory,
            new_input=None,
            maximum_feedback_bytes=65536,
            diagnostic_secrets=(),
            load_reporting=load_reporting,
        )

        self.addAsyncCleanup(first_session.retire)
        captured_settings = first_session.reporting
        replacement_path = configuration_root / "replacement.toml"

        replacement_path.write_text('[logging]\n'
            'level="ERROR"\n'
            '[diagnostics]\n'
            'job=["public","input"]\n')

        replacement_path.chmod(0o600)
        replacement_path.replace(configuration_path)

        second_session = Session(
            None,
            new_interpreter=interpreter_factory,
            new_input=None,
            maximum_feedback_bytes=65536,
            diagnostic_secrets=(),
            load_reporting=load_reporting,
        )

        self.addAsyncCleanup(second_session.retire)

        self.assertIs(captured_settings, first_session.reporting)
        self.assertEqual("INFO", captured_settings.logging_level_name)
        self.assertEqual(frozenset({Sensitivity.PUBLIC}), captured_settings.diagnostic_categories.job_categories)
        self.assertEqual("ERROR", second_session.reporting.logging_level_name)

        self.assertEqual(
            frozenset({Sensitivity.PUBLIC, Sensitivity.INPUT}),
            second_session.reporting.diagnostic_categories.job_categories,
        )

        self.assertIsNot(captured_settings, second_session.reporting)
        self.assertIs(interpreter_factory, first_session.new_interpreter)
        self.assertIs(interpreter_factory, second_session.new_interpreter)
        interpreter_factory.assert_not_called()
