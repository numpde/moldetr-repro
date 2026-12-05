"""The actual Mol application and native reader own source-capacity facts."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from make import deployment


class CapacityBindingTests(TestCase):
    def test_application_probe_uses_the_actual_source_capacity_hook(self):
        self.assertIn('import application', deployment.APPLICATION_PROJECTION)
        self.assertIn("request['configuration']", deployment.APPLICATION_PROJECTION)
        self.assertIn('application.source_capacity(deployment)', deployment.APPLICATION_PROJECTION)

    def test_native_probe_uses_the_actual_input_reader_and_sdk_arithmetic(self):
        self.assertIn('from binding import source_staging_bytes', deployment.NATIVE_CAPACITY_CHECK)

        self.assertIn(
            'from provider_core.deployment_capacity import require_source_capacity',
            deployment.NATIVE_CAPACITY_CHECK
        )

        self.assertIn('staging_bytes=source_staging_bytes()', deployment.NATIVE_CAPACITY_CHECK)

    def test_only_explicit_application_null_skips_native_admission(self):
        with TemporaryDirectory() as temporary:
            directory = Path(temporary)
            rendered = directory / 'rendered.json'
            application = directory / 'application.json'

            rendered.write_text(json.dumps({'services': {}}))
            application.write_text('false')

            with patch(
                'sys.argv',
                ['deployment', 'native', str(rendered), str(directory / 'native'), str(application)]
            ):
                with self.assertRaises(ValueError):
                    deployment.main()
