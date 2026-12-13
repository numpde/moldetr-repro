"""The actual Mol application and native reader own source-capacity facts."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from make import deployment


class CapacityBindingTests(TestCase):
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
