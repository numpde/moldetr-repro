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

                self.assertFalse((directory / 'native.skip').exists())

                application.write_text('null')
                deployment.main()

                self.assertTrue((directory / 'native.skip').is_file())

    def test_native_plan_binds_the_selected_image_request_and_installed_reader(self):
        with TemporaryDirectory() as temporary:
            directory = Path(temporary)
            rendered = directory / 'rendered.json'
            projection = directory / 'projection.json'
            output = directory / 'native'

            service = {
                'image': 'selected-native-image',
                'command': ['--source-cache', '--scratch', '/native-scratch', '--', 'reader'],
                'tmpfs': ['/native-scratch:size=16m'],
                'mem_limit': 16777216,
            }

            rendered.write_text(json.dumps({'services': {'input-worker': service}}))

            projection.write_text(
                json.dumps(
                    {
                        'service': 'input-worker',
                        'retained_bytes': 4096,
                        'working_bytes': 1024,
                    }
                )
            )

            with patch('sys.argv', ['deployment', 'native', str(rendered), str(output), str(projection)]):
                deployment.main()

            self.assertFalse(output.with_suffix('.skip').exists())
            self.assertEqual(b'selected-native-image\0', output.with_suffix('.image').read_bytes())

            # The host supplies the request path after the installed reader.
            probe_arguments = output.with_suffix('.application').read_text().removesuffix('\0').split('\0')

            self.assertEqual(['-B', '-m', 'provider_core.deployment_capacity', 'binding'], probe_arguments[:-1])

            self.assertEqual(
                {
                    'service': service,
                    'scratch_path': '/native-scratch',
                    'retained_bytes': 4096,
                    'working_bytes': 1024,
                },
                json.loads(output.with_suffix('.json').read_bytes()),
            )
