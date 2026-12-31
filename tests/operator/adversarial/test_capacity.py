"""The actual Mol application and native reader own source-capacity facts."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from make import deployment


class CapacityBindingTests(TestCase):
    """Plan the mandatory reader from a captured provider reply."""

    def setUp(self) -> None:
        """Use the native planning arguments from make/deploy.sh."""
        probe_directory = Path(self.enterContext(TemporaryDirectory()))
        self.rendered_path = probe_directory / 'rendered.json'
        self.projection_path = probe_directory / 'projection.stdout'
        self.native_prefix = probe_directory / 'native'

        native_argv = ['deployment', 'native', str(self.rendered_path), str(self.native_prefix), str(self.projection_path)]

        self.enterContext(patch('sys.argv', native_argv))

        self.input_worker = {
            'image': 'selected-native-image',
            'command': ['--source-cache', '--scratch', '/native-scratch', '--', 'reader'],
            'tmpfs': ['/native-scratch:size=16m'],
            'mem_limit': 16777216,
        }

        other_reader = self.input_worker | {'image': 'other-image'}
        reader_services = {'input-worker': self.input_worker, 'other-reader': other_reader}

        self.rendered_path.write_text(json.dumps({'services': reader_services}))

    def test_reader_requires_its_own_capacity_projection(self) -> None:
        """A different source reader cannot stand in for the required input worker."""

        for capacity_reply in (None, False, {'service': 'other-reader', 'retained_bytes': 4096, 'working_bytes': 1024}):
            with self.subTest(capacity_reply=capacity_reply):
                self.projection_path.write_text(json.dumps(capacity_reply))

                with self.assertRaises(ValueError) as capacity_error:
                    deployment.main()

                self.assertIn('input-worker', str(capacity_error.exception))
                self.assertNotIn('other-reader', str(capacity_error.exception))
                self.assertFalse(self.native_prefix.with_suffix('.image').exists())

    def test_native_plan_binds_the_selected_image_request_and_installed_reader(self) -> None:
        """The selected reader must check its own scratch and memory limits."""
        self.projection_path.write_text(json.dumps({'service': 'input-worker', 'retained_bytes': 4096, 'working_bytes': 1024}))

        deployment.main()

        self.assertEqual(b'selected-native-image\0', self.native_prefix.with_suffix('.image').read_bytes())

        # The host supplies the request path after the installed reader.
        probe_arguments = self.native_prefix.with_suffix('.application').read_text().removesuffix('\0').split('\0')

        self.assertEqual(['-B', '-m', 'provider_core.deployment_capacity', 'binding'], probe_arguments[:-1])

        self.assertEqual(
            {
                'service': self.input_worker,
                'scratch_path': '/native-scratch',
                'retained_bytes': 4096,
                'working_bytes': 1024,
            },
            json.loads(self.native_prefix.with_suffix('.json').read_bytes()),
        )
