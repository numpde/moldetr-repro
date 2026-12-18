"""Prove the product config check binds its real command and read-only files."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from make import deployment


class ConfigurationAdmissionTests(TestCase):
    def test_product_check_uses_current_image_and_sdk_grant_projection(self):
        with TemporaryDirectory() as temporary:
            directory = Path(temporary)

            rendered = {
                'services': {
                    'provider': {
                        'image': 'provider:local',
                        'command': ['--config', '/config/provider.toml'],
                        'volumes': [
                            {'type': 'bind', 'source': '/configuration', 'target': '/config', 'read_only': True},
                            {'type': 'volume', 'source': 'lifetime', 'target': '/run/provider-lifetime'},
                        ],
                    }
                }
            }

            rendered_path = directory / 'rendered.json'

            rendered_path.write_text(json.dumps(rendered))
            image_facts_path = directory / 'image-facts.json'
            image = {'id': 'sha256:' + 'a' * 64, 'user': '65532:65532'}

            image_facts_path.write_text(json.dumps({'provider:local': image}))

            deployment.provider_config_probe(rendered_path, image_facts_path, directory / 'config')

            self.assertEqual([image['id'], ''], (directory / 'config.image').read_text().split('\0'))
            self.assertEqual(b'--config\0/config/provider.toml\0--check-config\0', (directory / 'config.application').read_bytes())
            self.assertIn(b'type=bind,src=/configuration,dst=/config,readonly\0', (directory / 'config.grants').read_bytes())
            self.assertEqual(b'', (directory / 'config.volumes').read_bytes())
