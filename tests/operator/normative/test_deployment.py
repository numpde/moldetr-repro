"""Prove the product config check binds its real command and read-only files."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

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
            references_path = directory / 'references.argv'

            references_path.write_bytes(b'provider:local\0')
            image_facts_path = directory / 'images.jsonl'
            image = {'id': 'sha256:' + 'a' * 64, 'user': '65532:65532'}

            image_facts_path.write_text(json.dumps(image) + '\n')

            with patch.object(deployment, 'service_probe') as shared_projection:
                product_probe = getattr(deployment, 'provider_probe', None) or deployment.provider_config_probe

                product_probe(rendered_path, references_path, image_facts_path, directory / 'config')

            arguments = shared_projection.call_args.args

            self.assertEqual('provider', arguments[1])
            self.assertEqual(image, arguments[2])
            self.assertEqual(['--config', '/config/provider.toml', '--check-config'], arguments[4])
            self.assertEqual([rendered['services']['provider']['volumes'][0]], arguments[5])
