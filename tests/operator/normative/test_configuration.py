"""Parse the actual CPU deployment grants without contacting a Docker engine."""

import json
import os
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from make.deployment import compose_argv


class ConfigurationGrantTests(TestCase):
    """Check the real deployment graph through the installed offline parser."""

    def test_public_configuration_directory_is_the_read_only_refresh_boundary(self) -> None:
        """Atomic file replacement stays visible through the selected directory bind."""
        repository_root = Path(__file__).resolve().parents[3]

        with TemporaryDirectory() as private_configuration:
            client_root = Path(private_configuration)
            docker_command = shutil.which("docker")

            self.assertIsNotNone(docker_command, "The operator tests require the installed Docker Compose parser.")

            parser_environment = {
                environment_name: environment_value
                for (environment_name, environment_value) in os.environ.items()
                if not environment_name.startswith(('DOCKER_', 'COMPOSE_', 'BUILDX_', 'BUILDKIT_'))
            }

            for deployment_name in ('localhost', 'nmr-dapp32-com'):
                with self.subTest(deployment=deployment_name):
                    compose_process = subprocess.run(
                        [
                            docker_command,
                            '--config',
                            str(client_root),
                            '--host',
                            'unix://' + str(client_root / 'absent.sock'),
                            *compose_argv(repository_root, deployment_name, api=True),
                            'config',
                            '--format',
                            'json',
                        ],
                        cwd=repository_root,
                        env=parser_environment,
                        capture_output=True,
                        text=True,
                        check=True,
                        timeout=15,
                    )

                    rendered_configuration = json.loads(compose_process.stdout)
                    provider_service = rendered_configuration['services']['provider']
                    config_bindings = [mount for mount in provider_service['volumes'] if mount['target'] == '/config']

                    self.assertEqual(1, len(config_bindings))
                    configuration_binding = config_bindings[0]

                    self.assertEqual('bind', configuration_binding['type'])

                    self.assertEqual(
                        str(repository_root / 'deployments' / deployment_name / 'config'),
                        configuration_binding['source'],
                    )

                    self.assertTrue(configuration_binding['read_only'])
                    self.assertFalse(configuration_binding['bind']['create_host_path'])
                    self.assertEqual(['--config', '/config/provider.toml'], provider_service['command'])

                    self.assertFalse(
                        any(
                            (configuration_grant['target'] == '/config/provider.toml')
                            for configuration_grant in provider_service.get('configs', [])
                        )
                    )

                    credential_bindings = [
                        mount
                        for mount in provider_service['volumes']
                        if mount['target'].startswith('/run/credentials/')
                    ]

                    self.assertEqual(2, len(credential_bindings))
                    self.assertTrue(all(mount['read_only'] for mount in credential_bindings))
