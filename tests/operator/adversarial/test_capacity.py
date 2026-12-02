"""Deployment preflight must finish before an existing provider can be stopped."""

import json
import subprocess
from unittest.mock import patch

from make.capacity import MAXIMUM_CONFIGURATION_BYTES
from operator_fixtures import RuntimeFixture
from make.runtime import Runtime


class CapacityPreflightTests(RuntimeFixture):
    def setUp(self):
        super().setUp()
        self.configuration = self.root / 'selected-provider.toml'
        self.configuration.write_text('# This exact configuration goes only to the API image.\n')
        self.rendered = {
            'services': {
                'provider': {
                    'image': 'selected-provider:local',
                    'command': ['--config', '/configuration/chosen.toml'],
                    'configs': [{'source': 'chosen', 'target': '/configuration/chosen.toml'}],
                },
                'input-worker': {
                    'image': 'selected-reader:local',
                    'entrypoint': ['python', '-m', 'provider_core.runner', '--source-cache'],
                    'command': ['--scratch', '/private/source-scratch', '--', 'worker', '--scratch', '/unrelated-child-option'],
                    'tmpfs': ['/private/source-scratch:size=512m'],
                    'mem_limit': '2147483648',
                },
            },
            'configs': {'chosen': {'file': str(self.configuration)}},
        }
        self.projection = {'service': 'input-worker', 'retained_bytes': 1048576, 'working_bytes': 2097152}
        self.events = []
        self.probes = []
        self.api_failure = None
        self.native_failure = None

    def run_command(self, command, **kwargs):
        if 'config' in command:
            self.events.append('config')
            return subprocess.CompletedProcess(command, 0, stdout=json.dumps(self.rendered))

        if '--check-config' in command:
            self.events.append('admitted')
            return subprocess.CompletedProcess(command, 0, stdout='')

        if 'image' in command and 'inspect' in command:
            self.events.append('images')
            return subprocess.CompletedProcess(command, 0, stdout='')

        if 'run' in command:
            image = command[command.index('--entrypoint') + 2]
            self.events.append(image)
            self.probes.append((command, kwargs))

            if image == 'selected-provider:local':
                if self.api_failure is not None:
                    raise self.api_failure

                return subprocess.CompletedProcess(command, 0, stdout=json.dumps(self.projection))

            self.assertEqual(image, 'selected-reader:local')

            if self.native_failure is not None:
                raise self.native_failure

            return subprocess.CompletedProcess(command, 0, stdout='true')

        self.assertNotIn('stop', command, 'The fixture has no existing provider')
        self.events.append('ps' if 'ps' in command else 'up')

        return subprocess.CompletedProcess(command, 0, stdout='')

    def deploy(self):
        runtime = Runtime('unix:///tmp/fake-docker.sock', 'localhost')

        with patch.object(runtime, 'run', side_effect=self.run_command):
            runtime.up()

    def test_explicit_no_source_declaration_never_probes_the_native_image(self):
        self.projection = None
        del self.rendered['services']['input-worker']
        self.deploy()

        self.assertEqual(self.events, ['config', 'selected-provider:local', 'ps', 'images', 'admitted', 'up'])
        self.assertEqual(len(self.probes), 1)
        command, keywords = self.probes[0]

        self.assertEqual(keywords['input'], self.configuration.read_text())
        self.assertIn('application.source_capacity', command[-1])
        self.assertNotIn('source_staging_bytes', command[-1])
        self.assertNotIn('--mount', command)
        self.assertIn('-i', command)

    def test_source_guard_uses_actual_images_scratch_and_projection_before_up(self):
        self.deploy()

        self.assertEqual(self.events, ['config', 'selected-provider:local', 'selected-reader:local', 'ps', 'images', 'admitted', 'up'])
        command, keywords = self.probes[1]
        request = json.loads(keywords['input'])

        self.assertEqual(request['scratch_path'], '/private/source-scratch')
        self.assertEqual(request['service'], self.rendered['services']['input-worker'])
        self.assertEqual(request['retained_bytes'], self.projection['retained_bytes'])
        self.assertEqual(request['working_bytes'], self.projection['working_bytes'])
        self.assertNotIn('configuration', request)
        self.assertIn('source_staging_bytes()', command[-1])
        self.assertIn('require_source_capacity(', command[-1])
        self.assertEqual(command[command.index('--network') + 1], 'none')
        self.assertNotIn('--mount', command)
        self.assertIn('-i', command)

    def test_failed_native_capacity_guard_prevents_ps_stop_and_up(self):
        failure = subprocess.CalledProcessError(1, ['native-capacity-guard'])
        self.native_failure = failure

        with self.assertRaises(subprocess.CalledProcessError) as held:
            self.deploy()

        self.assertIs(held.exception, failure)
        self.assertEqual(self.events, ['config', 'selected-provider:local', 'selected-reader:local'])

    def test_missing_application_hook_is_not_treated_as_no_source(self):
        failure = subprocess.CalledProcessError(1, ['missing-application-hook'])
        self.api_failure = failure

        with self.assertRaises(subprocess.CalledProcessError) as held:
            self.deploy()

        self.assertIs(held.exception, failure)
        self.assertEqual(self.events, ['config', 'selected-provider:local'])

    def test_malformed_projection_cannot_skip_the_guard(self):
        self.projection = {}

        with self.assertRaisesRegex(ValueError, 'Application source capacity declaration'):
            self.deploy()

        self.assertEqual(self.events, ['config', 'selected-provider:local'])

    def test_oversized_config_is_refused_before_any_image_or_service_operation(self):
        self.configuration.write_bytes(b'x' * (MAXIMUM_CONFIGURATION_BYTES + 1))

        with self.assertRaisesRegex(ValueError, 'preflight transport limit'):
            self.deploy()

        self.assertEqual(self.events, ['config'])

    def test_duplicate_scratch_option_is_refused_before_native_probe(self):
        self.rendered['services']['input-worker']['command'] = ['--scratch', '/first', '--scratch', '/second', '--', 'worker']

        with self.assertRaisesRegex(ValueError, 'Cannot resolve preflight argument.*--scratch'):
            self.deploy()

        self.assertEqual(self.events, ['config', 'selected-provider:local'])

    def test_missing_runner_child_boundary_cannot_admit_a_child_scratch_option(self):
        self.rendered['services']['input-worker']['command'] = ['worker', '--scratch', '/child-path']

        with self.assertRaisesRegex(ValueError, 'runner/child -- separator'):
            self.deploy()

        self.assertEqual(self.events, ['config', 'selected-provider:local'])

    def test_source_flag_in_child_arguments_does_not_enable_runner_custody(self):
        self.rendered['services']['input-worker']['entrypoint'] = ['python', '-m', 'provider_core.runner']
        self.rendered['services']['input-worker']['command'].append('--source-cache')

        with self.assertRaisesRegex(ValueError, '--source-cache on the selected runner'):
            self.deploy()

        self.assertEqual(self.events, ['config', 'selected-provider:local'])

    def test_entrypoint_child_separator_precedes_command_flags(self):
        self.rendered['services']['input-worker']['entrypoint'] = ['python', '-m', 'provider_core.runner', '--']
        self.rendered['services']['input-worker']['command'].insert(0, '--source-cache')

        with self.assertRaisesRegex(ValueError, '--source-cache on the selected runner'):
            self.deploy()

        self.assertEqual(self.events, ['config', 'selected-provider:local'])

    def test_unmatched_config_binding_fails_before_any_probe_or_service_change(self):
        self.rendered['services']['provider']['command'] = ['--config', '/not-the-mounted-config.toml']

        with self.assertRaisesRegex(ValueError, 'one rendered provider configuration binding'):
            self.deploy()

        self.assertEqual(self.events, ['config'])
