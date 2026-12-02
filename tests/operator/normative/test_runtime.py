"""Runtime startup and model tests preserve the SDK's process lifecycle."""

import json
import subprocess
from unittest.mock import patch

from operator_fixtures import RuntimeFixture
from make.runtime import Runtime


class RuntimeNormativeTests(RuntimeFixture):
    def test_up_starts_the_compose_graph_without_an_existing_provider(self):
        runtime = Runtime('unix:///tmp/fake-docker.sock', 'localhost')

        with (
            patch.object(runtime, 'config', return_value=self.plan),
            patch('make.capacity.check'),
            patch.object(runtime, 'run', return_value=subprocess.CompletedProcess([], 0, stdout='')) as execute,
        ):
            runtime.up()

        commands = [call.args[0] for call in execute.call_args_list]
        self.assertFalse(any('stop' in command or 'container' in command for command in commands))
        startup = commands[-1]
        self.assertIn('up', startup)
        self.assertIn('--no-build', startup)
        self.assertEqual(startup[startup.index('--pull') + 1], 'never')
        self.assertIn('--wait', startup)
        self.assertEqual(startup[startup.index('up') + 1:], ['-d', '--no-build', '--pull', 'never', '--wait', '--wait-timeout', '150'])

    def test_up_confirms_provider_retirement_before_replacing_worker(self):
        for initially_running in (False, True):
            with self.subTest(initially_running=initially_running):
                runtime = Runtime('unix:///tmp/fake-docker.sock', 'localhost')
                running = initially_running
                events = []

                def run(command, **kwargs):
                    nonlocal running
                    stdout = ''

                    if 'ps' in command:
                        stdout = 'provider-id\n'
                    elif 'stop' in command:
                        self.assertEqual(command[command.index('stop') + 1:], ['--signal', 'SIGTERM', '--timeout', '-1', 'provider-id'])
                        running = False
                        events.append('stopped')
                    elif 'container' in command and '--format' not in command:
                        stdout = json.dumps([self.container()])
                        events.append('owned')
                    elif '--check-config' in command:
                        events.append('admitted')
                    elif '--format' in command:
                        self.assertEqual(command[-1], 'provider-id')
                        stdout = json.dumps({'Running': running, 'ExitCode': 0})
                        events.append('inspected')
                    elif 'up' in command:
                        self.assertFalse(running)
                        events.append('started')
                    return subprocess.CompletedProcess(command, 0, stdout=stdout)

                with (
                    patch.object(runtime, 'config', return_value=self.plan),
                    patch('make.capacity.check'),
                    patch.object(runtime, 'run', side_effect=run),
                ):
                    runtime.up()

                self.assertEqual(events, ['owned', 'admitted', 'stopped', 'inspected', 'started'])

    def test_model_uses_the_isolated_cpu_suite_without_a_deployment(self):
        runtime = Runtime('unix:///tmp/fake-docker.sock', '')
        with patch.object(runtime, 'run') as execute:
            runtime.test_model()

        execute.assert_called_once_with([
            'docker', '--host', 'unix:///tmp/fake-docker.sock', 'compose',
            '--project-directory', str(self.root), '--env-file', '/dev/null',
            '-f', str(self.root / 'compose/test-model.yaml'),
            'run', '--rm', '--no-deps', '--pull', 'never', '--interactive=false', '-T', 'model',
        ])
