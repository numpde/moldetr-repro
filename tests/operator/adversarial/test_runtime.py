"""Failed retirement blocks replacement; failed checks preserve their exit status."""

import json
import subprocess
from unittest.mock import patch

from operator_fixtures import RuntimeFixture
from make.runtime import Runtime


class RuntimeAdversarialTests(RuntimeFixture):
    def test_up_rejects_unconfirmed_provider_retirement(self):
        for state in ({'Running': True, 'ExitCode': 0}, {'Running': False, 'ExitCode': 137}):
            with self.subTest(state=state):
                runtime = Runtime('unix:///tmp/fake-docker.sock', 'localhost')

                def run(command, **kwargs):
                    self.assertNotIn('up', command, 'Unconfirmed retirement must block worker replacement')
                    stdout = ''
                    if 'ps' in command:
                        stdout = 'provider-id\n'
                    elif '--format' in command:
                        stdout = json.dumps(state)
                    elif 'container' in command:
                        stdout = json.dumps([self.container()])
                    return subprocess.CompletedProcess(command, 0, stdout=stdout)

                with (
                    patch.object(runtime, 'config', return_value=self.plan),
                    patch('make.capacity.check'),
                    patch.object(runtime, 'run', side_effect=run),
                ):
                    with self.assertRaises(RuntimeError):
                        runtime.up()

    def test_up_propagates_stop_and_inspection_failures(self):
        for operation in ('stop', 'inspect'):
            with self.subTest(operation=operation):
                runtime = Runtime('unix:///tmp/fake-docker.sock', 'localhost')
                failure = subprocess.CalledProcessError(7, [operation])

                def run(command, **kwargs):
                    self.assertNotIn('up', command, 'A failed retirement operation must block startup')
                    if operation in command:
                        raise failure
                    stdout = 'provider-id\n' if 'ps' in command else json.dumps([self.container()]) if 'container' in command else ''
                    return subprocess.CompletedProcess(command, 0, stdout=stdout)

                with (
                    patch.object(runtime, 'config', return_value=self.plan),
                    patch('make.capacity.check'),
                    patch.object(runtime, 'run', side_effect=run),
                ):
                    with self.assertRaises(subprocess.CalledProcessError) as caught:
                        runtime.up()

                self.assertIs(caught.exception, failure)

    def test_up_rejects_multiple_providers_before_stopping_services(self):
        runtime = Runtime('unix:///tmp/fake-docker.sock', 'localhost')

        with (
            patch.object(runtime, 'config', return_value=self.plan),
            patch('make.capacity.check'),
            patch.object(runtime, 'run', side_effect=[subprocess.CompletedProcess([], 0, stdout='first\nsecond\n'), subprocess.CompletedProcess([], 0, stdout=json.dumps([self.container('first'), self.container('second')]))]) as execute,
        ):
            with self.assertRaises(ValueError):
                runtime.up()

        commands = [call.args[0] for call in execute.call_args_list]
        self.assertEqual(len(commands), 2)
        self.assertIn('ps', commands[0])
        self.assertEqual(commands[1][-4:], ['container', 'inspect', 'first', 'second'])

    def test_model_failure_is_propagated_without_retry_or_checkpoint_removal(self):
        runtime = Runtime('unix:///tmp/fake-docker.sock', '')
        failure = subprocess.CalledProcessError(7, ['model'])
        with patch.object(runtime, 'run', side_effect=failure) as execute:
            with self.assertRaises(subprocess.CalledProcessError) as caught:
                runtime.test_model()
        self.assertIs(caught.exception, failure)
        execute.assert_called_once()

    def test_cleanup_failure_is_reported_without_replacing_a_test_failure(self):
        for fail_test in (False, True):
            with self.subTest(fail_test=fail_test):
                runtime = Runtime('unix:///tmp/fake-docker.sock', 'localhost')
                failure = subprocess.CalledProcessError(7, ['inference'])
                cleanup_failure = subprocess.CalledProcessError(9, ['cleanup'])

                def run(command, **kwargs):
                    if 'down' in command:
                        raise cleanup_failure
                    if fail_test:
                        raise failure
                    return subprocess.CompletedProcess(command, 0, stdout='{"replies": []}\n')

                with patch.object(runtime, 'run', side_effect=run):
                    with self.assertRaises(subprocess.CalledProcessError) as caught:
                        with runtime.isolated() as command:
                            runtime.run(command + ['run', '--rm', 'manual'])

                self.assertIs(caught.exception, failure if fail_test else cleanup_failure)
                if fail_test:
                    self.assertTrue(any('down' in note for note in failure.__notes__))
