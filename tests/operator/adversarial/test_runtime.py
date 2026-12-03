"""Failed retirement blocks replacement; failed checks preserve their exit status."""

import subprocess
from unittest.mock import patch

from operator_fixtures import RuntimeFixture
from make.runtime import Runtime


class RuntimeAdversarialTests(RuntimeFixture):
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
                    self.assertTrue(any(('down' in note) for note in failure.__notes__))
