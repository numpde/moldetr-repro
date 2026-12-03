"""Runtime startup and model tests preserve the SDK's process lifecycle."""

from unittest.mock import patch

from operator_fixtures import RuntimeFixture
from make.runtime import Runtime


class RuntimeNormativeTests(RuntimeFixture):
    def test_model_uses_the_isolated_cpu_suite_without_a_deployment(self):
        runtime = Runtime('unix:///tmp/fake-docker.sock', '')

        with patch.object(runtime, 'run') as execute:
            runtime.test_model()

        execute.assert_called_once_with(
            [
                'docker',
                '--host',
                'unix:///tmp/fake-docker.sock',
                'compose',
                '--project-directory',
                str(self.root),
                '--env-file',
                '/dev/null',
                '-f',
                str(self.root / 'compose/test-model.yaml'),
                'run',
                '--rm',
                '--no-deps',
                '--pull',
                'never',
                '--interactive=false',
                '-T',
                'model',
            ]
        )
