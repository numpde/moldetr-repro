"""Common fixtures for the host operator contract tests."""

import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[2]


class OperatorFixture(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix='provider-make-')

        self.addCleanup(self.temporary.cleanup)
        self.directory = Path(self.temporary.name)
        self.bin = self.directory / 'bin'

        self.bin.mkdir()
        self.docker_log = self.directory / 'docker.log'
        self.docker_environment_log = self.directory / 'docker-environment.log'
        self.python_log = self.directory / 'python.log'
        self.proxy_log = self.directory / 'proxy.log'

        self.write_executable(
            'docker',
            '''#!/bin/bash
printf '%s\\0' "$@" >> "$TEST_DOCKER_LOG"
printf '\\n' >> "$TEST_DOCKER_LOG"
printf '%s|%s|%s|%s|%s\\n' "${DOCKER_HOST-unset}" "${DOCKER_CONFIG-unset}" "${COMPOSE_FILE-unset}" "${BUILDX_METADATA_PROVENANCE-unset}" "${IMAGE_NAMESPACE-unset}" >> "$TEST_DOCKER_ENV_LOG"
printf '%s\\n' "${PROXY_URL-unset}" >> "$PROXY_LOG"
if [[ $1 == context && $2 == inspect ]]; then
  printf '%s\\n' "${FAKE_DOCKER_ENDPOINT:-unix:///tmp/fake-docker.sock}"
elif [[ $1 == context && $2 == ls ]]; then
  printf '%s\\n' default science
fi
'''
        )

        self.write_executable(
            'python3',
            '''#!/bin/bash
printf '%s\\0' "$@" > "$PYTHON_LOG"
'''
        )

    def write_executable(self, name, contents):
        path = self.bin / name

        path.write_text(contents)
        path.chmod(0o755)

    def environment(self, **values):
        # Nested Make invocations must not inherit the outer test runner's options.
        ambient = os.environ.copy()

        for name in ('MAKEFLAGS', 'MFLAGS', 'GNUMAKEFLAGS', 'MAKEOVERRIDES', 'MAKEFILES', 'MAKELEVEL', 'BASH_ENV', 'ENV'):
            ambient.pop(name, None)

        return {
            **ambient,
            'SHELL': '/bin/bash',
            'PATH': str(self.bin) + os.pathsep + os.environ['PATH'],
            'TEST_DOCKER_LOG': str(self.docker_log),
            'TEST_DOCKER_ENV_LOG': str(self.docker_environment_log),
            'PYTHON_LOG': str(self.python_log),
            'PROXY_LOG': str(self.proxy_log),
            'DOCKER_HOST': 'tcp://ambient.example:2376',
            'DOCKER_CONFIG': '/ambient/docker-config',
            'COMPOSE_FILE': '/ambient/compose.yaml',
            'BUILDX_METADATA_PROVENANCE': 'ambient',
            'PROXY_URL': 'ambient',
            'FAKE_DOCKER_ENDPOINT': 'unix:///tmp/fake-docker.sock',
            **values,
        }

    def run_make(self, *arguments, cwd=None, **environment):
        return subprocess.run(
            ['make', '-f', str(ROOT / 'Makefile'), *arguments],
            cwd=cwd or self.directory,
            env=self.environment(**environment),
            # Output capture does not detach the controlling terminal (/dev/tty).
            start_new_session=True,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=30,
        )

    def calls(self):
        if not self.docker_log.exists():
            return []

        return [line.rstrip('\n').split('\0')[:-1] for line in self.docker_log.read_text().splitlines()]

    def run_choose(self, name, reply):
        # A disposable checkout keeps prompt history out of the real checkout.
        helper = self.directory / 'repo/make/bootstrap/acquisition/tools/operator.sh'

        helper.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / 'make/bootstrap/acquisition/tools/operator.sh', helper)
        shutil.copyfile(ROOT / 'make/bootstrap/acquisition/tools/work.py', helper.with_name('work.py'))

        command = shlex.join(
            [
                'bash',
                '-eu',
                '-o',
                'pipefail',
                '-c',
                'source "$1" "$4"; choose "$2" > "$3"',
                'bash',
                str(helper),
                name,
                str(self.directory / 'selected'),
                str(self.directory / 'repo'),
            ]
        )

        return subprocess.run(
            ['script', '--quiet', '--return', '--command', command, '/dev/null'],
            input=reply + '\n',
            cwd=self.directory,
            env=self.environment(REPRO_EXPLICIT_INPUTS='', PATH=str(Path(sys.executable).parent) + os.pathsep + self.environment()['PATH']),
            capture_output=True,
            text=True,
            timeout=10,
        )

    def python_arguments(self):
        return self.python_log.read_bytes().decode().rstrip('\0').split('\0')


class RuntimeFixture(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix='provider-runtime-')

        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)

        (self.root / 'deployments/localhost').mkdir(parents=True)

        self.plan = {'name': 'runtime-fixture', 'services': {'provider': {'image': 'provider:local', 'command': ['--config', '/config/provider.toml']}}}

        self.enterContext(patch('make.runtime.ROOT', self.root))
        self.enterContext(patch.dict(os.environ, IMAGE_NAMESPACE='runtime-fixture'))

    def container(self, identifier='provider-id'):
        return {'Id': identifier, 'Config': {'Labels': {
            'com.docker.compose.project.working_dir': str(self.root),
            'com.docker.compose.project': self.plan['name'],
            'com.docker.compose.service': 'provider',
        }}}
