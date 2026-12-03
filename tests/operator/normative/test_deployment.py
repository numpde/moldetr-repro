"""Exercise the real deployment caller against explicit external command outcomes.

The fake preflight implements only the public child status/retirement contract.
SDK worker removal is qualified separately with the real acquisition owner.
"""

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[3]


class DeploymentTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix='mol-deployment-')

        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)

        for relative in (
            'Makefile',
            'project.mk',
            'make/model.mk',
            'make/deploy.sh',
            'make/deployment.py',
            'make/capacity.py',
            'make/bootstrap/acquisition/tools/deployment.sh',
            'make/bootstrap/acquisition/tools/deployment.py',
            'make/bootstrap/acquisition/tools/work.py',
            'make/bootstrap/acquisition/tools/inference_native.sh',
            'make/bootstrap/acquisition/tools/docker_client.sh',
            'make/bootstrap/acquisition/tools/operator.sh',
        ):
            destination = self.root / relative

            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / relative, destination)

        verifier = self.root / 'make/bootstrap/acquisition/acquisition_tool/source_update.py'

        verifier.parent.mkdir()
        verifier.write_text('')
        (self.root / 'deployments/local').mkdir(parents=True)
        configuration = self.root / 'provider.toml'

        configuration.write_text('[provider]\n')

        rendered = {
            'name': 'fixture',
            'configs': {'provider': {'file': str(configuration)}},
            'services': {
                'provider': {
                    'image': 'provider:fixture',
                    'network_mode': 'none',
                    'command': ['--config', '/config.toml'],
                    'configs': [{'source': 'provider', 'target': '/config.toml'}],
                    'read_only': True,
                },
                'input-worker': {
                    'image': 'worker:fixture',
                    'command': ['--source-cache', '--scratch', '/scratch', '--', 'worker'],
                },
            },
        }

        (self.root / 'rendered.json').write_text(json.dumps(rendered))
        (self.root / 'bin').mkdir()

        self.executable('git',
            '#!/bin/sh\n'
            'printf "%040d\\n" 0\n')

        self.executable(
            'docker',
            f'#!{sys.executable}\n'
            + r'''
import json, os, pathlib, sys
root = pathlib.Path(os.environ['TEST_ROOT'])
args = sys.argv[1:]
if args[:2] == ['context', 'inspect']:
    print('unix:///fixture.sock')
    sys.exit(0)
with (root / 'commands.jsonl').open('a') as stream:
    stream.write(json.dumps(args) + '\n')
while args and args[0] in ('--config', '--host'):
    args = args[2:]
failure = os.environ.get('TEST_FAILURE')
if args[0] == 'compose':
    if 'config' in args:
        print((root / 'rendered.json').read_text())
    elif 'ps' in args:
        print(os.environ.get('TEST_CONTAINERS', ''), end='')
    elif 'up' in args or 'down' in args:
        if failure == 'compose': sys.exit(7)
elif args[:2] == ['image', 'inspect']:
    for ref in args[4:]:
        print(json.dumps({'id': 'sha256:' + 'a' * 64, 'user': '65532:65532', 'labels': None, 'os': 'linux', 'architecture': 'amd64'}))
elif args[0] == 'stop':
    if failure == 'stop': sys.exit(7)
elif args[:2] == ['container', 'inspect']:
    if failure == 'inspect': sys.exit(7)
    if '.State.' in args[3]:
        if failure == 'state-inspect': sys.exit(7)
        print(json.dumps(json.loads(os.environ.get('TEST_STATE', '{"Running":false,"ExitCode":0}'))))
    else:
        for identifier in args[4:]:
            print(json.dumps({'id': identifier, 'working_dir': str(root),
                              'project': os.environ.get('TEST_PROJECT', 'fixture'),
                              'service': 'worker' if identifier == 'worker' else 'provider'}))
''',
        )

        (self.root / 'make/bootstrap/acquisition/tools/deployment_probe.sh').write_text(r'''set -euo pipefail
name=${3##*/}
printf '%s\n' "$name" >> "$TEST_ROOT/probes"
printf 'retired\n' > "$4"
if [[ ${TEST_FAILURE-} == "$name" ]]; then exit 23; fi
if [[ ${TEST_FAILURE-} == null && $name == projection ]]; then printf 'null\n'; exit 0; fi
case $name in
projection) printf '%s\n' '{"service":"input-worker","retained_bytes":64,"working_bytes":64}' ;;
native) printf 'true\n' ;;
esac
''')

        self.environment = dict(
            os.environ,
            TEST_ROOT=str(self.root),
            PATH=str(self.root / 'bin') + os.pathsep + os.environ['PATH']
        )

        self.command = ['bash', str(self.root / 'make/deploy.sh'), 'up', 'unix:///fixture.sock', 'local']

    def executable(self, name, contents):
        destination = self.root / 'bin' / name

        destination.write_text(contents)
        destination.chmod(0o755)

    def execute(self, **changes):
        return subprocess.run(
            self.command,
            cwd=self.root,
            env=self.environment | changes,
            capture_output=True,
            text=True,
            timeout=20
        )

    def commands(self):
        return [json.loads(line) for line in (self.root / 'commands.jsonl').read_text().splitlines()]

    def run_directory(self):
        return next(path for path in (self.root / 'tmp').iterdir() if path.is_dir())

    def test_make_front_door_selects_the_same_deployment_caller(self):
        self.command = [
            'make',
            '--no-print-directory',
            '-f',
            str(self.root / 'Makefile'),
            'up',
            'DEPLOYMENT=local',
            'DOCKER_CONTEXT=fixture',
        ]

        for name in ('MAKEFLAGS', 'MFLAGS', 'GNUMAKEFLAGS', 'MAKEOVERRIDES', 'MAKEFILES', 'MAKELEVEL'):
            self.environment.pop(name, None)

        result = self.execute()

        self.assertEqual(0, result.returncode, result.stderr)
        request = json.loads((self.run_directory() / 'inputs/request.json').read_text())

        self.assertEqual('local/up', request['profile'])
        self.assertEqual('unix:///fixture.sock', request['engine'])

        inputs = self.run_directory() / 'inputs'
        grants = (inputs / 'config.grants').read_bytes().split(b'\0')[:-1]
        configuration = str(self.root / 'provider.toml')

        self.assertIn(f'type=bind,src={configuration},dst=/config.toml,readonly'.encode(), grants)
        self.assertEqual(b'', (inputs / 'config.volumes').read_bytes())

        self.assertEqual(
            [b'--config', b'/config.toml', b'--check-config'],
            (inputs / 'config.application').read_bytes().split(b'\0')[:-1],
        )

    def test_failed_capacity_or_config_never_reaches_inventory_or_mutation(self):
        for failure in ('projection', 'native', 'config'):
            with self.subTest(failure=failure):
                (self.root / 'commands.jsonl').unlink(missing_ok=True)
                result = self.execute(TEST_FAILURE=failure)

                self.assertEqual(23, result.returncode, result.stderr)
                self.assertFalse(any((word in command) for command in self.commands() for word in ('ps', 'stop', 'up')))

        self.assertTrue(all(path.name.endswith('.failed') for path in (self.root / 'tmp').iterdir() if path.is_dir()))

    def test_invalid_captured_configuration_fails_before_worker_dispatch(self):
        (self.root / 'provider.toml').write_bytes(b'\xff')
        result = self.execute()

        self.assertNotEqual(0, result.returncode)
        self.assertFalse((self.root / 'probes').exists())
        self.assertTrue(self.run_directory().name.endswith('.failed'))

    def test_new_execution_grant_is_not_silently_dropped(self):
        rendered = json.loads((self.root / 'rendered.json').read_text())
        rendered['services']['provider']['privileged'] = True

        (self.root / 'rendered.json').write_text(json.dumps(rendered))
        result = self.execute()

        self.assertNotEqual(0, result.returncode)
        self.assertEqual(['projection', 'native'], (self.root / 'probes').read_text().splitlines())
        self.assertFalse(any(('ps' in command) for command in self.commands()))
        self.assertTrue(self.run_directory().name.endswith('.failed'))

    def test_only_explicit_null_skips_native_capacity(self):
        result = self.execute(TEST_FAILURE='null')

        self.assertEqual(0, result.returncode, result.stderr)
        self.assertEqual(['projection', 'config'], (self.root / 'probes').read_text().splitlines())
