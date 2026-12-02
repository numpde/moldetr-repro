"""Checkpoint inputs survive until the real shell controller joins cleanup."""
import json
import hashlib
import os
from pathlib import Path
import shutil
import signal
import subprocess
import tempfile
import time
import unittest

from make.bootstrap.acquisition.tools.work import read_record

ROOT = Path(__file__).resolve().parents[3]


class WeightRunTests(unittest.TestCase):
    def fixture(self, directory, outcome):
        root = Path(directory)
        for name in ('Makefile', 'project.mk', 'make/model.mk', 'make/bootstrap/acquisition/tools/weights.sh', 'make/bootstrap/acquisition/tools/weights.py',
                     'make/bootstrap/acquisition/tools/operator.sh',
                     'make/bootstrap/acquisition/tools/work.py',
                     'make/bootstrap/acquisition/tools/inference_native.sh'):
            target = root / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / name, target)
        (root / 'bin').mkdir()
        git = root / 'bin/git'
        git.write_text('#!/bin/sh\nprintf "%040d\\n" 0\n')
        git.chmod(0o755)
        config = {'services': {'download': {'image': 'curl:pinned', 'network_mode': 'none', 'depends_on': {}}},
                  'volumes': {'checkpoints': {'name': 'fixture-checkpoints'}}}
        bake = {'target': {'provider': {'args': {'PYTHON_BASE': 'python:pinned'}}}}
        docker = root / 'bin/docker'
        docker.write_text('''#!/bin/bash
set -eu
if [[ $1 == context ]]; then
    [[ $2 == inspect && $3 == fixture-context ]]
    printf 'unix:///fixture.sock\n'
    exit 0
fi
if [[ $1 == --host ]]; then [[ $2 == unix:///fixture.sock ]]; shift 2; fi
if [[ ${!#} == volume-init ]]; then
    [[ " $* " == *' --pull missing '* ]]
    printf initialized > "$TEST_RELEASE.initialized"
    exit 0
fi
if [[ $TEST_OUTCOME == predispatch ]]; then
    printf ready > "$TEST_RELEASE.ready"
    while :; do sleep .01; done
fi
case $1 in
compose) printf "%s\\n" '''\
                          + repr(json.dumps(config) if outcome != 'setup-failure' else 'invalid') + ';;\n'\
                          + 'buildx) printf "%s\\n" ' + repr(json.dumps(bake)) + ';;\nesac\n')
        docker.chmod(0o755)
        acquisition = root / 'make/bootstrap/acquisition/tools/acquire.sh'
        acquisition.write_text('''set -eu
[[ $1 == unix:///fixture.sock && $2 == python:pinned && $3 == system && $4 == --retired-receipt ]]
[[ $6 == --compose && $8 == worker-online && $9 == "$EXPECTED_NAMESPACE-weights-writer" ]]
[[ $EXPECT_INITIALIZED == no || -f $TEST_RELEASE.initialized ]]
receipt=$5
output=$(dirname "$receipt")
printf started > "$output/dispatched"
if [[ $TEST_OUTCOME == cancelled ]]; then
    trap 'trap "" TERM; printf started > "$output/cleanup-started"; while [[ ! -f "$TEST_RELEASE" ]]; do sleep .01; done; printf "retired\\n" > "$receipt"; exit 143' TERM
    printf ready > "$output/ready"
    while :; do sleep .01; done
fi
case $TEST_OUTCOME in
    success) printf 'retired\\n' > "$receipt" ;;
    failure) printf 'retired\\n' > "$receipt"; exit 23 ;;
    unknown) exit 23 ;;
    malformed) printf 'wrong\\n' > "$receipt" ;;
esac
''')
        env = dict(os.environ, PATH=str(root / 'bin') + os.pathsep + os.environ['PATH'],
                   TEST_OUTCOME=outcome, TEST_RELEASE=str(root / 'release'),
                   EXPECTED_NAMESPACE='fixture', EXPECT_INITIALIZED='no')
        command = ['bash', '-eu', '-o', 'pipefail', '-c',
                   'source "$1/make/bootstrap/acquisition/tools/weights.sh" "$1"; docker=(docker); docker_host=unix:///fixture.sock; IMAGE_NAMESPACE=fixture; trap "wait; exit 143" TERM; weights_download system',
                   'bash', str(root)]
        return root, command, env

    def test_make_selected_engine_and_route_reach_acquisition(self):
        with tempfile.TemporaryDirectory() as directory:
            root, _, env = self.fixture(directory, 'success')
            namespace = next(line.split(':=')[1].strip() for line in
                             (root / 'project.mk').read_text().splitlines()
                             if line.startswith('override export IMAGE_NAMESPACE'))
            env.update(EXPECTED_NAMESPACE=namespace, EXPECT_INITIALIZED='yes')
            for name in ('MAKEFLAGS', 'MFLAGS', 'GNUMAKEFLAGS', 'MAKEOVERRIDES', 'MAKEFILES', 'MAKELEVEL'):
                env.pop(name, None)
            result = subprocess.run(['make', '-f', str(root / 'Makefile'), 'weights/download',
                                     'DOCKER_CONTEXT=fixture-context', 'PROXY_URL=system'],
                                    cwd=root, env=env, capture_output=True, text=True, timeout=10)
            self.assertEqual(0, result.returncode, result.stderr)
            (run,) = (root / 'tmp').iterdir()
            self.assertTrue(run.name.endswith('_weights-download'))
            self.assertEqual('unix:///fixture.sock', read_record(run / 'inputs/request.json')['engine'])

    def test_acquisition_forwards_optional_receipt_to_the_existing_owner(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            owner = root / 'make/bootstrap/acquisition/acquisition_tool'
            owner.mkdir(parents=True)
            (owner.parent / 'tools').mkdir()
            shutil.copyfile(ROOT / 'make/bootstrap/acquisition/tools/acquire.sh', root / 'make/bootstrap/acquisition/tools/acquire.sh')
            (owner / 'source_update.py').write_text('')
            (owner / 'owner.sh').write_text('''acquisition_scope() {
    printf '%s\\0' "$@" > "$TEST_SCOPE"
}
''')
            output = root / 'scope'
            env = dict(os.environ, TEST_SCOPE=str(output))
            base = ['bash', str(root / 'make/bootstrap/acquisition/tools/acquire.sh'), 'unix:///fixture.sock', 'python:pinned', 'system']
            for receipt in ([], ['--retired-receipt', str(root / 'retired')]):
                result = subprocess.run(base + receipt + ['--compose', 'grant.json', 'worker-online', 'writer'],
                                        env=env, capture_output=True, text=True, timeout=5)
                self.assertEqual(0, result.returncode, result.stderr)
                self.assertEqual(['--endpoint', 'unix:///fixture.sock', '--bootstrap-image', 'python:pinned',
                                  *receipt, '--', 'run_acquisition'], output.read_text().split('\0')[:-1])
            output.unlink()
            result = subprocess.run(base + ['--retired-receipt'], env=env,
                                    capture_output=True, text=True, timeout=5)
            self.assertNotEqual(0, result.returncode)
            self.assertIn('unbound variable', result.stderr)
            self.assertFalse(output.exists())

    def test_terminal_publication_requires_exact_retirement(self):
        for outcome, expected_status, suffix in (
            ('success', 0, ''), ('failure', 23, '.failed'),
            ('unknown', 23, '.in-progress'), ('malformed', 1, '.in-progress'),
            ('setup-failure', 1, '.failed'),
        ):
            with self.subTest(outcome=outcome), tempfile.TemporaryDirectory() as directory:
                root, command, env = self.fixture(directory, outcome)
                result = subprocess.run(command, cwd=root, env=env, capture_output=True, text=True, timeout=10)
                self.assertEqual(expected_status, result.returncode, result.stderr)
                (run,) = (root / 'tmp').iterdir()
                self.assertTrue(run.name.endswith('_weights-download' + suffix), run)
                if outcome == 'setup-failure':
                    self.assertFalse((run / 'inputs/dispatched').exists())
                    continue
                overlay = run / 'inputs/worker.json'
                self.assertEqual(0o600, overlay.stat().st_mode & 0o777)
                self.assertEqual('fixture-checkpoints', read_record(overlay)['volumes']['checkpoints']['name'])
                if outcome == 'success':
                    facts = read_record(run / 'weights.json')
                    self.assertEqual('fixture-checkpoints', facts['volume'])
                    self.assertEqual(hashlib.sha256(overlay.read_bytes()).hexdigest(), facts['configuration_sha256'])
                elif outcome == 'failure':
                    self.assertEqual(23, read_record(run / 'weights.json')['exit_status'])

    def test_term_before_dispatch_publishes_known_failed_setup(self):
        with tempfile.TemporaryDirectory() as directory:
            root, command, env = self.fixture(directory, 'predispatch')
            process = subprocess.Popen(command, cwd=root, env=env, stdout=subprocess.PIPE,
                                       stderr=subprocess.PIPE, text=True, start_new_session=True)
            try:
                deadline = time.monotonic() + 5
                while not (root / 'release.ready').exists() and time.monotonic() < deadline:
                    time.sleep(.01)
                self.assertTrue((root / 'release.ready').exists())
                os.killpg(process.pid, signal.SIGTERM)
                _, error = process.communicate(timeout=10)
                self.assertEqual(143, process.returncode, error)
                (run,) = (root / 'tmp').iterdir()
                self.assertTrue(run.name.endswith('.failed'))
                self.assertFalse((run / 'inputs/dispatched').exists())
                self.assertEqual(143, read_record(run / 'weights.json')['exit_status'])
            finally:
                if process.poll() is None:
                    os.killpg(process.pid, signal.SIGTERM)
                process.communicate(timeout=10)

    def test_term_joins_cleanup_before_terminal_publication(self):
        with tempfile.TemporaryDirectory() as directory:
            root, command, env = self.fixture(directory, 'cancelled')
            process = subprocess.Popen(command, cwd=root, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                       text=True, start_new_session=True)
            try:
                deadline = time.monotonic() + 5
                ready = []
                while time.monotonic() < deadline:
                    ready = list(root.glob('tmp/*/inputs/ready'))
                    if ready or process.poll() is not None:
                        break
                    time.sleep(.01)
                self.assertEqual(1, len(ready))
                run = ready[0].parents[1]
                # Signal the shell that owns acquisition and terminal publication.
                os.killpg(process.pid, signal.SIGTERM)
                deadline = time.monotonic() + 5
                while not (run / 'inputs/cleanup-started').exists() and time.monotonic() < deadline:
                    time.sleep(.01)
                self.assertTrue((run / 'inputs/cleanup-started').exists())
                self.assertIsNone(process.poll())
                self.assertTrue(run.exists())
                self.assertFalse((run / 'inputs/retired').exists())
                (root / 'release').touch()
                _, error = process.communicate(timeout=10)
                self.assertEqual(143, process.returncode, error)
                (terminal,) = (root / 'tmp').iterdir()
                self.assertTrue(terminal.name.endswith('.failed'))
                self.assertEqual(143, read_record(terminal / 'weights.json')['exit_status'])
                self.assertEqual('retired\n', (terminal / 'inputs/retired').read_text())
            finally:
                (root / 'release').touch(exist_ok=True)
                if process.poll() is None:
                    os.killpg(process.pid, signal.SIGTERM)
                process.communicate(timeout=10)
