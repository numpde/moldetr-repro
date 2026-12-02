"""Run selected deployments and isolated model tests with Compose."""

import argparse
from contextlib import contextmanager
import json
import logging
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import uuid

from make.bootstrap.acquisition.tools.work import checkout_image_lease

ROOT = Path(__file__).resolve().parents[1]
log = logging.getLogger(__name__)


class Runtime:
    def __init__(self, host, deployment):
        if not host:
            raise ValueError('Select a local Docker host socket explicitly for runtime operations')

        self.environment = {key: value for (key, value) in os.environ.items() if not key.startswith(('COMPOSE_', 'BUILDX_')) and (key not in ('DOCKER_HOST', 'DOCKER_CONTEXT', 'DOCKER_TLS_VERIFY', 'DOCKER_CERT_PATH'))}
        self.docker = ['docker', '--host', host]
        self.deployment = deployment
        self.directory = ROOT / 'deployments' / deployment

        if deployment and (not re.fullmatch(r'[a-z0-9][a-z0-9_-]*', deployment) or not self.directory.is_dir()):
            raise ValueError(f'Cannot select DEPLOYMENT={deployment!r}: choose an existing deployments directory')

    def run(self, command, **kwargs):
        try:
            return subprocess.run(command, cwd=ROOT, env=self.environment, check=True, **kwargs)
        except subprocess.CalledProcessError as error:
            if error.stderr:
                print(error.stderr, file=sys.stderr, end='')

            raise

    def compose(self, api=False, project=None, extra_files=()):
        if not self.deployment:
            raise ValueError('Select DEPLOYMENT explicitly for Compose operations')

        command = self.docker + ['compose', '--project-directory', str(ROOT), '--env-file', '/dev/null', '-f', str(ROOT / 'compose/inference.yaml'), '-f', str(self.directory / 'compose.yaml')]

        if not api:
            command += ['--profile', 'manual']

        if api:
            command += ['-f', str(ROOT / 'compose/provider.yaml'), '-f', str(self.directory / 'provider.yaml')]

        for path in extra_files:
            command += ['-f', str(ROOT / path)]

        if project:
            command += ['--project-name', project]

        return command

    def config(self, api=False):
        return json.loads(self.run(self.compose(api=api) + ['config', '--format', 'json'], capture_output=True, text=True).stdout)

    def containers(self, plan):
        identifiers = self.run(self.compose(api=True) + ['ps', '--all', '--quiet'], capture_output=True, text=True).stdout.split()
        if not identifiers:
            return []
        containers = json.loads(self.run(self.docker + ['container', 'inspect', *identifiers], capture_output=True, text=True).stdout)
        for container in containers:
            labels = container['Config']['Labels']
            if labels.get('com.docker.compose.project.working_dir') != str(ROOT) or labels.get('com.docker.compose.project') != plan['name']:
                raise ValueError(f'Cannot change {plan["name"]!r}: container {container["Id"]} belongs to another checkout or project')
        return containers

    def up(self):
        with checkout_image_lease(ROOT, exclusive=True):
            self._up()

    def _up(self):
        from make.capacity import check

        plan = self.config(api=True)
        check(self, plan)
        command = self.compose(api=True)
        containers = self.containers(plan)
        providers = [container['Id'] for container in containers if container['Config']['Labels'].get('com.docker.compose.service') == 'provider']
        if len(providers) > 1:
            raise ValueError('Cannot replace the workers: more than one provider owns the selected deployment')
        if not providers and containers:
            raise RuntimeError('Cannot replace workers: the provider is absent, so SDK retirement is unconfirmed; inspect the retained services')
        images = [service['image'] for service in plan['services'].values() if not service.get('profiles')]
        self.run(self.docker + ['image', 'inspect', *images], stdout=subprocess.DEVNULL)
        # Admit the real mounted API, signer, endpoints and service policy in
        # the selected provider image before signalling the incumbent.
        self.run(command + ['run', '--rm', '--no-deps', '-T', 'provider', *plan['services']['provider']['command'], '--check-config'])
        for provider in providers:
            log.info('Stopping the current provider and waiting for SDK retirement')
            self.run(self.docker + ['stop', '--signal', 'SIGTERM', '--timeout', '-1', provider])
            state = json.loads(self.run(self.docker + ['container', 'inspect', '--format', '{{json .State}}', provider], capture_output=True, text=True).stdout)
            if state['Running'] or state['ExitCode'] != 0:
                raise RuntimeError(f'Cannot replace workers: provider {provider} did not confirm SDK retirement; {state["ExitCode"]=}')
        try:
            self.run(command + ['up', '-d', '--no-build', '--pull', 'never', '--wait', '--wait-timeout', '150'])
        except subprocess.CalledProcessError as error:
            error.add_note('Startup did not confirm readiness. The old provider may already be retired and replacement services may exist. Use make status and make logs with the same DEPLOYMENT/DOCKER_CONTEXT; preserve volumes and resolve the reported failure before retrying up. No rollback was attempted.')
            raise
        log.info('Containers started for %s; this does not confirm API or model readiness', self.deployment)

    def down(self):
        with checkout_image_lease(ROOT, exclusive=True):
            self._down()

    def _down(self):
        command = self.compose(api=True)
        containers = self.containers(self.config(api=True))
        providers = [container['Id'] for container in containers if container['Config']['Labels'].get('com.docker.compose.service') == 'provider']
        if len(providers) > 1:
            raise ValueError('Cannot stop the deployment: more than one provider owns the selected deployment')
        if not providers and containers:
            raise RuntimeError('Cannot stop the deployment workers: the provider is absent, so SDK retirement is unconfirmed; inspect the retained services')
        for provider in providers:
            self.run(self.docker + ['stop', '--signal', 'SIGTERM', '--timeout', '-1', provider])
            state = json.loads(self.run(self.docker + ['container', 'inspect', '--format', '{{json .State}}', provider], capture_output=True, text=True).stdout)
            if state['Running'] or state['ExitCode'] != 0:
                raise RuntimeError(f'Cannot stop workers: provider {provider} did not confirm SDK retirement; {state["ExitCode"]=}')
        self.run(command + ['down'])

    def check(self, category='all'):
        definition = json.loads(self.run(self.docker + ['buildx', 'bake', '-f', 'compose/images.yaml', '--print', 'provider'], capture_output=True, text=True).stdout)
        image = definition['target']['provider']['tags'][0]
        command = self.docker + ['run', '--rm', '--pull=never', '--network', 'none', '--read-only', '--cap-drop', 'ALL', '--security-opt', 'no-new-privileges', '--pids-limit', '64', '--cpus', '1', '--memory', '512m', '--tmpfs', '/tmp:rw,nosuid,nodev,noexec,size=64m', '-e', 'PROVIDER_CORE_IN_CONTAINER=1', '-e', 'PYTHONPATH=/tests/provider:/opt/provider', '--mount', f'type=bind,src={ROOT / "tests"},dst=/tests,readonly', '--entrypoint', 'python', image, '-B', '-m', 'unittest', 'discover']

        for scenario in (('normative', 'adversarial') if category == 'all' else (category,)):
            log.info('Running %s provider tests', scenario)
            self.run(command + ['-s', '/tests/provider/' + scenario, '-p', 'test_*.py', '-v'])

        log.info('Provider tests passed')

    @contextmanager
    def isolated(self, extra_files=()):
        project = self.environment['IMAGE_NAMESPACE'] + '-run-' + uuid.uuid4().hex[:12]
        command = self.compose(project=project, extra_files=extra_files)
        failure = None

        try:
            yield command
        except BaseException as error:
            failure = error

            raise
        finally:
            try:
                log.info('Retiring isolated project %s', project)
                self.run(command + ['down', '--remove-orphans', '--volumes', '--timeout', '30'])
                log.info('Isolated project %s retired', project)
            except subprocess.CalledProcessError:
                if failure is None:
                    raise

                failure.add_note('Isolated project cleanup failed; retry ' + shlex.join(command + ['down', '--remove-orphans', '--volumes']))

    def manual(self):
        with self.isolated() as command:
            log.info('Starting isolated worker for %s', self.deployment)
            self.run(command + ['up', '-d', '--no-build', '--pull', 'never', 'worker'])
            log.info('Starting manual client; reading request batches from stdin until EOF')
            self.run(command + ['run', '--rm', '--no-deps', '-T', 'manual'])

        log.info('Manual run complete')

    def test_model(self):
        from make import model_test

        model_test.check(self, root=ROOT)


def main():
    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument('action', choices=('check', 'test/model', 'up', 'down', 'config', 'manual/config', 'status', 'logs', 'manual'))
    parser.add_argument('--host', required=True, help='Resolved local Unix socket for the selected Docker context')
    parser.add_argument('--deployment', default='')
    parser.add_argument('--category', choices=('all', 'normative', 'adversarial'), default='all')
    args = parser.parse_args()

    log.info('Starting %s%s', args.action, f' for {args.deployment}' if args.deployment else '')
    runtime = Runtime(args.host, args.deployment)

    if args.action == 'check':
        runtime.check(args.category)
    elif args.action == 'test/model':
        runtime.test_model()
    elif args.action in ('up', 'down'):
        getattr(runtime, args.action)()
    elif args.action in ('config', 'manual/config'):
        print(json.dumps(runtime.config(api=args.action == 'config'), indent=2))
    elif args.action == 'status':
        runtime.run(runtime.compose(api=True) + ['ps', '--all'])
    elif args.action == 'logs':
        runtime.run(runtime.compose(api=True) + ['logs', '--follow', '--tail', '100', 'provider', 'worker'])
    elif args.action == 'manual':
        runtime.manual()


if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO, format='%(message)s')

    try:
        main()
    except subprocess.CalledProcessError as error:
        for note in getattr(error, '__notes__', ()):
            print(note, file=sys.stderr)

        raise SystemExit(error.returncode)
