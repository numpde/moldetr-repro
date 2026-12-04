"""Resolve complete role wheel locks and assemble their checked inputs offline."""

import argparse
from contextlib import contextmanager
import errno
import hashlib
import json
import logging
import os
from pathlib import Path
import shutil
import stat
import subprocess
import sys
import tempfile
import tomllib

from make.bootstrap.acquisition.tools.work import (
    checkout_image_lease,
    complete_run,
    retained_run,
    write_record,
    read_record,
    run_lock,
)

ROOT = Path(__file__).resolve().parents[1]
log = logging.getLogger(__name__)


def digest(path):
    with path.open('rb') as source:
        return hashlib.file_digest(source, 'sha256').hexdigest()


def _acquisition_retired(receipt_path: Path) -> bool:
    """Admit only the scope's exact operator-owned completion receipt."""

    try:
        receipt_descriptor = os.open(receipt_path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)

        with os.fdopen(receipt_descriptor, 'rb') as receipt_stream:
            receipt_metadata = os.fstat(receipt_stream.fileno())

            return (
                stat.S_ISREG(receipt_metadata.st_mode) and
                (receipt_metadata.st_uid == os.getuid()) and
                (receipt_stream.read(9) == b'retired\n')
            )
    except OSError:
        # Unreadable receipts cannot authorize publication; preserve uncertainty.
        return False


class Build:
    def __init__(self, host, pool, proxy=None):
        if os.getuid() == 0:
            raise ValueError('Run dependency and image operations as the non-root checkout owner so cache files retain that ownership')

        if not host:
            raise ValueError('Select a local Docker host socket explicitly for image and dependency operations')

        if not pool:
            raise ValueError('Select WHEELHOUSE explicitly; build inputs come from that shared pool')

        self.pool = Path(pool).resolve(strict=True)

        if not self.pool.is_dir() or (self.pool == ROOT) or (ROOT in self.pool.parents) or (self.pool in ROOT.parents):
            raise ValueError(f'WHEELHOUSE={str(self.pool)!r} should be a directory outside the checkout and its ancestors')

        self.environment = {
            key: value
            for (key, value) in os.environ.items()
            if
            not key.startswith(('COMPOSE_', 'BUILDX_')) and
            (key not in ('DOCKER_HOST', 'DOCKER_CONTEXT', 'DOCKER_TLS_VERIFY', 'DOCKER_CERT_PATH'))
        }

        (self.host, self.proxy) = (host, proxy)
        self.docker = ['docker', '--host', host]

    def run(self, arguments, **kwargs):
        if not kwargs.get('capture_output'):
            kwargs.setdefault('stderr', getattr(self, 'operation_stderr', None))
            kwargs.setdefault('stdout', getattr(self, 'operation_stderr', None))

        try:
            return subprocess.run(arguments, cwd=ROOT, env=self.environment, check=True, **kwargs)
        except subprocess.CalledProcessError as error:
            if error.stderr:
                print(error.stderr, file=sys.stderr, end='')

            raise

    @contextmanager
    def operation(self, operation, profile):
        """Retain mounted inputs on interruption; only a completed owner publishes."""
        revision = self.run(['git', 'rev-parse', 'HEAD'], capture_output=True, text=True).stdout.strip()

        request = {
            'profile': profile,
            'engine': self.host,
            'revision': revision,
            'dependencies': [],
            'wheelhouse': str(self.pool),
        }

        with retained_run(ROOT, operation, request, 'result.json') as run:
            log.info('%s run: %s', operation, run)
            previous = getattr(self, 'operation_stderr', None)

            with (run / 'logs/operation.log').open('x') as errors:
                os.fchmod(errors.fileno(), 0o600)
                self.operation_stderr = errors

                try:
                    yield run
                finally:
                    self.operation_stderr = previous

    def bake(self, target):
        document = json.loads(
            self.run(
                self.docker + ['buildx', 'bake', '-f', 'compose/images.yaml', '--print', target],
                capture_output=True,
                text=True,
            ).stdout
        )

        return document['target'][target]

    def image(self, service):
        document = json.loads(
            self.run(
                self.docker + ['compose', '-f', 'compose/images.yaml', 'config', '--format', 'json'],
                capture_output=True,
                text=True,
            ).stdout
        )

        return document['services'][service]['image']

    def require_image(self, image):
        self.run(self.docker + ['image', 'inspect', image], stdout=subprocess.DEVNULL)

    def wheelhouse_artifacts(self, acquire=False):
        pin = json.loads((ROOT / 'builds/wheelhouse-release.json').read_text())
        tool = self.pool / pin['name']

        if acquire:
            image = self.bake('worker-cpu')['args']['PYTHON_BASE']

            self.require_image(image)

            self.run(
                self.acquisition_command(
                    image,
                    [
                        (self.pool, '/pool'),
                        (ROOT / 'builds/wheelhouse-release.json', '/wheelhouse-release.json'),
                        (
                            ROOT / 'make/bootstrap/acquisition/acquisition_tool/adapters/public_release.py',
                            '/public_release.py',
                        ),
                    ],
                    [
                        '-B',  # Keep bytecode out of captured source mounts.
                        '/public_release.py',  # Execute the verified shared artifact owner.
                        '--declaration',
                        '/wheelhouse-release.json',  # Read the exact tool URL and digest.
                        '--pool',
                        '/pool',  # Retain verified bytes in the shared pool.
                    ],
                    writable_pool=True,
                )
            )

        if not tool.is_file():
            raise FileNotFoundError(f'Cannot use independent Wheelhouse: {tool=!s} is missing; run make wheelhouse/acquire')

        if digest(tool) != pin['sha256']:
            raise ValueError(f'Cannot use independent Wheelhouse: {tool=!s} has a different SHA-256 from builds/wheelhouse-release.json')

        return (tool, pin['sha256'])

    def container_options(self, mounts, writable_pool=False, scratch=None):
        command = [
            '--read-only',
            '--cap-drop',
            'ALL',
            '--security-opt',
            'no-new-privileges',
            '--pids-limit',
            '64',
            '--cpus',
            '2',
            '--memory',
            '4g',
            '--tmpfs',
            '/tmp:rw,nosuid,nodev,size=3g',
            '-e',
            'HOME=/tmp',
            '-e',
            'PROVIDER_CORE_IN_CONTAINER=1',
        ]

        if scratch is not None:
            mounts = [*mounts, (scratch, '/scratch')]
            command += ['-e', 'UV_CACHE_DIR=/scratch']

        for (source, target) in mounts:
            if ',' in str(source):
                raise ValueError(f'Cannot mount {source}: Docker bind paths cannot contain commas')

            command += [
                '--mount',
                f'type=bind,src={source},dst={target}'
                + ('' if (writable_pool and (target == '/pool')) or (target == '/scratch') else ',readonly'),
            ]

        return command

    def container(self, image, mounts, writable_pool=False, scratch=None):
        user = '65532:65532'

        if writable_pool or (scratch is not None):
            options = json.loads(
                self.run(
                    self.docker + ['info', '--format', '{{json .SecurityOptions}}'],
                    capture_output=True,
                    text=True
                ).stdout
            )

            if 'name=rootless' not in options:
                raise ValueError('Resolver scratch requires a rootless engine so host files retain the invoking user')

            user = '0:0'

        return (
            self.docker
            + ['run', '--rm', '--pull=never', '--network', 'none', '--user', user]
            + self.container_options(mounts, writable_pool, scratch)
            + ['--entrypoint', 'python', image]
        )

    def acquisition_command(
        self,
        image_identity: str,
        mounted_inputs: list[tuple[Path, str]],
        application_arguments: list[str],
        *,
        writable_pool: bool = False,
        retired_receipt: Path | None = None,
    ) -> list[str]:
        """Project the existing acquisition gateway and optional retirement receipt."""

        if self.proxy is None:
            raise ValueError('Acquisition requires explicit PROXY_URL=<interface-or-url> or PROXY_URL=none')

        return [
            'bash',
            str(ROOT / 'make/bootstrap/acquisition/tools/acquire.sh'),
            self.host,
            image_identity,
            self.proxy,
            *([] if retired_receipt is None else ['--retired-receipt', str(retired_receipt)]),
            *self.container_options(mounted_inputs, writable_pool),
            '--entrypoint',
            'python',
            '--',
            *application_arguments,
        ]

    def wheelhouse_tool(
        self,
        image_identity: str,
        captured_inputs: Path,
        *tool_arguments: str,
        online: bool = False,
        scratch: Path | None = None,
        retired_receipt: Path | None = None,
    ) -> str:
        """Run the captured tool for the selected target while streaming progress to stderr."""
        wheel_mounts = [(self.pool, '/pool'), (captured_inputs, '/stage')]

        wheel_command = [
            '-B',  # Keep bytecode out of captured source mounts.
            '/stage/wheelhouse.pyz',  # Run the captured independently pinned tool.
            *tool_arguments,  # Pass the caller's complete lock operation unchanged.
        ]

        if online:
            if retired_receipt is None:
                raise ValueError('Online Wheelhouse operations require their own retained retirement receipt')

            if scratch is not None:
                wheel_mounts.append((scratch, '/scratch'))

            worker_command = self.acquisition_command(
                image_identity,
                wheel_mounts,
                wheel_command,
                writable_pool=(tool_arguments[0] == 'acquire'),
                retired_receipt=retired_receipt,
            )
        else:
            worker_command = self.container(image_identity, wheel_mounts, scratch=scratch) + wheel_command

        try:
            return self.run(worker_command, stdout=subprocess.PIPE, text=True).stdout
        except subprocess.CalledProcessError as acquisition_failure:
            if not (online and _acquisition_retired(retired_receipt)):
                raise

            try:
                complete_run(ROOT, captured_inputs.parent, {'exit_status': acquisition_failure.returncode}, 'failure')
            except BaseException as publication_failure:
                raise BaseExceptionGroup(
                    'Acquisition and failure-record completion both failed',
                    (acquisition_failure, publication_failure),
                ) from None

            raise

    def prepare_lock_image(self, target):
        log.info('Preparing the dependency resolver image')
        base = target['args']['PYTHON_BASE']
        lock = self.bake('lock')

        self.require_image(base)
        self.require_image(lock['contexts']['uv'].removeprefix('docker-image://'))

        self.run(
            self.docker
            + [
                'buildx',
                'bake',
                '-f',
                'compose/images.yaml',
                'lock',
                '--set',
                'lock.args.PYTHON_BASE=' + base,
                '--load',
            ]
        )

        return lock['tags'][0]

    def captured_tool(self, stage):
        """Capture the independent tool and verify the bytes that this operation will execute."""
        (tool, checksum) = self.wheelhouse_artifacts()
        destination = stage / 'wheelhouse.pyz'

        shutil.copyfile(tool, destination)

        if digest(destination) != checksum:
            raise ValueError(f'Cannot use captured Wheelhouse {destination=!s}: its SHA-256 differs from the independent tool pin')

    def capture_inputs(self, role_profile, run_directory, *, locked):
        """Settle local capture failures before any input is granted to an engine."""
        role_directory = ROOT / 'builds' / role_profile
        captured_inputs = run_directory / 'inputs'
        lock_path = role_directory / 'pylock.toml'

        try:
            if locked:
                if not lock_path.is_file():
                    raise FileNotFoundError(f'Cannot use {role_profile=}: complete wheel {lock_path=!s} is missing; prepare the declared prerequisites and run make lock')

            shutil.copyfile(role_directory / 'pyproject.toml', captured_inputs / 'pyproject.toml')

            if locked:
                shutil.copyfile(lock_path, captured_inputs / 'pylock.toml')
                captured_lock = json.loads((captured_inputs / 'pylock.toml').read_text())

                if not (captured_lock.get('project-sha256') == digest(captured_inputs / 'pyproject.toml')):
                    raise ValueError(f'Cannot use {role_profile=}: {lock_path=!s} was not resolved from the current pyproject.toml; run make lock for this profile')

            project_declaration = tomllib.loads((captured_inputs / 'pyproject.toml').read_text())

            self.captured_tool(captured_inputs)
        except BaseException as capture_failure:
            try:
                complete_run(ROOT, run_directory, {}, 'failure')
            except BaseException as publication_failure:
                raise BaseExceptionGroup(
                    'Input capture and failure-record completion both failed',
                    (capture_failure, publication_failure)
                ) from None

            raise

        return project_declaration

    def prepare(self, profile):
        """Acquire exact declared wheel inputs before metadata-only role locking."""

        with self.operation('prepare', profile) as run:
            stage = run / 'inputs'
            project_declaration = self.capture_inputs(profile, run, locked=False)
            image = self.bake(profile)['args']['PYTHON_BASE']

            self.require_image(image)

            prepared = []

            for (source_index, (package, source)) in enumerate(
                project_declaration['tool']['wheelhouse'].get('sources', {}).items()
            ):
                if (not isinstance(source, dict)) or ('sha256' not in source):
                    continue

                result = self.wheelhouse_tool(
                    image,
                    stage,
                    'acquire',  # Prepare the declared exact wheel without dependency resolution.
                    '--project',  # Use the same captured source declaration as role locking.
                    '/stage/pyproject.toml',  # Let Wheelhouse verify wheel identity and real metadata.
                    '--package',  # Select one exact declaration before resolving the role.
                    package,  # Do not infer URLs or rewrite package-specific origins.
                    '--pool',  # Publish only verified immutable wheel bytes.
                    '/pool',  # Retain already verified unchanged wheels across later updates.
                    online=True,
                    retired_receipt=run / 'logs' / f'prepare-{source_index}.retired',
                )

                prepared.append({'package': package, 'sha256': source['sha256'], 'result': json.loads(result)})

            write_record(
                run / 'result.json',
                {'project_sha256': digest(stage / 'pyproject.toml'), 'prepared': prepared}
            )

    def lock(self, profile):
        """Resolve one complete role and replace its generated lock only after success."""
        directory = ROOT / 'builds' / profile

        with self.operation('lock', profile) as run:
            stage = run / 'inputs'

            self.capture_inputs(profile, run, locked=False)
            target = self.bake(profile)
            image = self.prepare_lock_image(target)

            scratch = stage / 'scratch'

            scratch.mkdir(mode=0o700)
            log.info('Resolving complete %s wheel selection', profile)

            self.wheelhouse_tool(
                image,
                stage,
                'lock',  # Resolve this role's complete installation environment.
                '--project',  # Read only the captured dependency declaration.
                '/stage/pyproject.toml',  # Keep input identity stable during resolution.
                '--lock',  # Let Wheelhouse atomically render its authoritative selection.
                '/scratch/pylock.toml',  # Keep resolver output in writable private scratch.
                '--pool',  # Prefer eligible already verified cached wheels.
                '/pool',  # Keep the pool read-only during metadata-only resolution.
                online=True,
                scratch=scratch,
                retired_receipt=run / 'logs/lock.retired',
            )

            resolved = json.loads((scratch / 'pylock.toml').read_text())
            resolved['project-sha256'] = digest(stage / 'pyproject.toml')
            lock_bytes = (json.dumps(resolved, indent=2, sort_keys=True) + '\n').encode()

            with tempfile.NamedTemporaryFile(dir=directory, prefix='.pylock-', delete=False) as generated:
                temporary_lock = Path(generated.name)

                try:
                    generated.write(lock_bytes)

                    generated.flush()
                    os.fsync(generated.fileno())
                    temporary_lock.chmod(0o644)
                    os.replace(temporary_lock, directory / 'pylock.toml')
                finally:
                    temporary_lock.unlink(missing_ok=True)

            write_record(
                run / 'result.json',
                {
                    'path': str(directory / 'pylock.toml'),
                    'sha256': hashlib.sha256(lock_bytes).hexdigest(),
                    'project_sha256': resolved['project-sha256'],
                },
            )

        log.info('Saved complete dependency lock: %s', directory / 'pylock.toml')

    @contextmanager
    def selected(self, profile, run, acquire=False):
        """Capture one complete role lock, optionally acquire it, then verify it offline."""
        stage = run / 'inputs'

        self.capture_inputs(profile, run, locked=True)
        target = self.bake(profile)
        base = target['args']['PYTHON_BASE']

        self.require_image(base)

        if acquire:
            log.info('Acquiring complete locked %s wheel selection', profile)

            self.wheelhouse_tool(
                base,
                stage,
                'acquire',  # Follow the complete locked selection without resolution.
                '--lock',  # Read the single captured role lock.
                '/stage/pylock.toml',  # Keep input identity stable through acquisition.
                '--pool',  # Publish verified wheels to the selected shared pool.
                '/pool',  # Preserve existing conflicting bytes instead of replacing them.
                online=True,
                retired_receipt=run / 'logs/acquire.retired',
            )

        log.info('Checking complete %s wheel selection offline', profile)

        checked = json.loads(
            self.wheelhouse_tool(
                base,
                stage,
                'check',  # Verify every locked wheel for the actual target interpreter.
                '--lock',  # Read the same captured role lock used for acquisition.
                '/stage/pylock.toml',  # Never select a post-resolution package subset.
                '--pool',  # Resolve only the selected cached wheel bytes.
                '/pool',  # Keep the warm pool read-only.
            )
        )

        yield (stage, target, checked['artifact_entries'])

    def acquire(self, profile):
        """Acquire the exact complete role selection without dependency resolution."""

        with (
            self.operation('acquire', profile) as run,
            self.selected(profile, run, acquire=True) as (stage, _plan, artifacts),
        ):
            write_record(
                run / 'result.json',
                {
                    'artifact_entries': artifacts,
                    'project_sha256': digest(stage / 'pyproject.toml'),
                    'lock_sha256': digest(stage / 'pylock.toml'),
                },
            )

        log.info('Dependencies ready for %s', profile)

    def build(self, profile):
        """Build offline from the complete checked wheel selection and its hashed projection."""

        revision = self.run(['git', 'rev-parse', 'HEAD'], capture_output=True, text=True).stdout.strip()

        request = {
            'profile': profile,
            'engine': self.host,
            'revision': revision,
            'dependencies': [],
            'wheelhouse': str(self.pool),
        }

        with (
            checkout_image_lease(ROOT, exclusive=True),
            retained_run(ROOT, 'build', request, 'images.json') as run,
            self.selected(profile, run) as (stage, plan, artifacts),
        ):
            base = plan['args']['PYTHON_BASE']
            bake_file = stage / 'bake.json'

            write_record(bake_file, {'target': {profile: plan}})

            with run_lock(ROOT):
                write_record(
                    stage / 'request.json',
                    read_record(stage / 'request.json')
                    | {
                        'project_sha256': digest(stage / 'pyproject.toml'),
                        'lock_sha256': digest(stage / 'pylock.toml'),
                        'bake_sha256': digest(bake_file),
                        'wheels': [
                            {'filename': item['filename'], 'sha256': item['sha256']}
                            for item in artifacts
                        ],
                    },
                )

            wheels = stage / 'wheels'

            wheels.mkdir()

            for artifact in artifacts:
                source = Path(artifact['source_path'])

                if source != (Path('/pool') / artifact['filename']):
                    raise ValueError(f'Cannot assemble the Bake wheel context: {source=!s} is outside the selected pool mount')

                destination = wheels / artifact['filename']
                source = self.pool / artifact['filename']

                try:
                    os.link(source, destination)
                except OSError as error:
                    if error.errno not in (errno.EXDEV, errno.EPERM, errno.EACCES, errno.EROFS):
                        raise

                    # Read-only pools and different filesystems still export only selected bytes.
                    with source.open('rb') as reader, destination.open('xb') as writer:
                        shutil.copyfileobj(reader, writer, length=65536)

                if digest(destination) != artifact['sha256']:
                    raise ValueError(f'Cannot assemble the Bake wheel context: captured {destination=!s} differs from the selected SHA-256')

            destinations = {
                'artifacts': [
                    {
                        'source_path': artifact['source_path'],
                        'sha256': artifact['sha256'],
                        'destination': '/wheels/' + artifact['filename'],
                    }
                    for artifact in artifacts
                ],
            }

            (stage / 'destinations.json').write_text(json.dumps(destinations))

            scratch = stage / 'scratch'

            scratch.mkdir(mode=0o700)

            self.wheelhouse_tool(
                base,
                stage,
                'check',  # Verify the same full selection before publishing installation input.
                '--lock',  # Read the single captured complete role lock.
                '/stage/pylock.toml',  # Prevent dependency selection drift during this build.
                '--pool',  # Verify the bytes supplied through Bake's wheel context.
                '/pool',  # Keep pooled artifacts read-only.
                '--requirements',  # Let Wheelhouse render pip's hashed installation input.
                '/scratch/install.txt',  # Publish only after complete verification succeeds.
                '--destination-map',  # Map every exact source identity and digest.
                '/stage/destinations.json',  # Retain each wheel filename at its container path.
                scratch=scratch,
            )

            log.info('Building %s offline', profile)

            with (run / 'logs/build.log').open('x') as build_log:
                os.fchmod(build_log.fileno(), 0o600)

                self.run(
                    self.docker
                    + [
                        'buildx',  # Build using the selected local engine's builder.
                        'bake',  # Preserve the repository's image composition owner.
                        '-f',  # Read the repository's declared image build graph.
                        str(bake_file),  # Build the exact admitted plan, including its original tags.
                        profile,  # Build one complete installation role.
                        '--allow',  # Grant read access to the selected wheel context.
                        'fs.read=' + str(wheels),  # Export only this role's complete selected wheel set.
                        '--allow',  # Grant read access to this operation's installation output.
                        'fs.read=' + str(scratch),  # Keep disposable installation input outside the pool.
                        '--set',  # Supply the verified wheel pool as a named build context.
                        profile + '.contexts.wheels=' + str(wheels),  # Let pip reverify captured bytes at use.
                        '--set',  # Supply the atomically rendered hashed installation input.
                        profile + '.contexts.installation=' + str(scratch),  # Exclude host paths from pip input.
                        '--load',  # Publish a local image only after the build succeeds.
                        '--metadata-file',
                        str(scratch / 'build-result.json'),
                    ],
                    stdout=build_log,
                    stderr=subprocess.STDOUT,
                )

            tags = plan['tags']
            identity = read_record(scratch / 'build-result.json')[profile]['containerimage.digest']

            image = json.loads(
                self.run(self.docker + ['image', 'inspect', identity], capture_output=True, text=True).stdout
            )[0]

            write_record(run / 'images.json', {'images': [{'tag': tag, 'id': image['Id']} for tag in tags]})

        log.info('Build complete: %s', profile)


def main():
    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument('action', choices=('wheelhouse/acquire', 'prepare', 'lock', 'acquire', 'build'))
    parser.add_argument('--profile', default='')
    parser.add_argument('--host', required=True, help='Resolved local Unix socket for the selected Docker context')
    parser.add_argument('--pool', required=True)
    parser.add_argument('--proxy')
    args = parser.parse_args()

    log.info('Starting %s%s', args.action, f' for {args.profile}' if args.profile else '')
    build = Build(args.host, args.pool, args.proxy)

    if args.action == 'wheelhouse/acquire':
        build.wheelhouse_artifacts(acquire=True)
    elif args.action == 'prepare':
        build.prepare(args.profile)
    elif args.action == 'lock':
        build.lock(args.profile)
    elif args.action == 'acquire':
        build.acquire(args.profile)
    else:
        build.build(args.profile)


if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO, format='%(message)s')

    try:
        main()
    except subprocess.CalledProcessError as error:
        raise SystemExit(error.returncode)
