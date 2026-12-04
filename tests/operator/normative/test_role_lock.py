"""Role locks retain the declaration that selected their complete wheel set."""

from functools import partial
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

from make import build

from make.bootstrap.acquisition.tools.work import (
    checkout_image_lease,
    read_record,
    write_record,
    require_settled_engine_runs,
)


class RoleLockTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()

        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.directory = self.root / 'builds/provider'

        self.directory.mkdir(parents=True)

        self.project = self.directory / 'pyproject.toml'

        self.project.write_text('[project]\n'
            'dependencies = ["provider-core==0.7.7"]\n')

        self.lock = self.directory / 'pylock.toml'
        self.checksum = build.digest(self.project)

        self.lock.write_text(json.dumps({'project-sha256': self.checksum}))

        self.builder = build.Build.__new__(build.Build)

        self.builder.host = 'unix:///fixture.sock'
        self.builder.pool = self.root / 'fixture-pool'

        self.builder.pool.mkdir()
        self.builder.run = Mock(return_value=subprocess.CompletedProcess([], 0, stdout='fixture-revision\n'))
        self.builder.bake = Mock(return_value={'args': {'PYTHON_BASE': 'pinned-base'}})
        self.builder.require_image = Mock()
        self.builder.captured_tool = Mock()
        self.builder.wheelhouse_tool = Mock(return_value='{"artifact_entries": []}')
        self.root_patch = patch.object(build, 'ROOT', self.root)

        self.root_patch.start()
        self.addCleanup(self.root_patch.stop)

    def test_changed_dependency_or_source_pin_blocks_acquisition_and_build(self):
        for change in (
            'dependencies = ["provider-core==0.7.8"]',
            '[tool.wheelhouse.sources]\n'
            'provider-core = {sha256 = "changed"}',
        ):
            for operation in (self.builder.acquire, self.builder.build):
                with self.subTest(change=change, operation=operation.__name__):
                    self.project.write_text(change + '\n')

                    with self.assertRaisesRegex(ValueError, 'current pyproject.toml; run make lock'):
                        operation('provider')

                    self.builder.bake.assert_not_called()
                    self.builder.require_image.assert_not_called()
                    self.builder.captured_tool.assert_not_called()
                    self.builder.wheelhouse_tool.assert_not_called()
                    self.assert_capture_failure_settled()

    def assert_capture_failure_settled(self):
        self.assertFalse(list((self.root / 'tmp').glob('*.in-progress')))
        failed_runs = list((self.root / 'tmp').glob('*.failed'))

        self.assertTrue(failed_runs)

        for failed_run in failed_runs:
            request = read_record(failed_run / 'inputs/request.json')

            self.assertEqual('failure', read_record(failed_run / request['output'])['outcome'])

        with checkout_image_lease(self.root, exclusive=True):
            require_settled_engine_runs(self.root, self.builder.host)

    def test_missing_lock_settles_without_engine_dispatch(self):
        self.lock.unlink()

        for operation in (self.builder.acquire, self.builder.build):
            with self.subTest(operation=operation.__name__):
                with self.assertRaises(FileNotFoundError):
                    operation('provider')

                self.assert_capture_failure_settled()

        self.builder.bake.assert_not_called()
        self.builder.wheelhouse_tool.assert_not_called()

    def test_missing_or_corrupt_tool_settles_before_any_engine_operation(self):
        self.builder.captured_tool = build.Build.captured_tool.__get__(self.builder)

        (self.root / 'builds/wheelhouse-release.json').write_text(
            json.dumps(
                {
                    'name': 'fixture.pyz',
                    'sha256': '0' * 64,
                }
            )
        )

        for tool_state in ('missing', 'corrupt'):
            if tool_state == 'corrupt':
                (self.builder.pool / 'fixture.pyz').write_bytes(b'wrong tool bytes')

            for operation in (self.builder.prepare, self.builder.lock, self.builder.acquire, self.builder.build):
                with self.subTest(tool_state=tool_state, operation=operation.__name__):
                    with self.assertRaises((FileNotFoundError, ValueError)):
                        operation('provider')

                    self.assert_capture_failure_settled()

        self.builder.bake.assert_not_called()
        self.builder.require_image.assert_not_called()
        self.builder.wheelhouse_tool.assert_not_called()
        self.assertTrue(all((call.args[0] == ['git', 'rev-parse', 'HEAD']) for call in self.builder.run.call_args_list))

    def test_changed_captured_bytes_settle_without_engine_dispatch(self):
        copyfile = build.shutil.copyfile

        def corrupt_captured_lock(source, destination):
            copyfile(source, destination)

            if destination.name == 'pylock.toml':
                destination.write_text('{"project-sha256":"changed during capture"}')

        with patch.object(build.shutil, 'copyfile', side_effect=corrupt_captured_lock):
            with self.assertRaisesRegex(ValueError, 'current pyproject.toml'):
                self.builder.acquire('provider')

        self.assert_capture_failure_settled()
        self.builder.bake.assert_not_called()
        self.builder.wheelhouse_tool.assert_not_called()

    def test_capture_interruption_settles_but_failed_publication_keeps_both_causes(self):
        capture_failure = KeyboardInterrupt()
        self.builder.captured_tool.side_effect = capture_failure

        with self.assertRaises(KeyboardInterrupt) as observed:
            self.builder.acquire('provider')

        self.assertIs(capture_failure, observed.exception)
        self.assert_capture_failure_settled()
        publication_failure = OSError('fixture publication failed')

        with patch.object(build, 'complete_run', side_effect=publication_failure):
            with self.assertRaises(BaseExceptionGroup) as observed:
                self.builder.acquire('provider')

        self.assertEqual((capture_failure, publication_failure), observed.exception.exceptions)
        self.assertEqual(1, len(list((self.root / 'tmp').glob('*.in-progress'))))
        self.builder.bake.assert_not_called()
        self.builder.wheelhouse_tool.assert_not_called()

    def test_unchanged_declaration_allows_acquisition_and_offline_check(self):
        self.builder.acquire('provider')

        self.assertEqual([call.args[2] for call in self.builder.wheelhouse_tool.call_args_list], ['acquire', 'check'])
        self.assertTrue(self.builder.wheelhouse_tool.call_args_list[0].kwargs['online'])
        (run,) = (self.root / 'tmp').glob('*_acquire')

        self.assertEqual(read_record(run / 'result.json')['artifact_entries'], [])
        self.assertEqual(read_record(run / 'result.json')['lock_sha256'], build.digest(self.lock))
        self.assertFalse((self.root / 'tmp/acquire').exists())

    def test_interrupted_acquisition_retains_mounted_inputs_and_no_success(self):
        self.builder.wheelhouse_tool.side_effect = KeyboardInterrupt()

        with self.assertRaises(KeyboardInterrupt):
            self.builder.acquire('provider')

        (run,) = (self.root / 'tmp').glob('*_acquire.in-progress')

        self.assertEqual(build.digest(run / 'inputs/pyproject.toml'), self.checksum)
        self.assertFalse((run / 'result.json').exists())

    def test_online_failure_settles_only_with_this_invocations_exact_receipt(self) -> None:
        self.builder.wheelhouse_tool = build.Build.wheelhouse_tool.__get__(self.builder)
        self.builder.run = build.Build.run.__get__(self.builder)
        self.builder.proxy = 'none'
        self.builder.environment = {}

        for (receipt_kind, exit_status) in (
            ('exact', 23),
            ('exact', 143),
            ('absent', 23),
            ('absent', 143),
            ('malformed', 23),
            ('symlink', 23),
        ):
            with self.subTest(receipt_kind=receipt_kind, exit_status=exit_status):
                previous_runs = set((self.root / 'tmp').glob('*_acquire*'))
                process_failure = subprocess.CalledProcessError(exit_status, ['controlled acquisition'])

                def acquire_process(
                    command: list[str],
                    *,
                    receipt_kind: str,
                    process_failure: subprocess.CalledProcessError,
                    **_options: object,
                ) -> subprocess.CompletedProcess[str]:
                    if command[0] == 'git':
                        return subprocess.CompletedProcess(command, 0, stdout='fixture-revision\n')

                    self.assertEqual('bash', command[0])
                    self.assertEqual(str(self.root / 'make/bootstrap/acquisition/tools/acquire.sh'), command[1])
                    receipt_path = Path(command[command.index('--retired-receipt') + 1])

                    self.assertEqual('logs', receipt_path.parent.name)

                    if receipt_kind == 'exact':
                        receipt_path.write_bytes(b'retired\n')
                    elif receipt_kind == 'malformed':
                        receipt_path.write_bytes(b'retired\n'
                            b'extra')
                    elif receipt_kind == 'symlink':
                        target = self.root / 'counterfeit-receipt'

                        target.write_bytes(b'retired\n')
                        receipt_path.symlink_to(target)

                    raise process_failure

                with patch.object(
                    build.subprocess,
                    'run',
                    side_effect=partial(
                        acquire_process,
                        receipt_kind=receipt_kind,
                        process_failure=process_failure,
                    ),
                ):
                    with self.assertRaises(subprocess.CalledProcessError) as observed:
                        self.builder.acquire('provider')

                self.assertIs(process_failure, observed.exception)
                (retained,) = set((self.root / 'tmp').glob('*_acquire*')) - previous_runs

                self.assertEqual(receipt_kind == 'exact', retained.name.endswith('.failed'))
                self.assertEqual(self.checksum, build.digest(retained / 'inputs/pyproject.toml'))

                if receipt_kind == 'exact':
                    self.assertEqual(exit_status, read_record(retained / 'result.json')['exit_status'])
                else:
                    self.assertTrue(retained.name.endswith('.in-progress'))
                    self.assertFalse((retained / 'result.json').exists())

    def test_fifo_retirement_receipt_is_refused_without_blocking(self) -> None:
        receipt_path = self.root / 'retired.fifo'

        build.os.mkfifo(receipt_path)

        subprocess.run(
            [
                sys.executable,
                '-B',
                '-c',
                'from pathlib import Path; import sys; from make.build import _acquisition_retired; '
                'assert _acquisition_retired(Path(sys.argv[1])) is False',
                str(receipt_path),
            ],
            cwd=Path(build.__file__).resolve().parents[1],
            check=True,
            timeout=3,
        )

    def test_retired_acquisition_keeps_process_and_publication_failures(self) -> None:
        self.builder.wheelhouse_tool = build.Build.wheelhouse_tool.__get__(self.builder)
        self.builder.run = build.Build.run.__get__(self.builder)
        self.builder.proxy = 'none'
        self.builder.environment = {}
        process_failure = subprocess.CalledProcessError(23, ['controlled acquisition'])
        publication_failure = OSError('fixture terminal publication failed')

        def acquire_process(command: list[str], **_options: object) -> subprocess.CompletedProcess[str]:
            if command[0] == 'git':
                return subprocess.CompletedProcess(command, 0, stdout='fixture-revision\n')

            Path(command[command.index('--retired-receipt') + 1]).write_bytes(b'retired\n')
            raise process_failure

        with patch.object(build.subprocess, 'run', side_effect=acquire_process):
            with patch.object(build, 'complete_run', side_effect=publication_failure):
                with self.assertRaises(BaseExceptionGroup) as observed:
                    self.builder.acquire('provider')

        self.assertEqual((process_failure, publication_failure), observed.exception.exceptions)
        (retained,) = (self.root / 'tmp').glob('*_acquire.in-progress')

        self.assertFalse((retained / 'result.json').exists())

    def test_prepare_does_not_reuse_an_earlier_workers_retirement_receipt(self) -> None:
        self.builder.wheelhouse_tool = build.Build.wheelhouse_tool.__get__(self.builder)
        self.builder.run = build.Build.run.__get__(self.builder)
        self.builder.proxy = 'none'
        self.builder.environment = {}

        self.project.write_text(
            '[project]\n'
            'dependencies=[]\n'
            '[tool.wheelhouse.sources]\n'
            'first={wheel="https://example.invalid/first.whl",sha256="first"}\n'
            'second={wheel="https://example.invalid/second.whl",sha256="second"}\n'
        )

        receipts: list[Path] = []
        process_failure = subprocess.CalledProcessError(23, ['second acquisition'])

        def acquire_process(command: list[str], **_options: object) -> subprocess.CompletedProcess[str]:
            if command[0] == 'git':
                return subprocess.CompletedProcess(command, 0, stdout='fixture-revision\n')

            receipt_path = Path(command[command.index('--retired-receipt') + 1])

            receipts.append(receipt_path)

            if len(receipts) == 1:
                receipt_path.write_bytes(b'retired\n')

                return subprocess.CompletedProcess(command, 0, stdout='{}')

            raise process_failure

        with patch.object(build.subprocess, 'run', side_effect=acquire_process):
            with self.assertRaises(subprocess.CalledProcessError) as observed:
                self.builder.prepare('provider')

        self.assertIs(process_failure, observed.exception)
        self.assertEqual(2, len(receipts))
        self.assertNotEqual(*receipts)
        self.assertEqual(b'retired\n', receipts[0].read_bytes())
        self.assertFalse(receipts[1].exists())
        (retained,) = (self.root / 'tmp').glob('*_prepare.in-progress')

        self.assertFalse((retained / 'result.json').exists())

    def test_child_output_stays_with_the_operation_in_a_private_log(self):
        self.builder.environment = {}

        with self.builder.operation('prepare', 'provider') as run:
            build.Build.run(
                self.builder,
                [
                    sys.executable,
                    '-B',
                    '-c',
                    'import sys; print("child stdout"); print("child stderr", file=sys.stderr)',
                ],
            )

            write_record(run / 'result.json', {'prepared': []})

        log = run.with_name(run.name.removesuffix('.in-progress')) / 'logs/operation.log'

        self.assertEqual(set(log.read_text().splitlines()), {'child stdout', 'child stderr'})
        self.assertEqual(log.stat().st_mode & 0o777, 0o600)

    def test_prepare_records_the_exact_wheelhouse_result_and_declared_hash(self):
        self.project.write_text(
            '[project]\n'
            'dependencies=[]\n'
            '[tool.wheelhouse.sources]\n'
            'fixture={wheel="https://example.invalid/fixture.whl",sha256="declared-hash"}\n'
        )

        self.builder.wheelhouse_tool.return_value = (
            '{"artifacts":["fixture.whl"],"path":"/pool/fixture.whl","downloaded":[]}'
        )

        self.builder.prepare('provider')
        (run,) = (self.root / 'tmp').glob('*_prepare')
        result = read_record(run / 'result.json')

        self.assertEqual(str(self.builder.pool), read_record(run / 'inputs/request.json')['wheelhouse'])

        self.assertEqual(
            result['prepared'],
            [
                {
                    'package': 'fixture',
                    'sha256': 'declared-hash',
                    'result': {'artifacts': ['fixture.whl'], 'path': '/pool/fixture.whl', 'downloaded': []},
                }
            ],
        )

        self.assertFalse((self.root / 'tmp/prepare').exists())

    def test_busy_checkout_refuses_build_before_creating_a_run(self):
        with checkout_image_lease(self.root, exclusive=False):
            with self.assertRaises(RuntimeError):
                self.builder.build('provider')

        self.assertFalse((self.root / 'tmp').exists())
        self.builder.bake.assert_not_called()

    def test_lock_publication_identifies_captured_producer_declaration(self):
        self.builder.prepare_lock_image = Mock(return_value='resolver-image')

        def resolve(image, stage, *arguments, **options):
            self.project.write_text('declaration changed during resolution\n')
            (options['scratch'] / 'pylock.toml').write_text('{"wheelhouse-lock": 1}')

        self.builder.wheelhouse_tool.side_effect = resolve

        self.builder.lock('provider')
        published = json.loads(self.lock.read_text())

        self.assertEqual(published['project-sha256'], self.checksum)
        self.assertEqual(published['wheelhouse-lock'], 1)
        (run,) = (self.root / 'tmp').glob('*_lock')

        self.assertEqual(read_record(run / 'result.json')['sha256'], build.digest(self.lock))
        self.assertEqual(read_record(run / 'result.json')['project_sha256'], self.checksum)

        with self.assertRaisesRegex(ValueError, 'current pyproject.toml'):
            self.builder.acquire('provider')

    def test_build_records_original_plan_output_under_exclusive_publication_lease(self):
        pool = self.root / 'pool'

        pool.mkdir()
        (pool / 'fixture.whl').write_bytes(b'locked wheel')

        artifact = {
            'source_path': '/pool/fixture.whl',
            'filename': 'fixture.whl',
            'sha256': build.digest(pool / 'fixture.whl'),
        }

        builder = self.builder
        (builder.pool, builder.docker) = (pool, ['docker'])
        builder.bake = Mock(return_value={'args': {'PYTHON_BASE': 'base'}, 'tags': ['provider:original']})

        def wheelhouse(_image, _stage, *_arguments, **options):
            if 'scratch' in options:
                (options['scratch'] / 'install.txt').write_text('locked installation')

            return json.dumps({'artifact_entries': [artifact]})

        def external(command, **_options):
            if command[0] == 'git':
                return subprocess.CompletedProcess(command, 0, stdout='revision\n')

            with self.assertRaises(RuntimeError):
                with checkout_image_lease(self.root, exclusive=False):
                    self.fail('Publication must exclude another build or deployment')

            if 'buildx' in command:
                captured = read_record(Path(command[command.index('-f') + 1]))

                self.assertEqual(captured['target']['provider']['tags'], ['provider:original'])
                metadata = Path(command[command.index('--metadata-file') + 1])

                metadata.write_text('{"provider":{"containerimage.digest":"sha256:build-result"}}')
                builder.bake.return_value = {'tags': ['provider:changed-after-admission']}

                return subprocess.CompletedProcess(command, 0)

            self.assertEqual(command, ['docker', 'image', 'inspect', 'sha256:build-result'])

            return subprocess.CompletedProcess(command, 0, stdout='[{"Id":"sha256:build-result"}]')

        builder.wheelhouse_tool = Mock(side_effect=wheelhouse)
        builder.run = Mock(side_effect=external)

        builder.build('provider')
        builder.bake.assert_called_once_with('provider')
        (run,) = list((self.root / 'tmp').glob('*_build'))

        self.assertEqual(
            read_record(run / 'images.json')['images'],
            [{'tag': 'provider:original', 'id': 'sha256:build-result'}]
        )

    def test_lock_receipt_keeps_this_publication_when_a_later_writer_replaces_it(self):
        self.builder.prepare_lock_image = Mock(return_value='resolver-image')

        self.builder.wheelhouse_tool.side_effect = lambda _image, _stage, *_arguments, **options: (
            options['scratch'] / 'pylock.toml'
        ).write_text('{"wheelhouse-lock":1}')

        replace = build.os.replace
        published = []

        def later_writer(source, destination):
            replace(source, destination)

            if destination == self.lock:
                published.append(build.digest(self.lock))
                self.lock.write_text('a later owner published another lock\n')

        with patch.object(build.os, 'replace', side_effect=later_writer):
            self.builder.lock('provider')

        (run,) = (self.root / 'tmp').glob('*_lock')

        self.assertEqual(read_record(run / 'result.json')['sha256'], published[0])
        self.assertNotEqual(published[0], build.digest(self.lock))
