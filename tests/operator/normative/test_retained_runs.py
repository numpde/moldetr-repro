"""Completed build outputs inform menus; retained dependencies survive cleanup."""

from datetime import UTC, datetime, timedelta
from pathlib import Path
import shutil
import shlex
import subprocess
import tempfile
import unittest
from unittest.mock import patch


from work import clean_runs, install_timer, read_record, recent_profiles, retained_run, timer_units, write_record


class RetainedRunTests(unittest.TestCase):
    def setUp(self):
        temporary = self.enterContext(tempfile.TemporaryDirectory())
        self.root = Path(temporary)
        self.now = datetime(2026, 12, 2, tzinfo=UTC)
        clock = self.enterContext(patch('work.datetime', wraps=datetime))
        clock.now.side_effect = lambda _zone: self.now

    def publish(self, profile='provider', dependencies=()):
        request = {'profile': profile, 'engine': 'unix:///fixture.sock', 'dependencies': list(dependencies)}
        with retained_run(self.root, 'build', request, 'images.json') as run:
            (run / 'inputs/payload').write_text('captured build input')
            (run / 'logs/build.log').write_text('build output')
            write_record(run / 'images.json', {'images': [{'tag': profile, 'id': 'sha256:fixture'}]})
        self.now += timedelta(seconds=1)
        return run.with_name(run.name.removesuffix('.in-progress'))

    def test_date_ordered_successes_supply_actual_output_suggestions(self):
        first = self.publish()
        second = self.publish('worker-cpu')
        self.assertRegex(first.name, r'^20261202-000000-000000_build$')
        self.assertLess(first.name, second.name)
        self.assertEqual(read_record(second / 'images.json')['outcome'], 'success')
        self.assertEqual(recent_profiles(self.root), ['worker-cpu', 'provider'])

    def test_lost_client_keeps_inputs_unpublished_and_protected(self):
        selected = self.publish()
        with self.assertRaisesRegex(RuntimeError, 'lost engine client'):
            with retained_run(self.root, 'build', {'profile': 'worker-cpu', 'engine': 'unix:///fixture.sock', 'dependencies': []}, 'images.json') as unfinished:
                (unfinished / 'inputs/payload').write_text('engine may still read this')
                raise RuntimeError('lost engine client')
        clean_runs(self.root, now=self.now + timedelta(days=100))
        self.assertTrue(unfinished.exists())
        self.assertTrue(selected.exists())
        self.assertEqual(recent_profiles(self.root), ['provider'])

    def test_completion_order_controls_suggestions_and_selected_run_protection(self):
        request = {'profile': 'provider', 'engine': 'unix:///fixture.sock', 'dependencies': []}
        with retained_run(self.root, 'build', request, 'images.json') as slow:
            self.now += timedelta(seconds=1)
            fast = self.publish()
            worker = self.publish('worker-cpu')
            write_record(slow / 'images.json', {'images': [{'tag': 'provider', 'id': 'sha256:slow'}]})
        slow = slow.with_name(slow.name.removesuffix('.in-progress'))
        self.assertLess(slow.name, fast.name)
        self.assertEqual(recent_profiles(self.root), ['provider', 'worker-cpu'])
        clean_runs(self.root, now=self.now + timedelta(days=31))
        self.assertTrue(slow.exists())
        self.assertTrue(worker.exists())
        self.assertFalse(fast.exists())


    def test_obsolete_payload_expires_then_whole_run_is_removed(self):
        old = self.publish()
        self.now += timedelta(days=8)
        current = self.publish()
        self.assertFalse((old / 'inputs/payload').exists())
        self.assertTrue((old / 'inputs/request.json').exists())
        self.assertTrue((old / 'logs/build.log').exists())
        legacy = self.root / 'tmp/older-layout'
        legacy.mkdir()
        clean_runs(self.root, now=self.now + timedelta(days=31))
        self.assertFalse(old.exists())
        self.assertTrue(current.exists())
        self.assertTrue(legacy.exists())

    def test_selected_output_protects_dependencies_transitively(self):
        first = self.publish()
        self.now += timedelta(days=20)
        second = self.publish(dependencies=[first.name])
        self.now += timedelta(days=20)
        third = self.publish(dependencies=[second.name])
        clean_runs(self.root, now=self.now + timedelta(days=100))
        for run in (first, second, third):
            self.assertTrue((run / 'inputs/payload').exists())

    def test_linked_inputs_block_cleanup_without_touching_external_data(self):
        old = self.publish()
        current = self.publish()
        external = self.root / 'external-inputs'
        (current / 'inputs').rename(external)
        (current / 'inputs').symlink_to(external, target_is_directory=True)
        with self.assertRaisesRegex(ValueError, 'real operator-owned directory'):
            clean_runs(self.root, now=self.now + timedelta(days=40))
        self.assertTrue(old.exists())
        self.assertEqual((external / 'payload').read_text(), 'captured build input')

    def test_missing_dependency_blocks_the_entire_sweep(self):
        old = self.publish()
        current = self.publish()
        path = current / 'inputs/request.json'
        write_record(path, read_record(path) | {'dependencies': ['missing-run']})
        with self.assertRaisesRegex(ValueError, 'requires missing run'):
            clean_runs(self.root, now=self.now + timedelta(days=40))
        self.assertTrue(old.exists())

    def test_profile_prompt_uses_success_recency_with_static_allowed_choices(self):
        self.publish('worker-cpu')
        self.publish('not-an-allowed-profile')
        make = self.root / 'make'
        make.mkdir()
        source = Path(__file__).resolve().parents[3] / 'make'
        for name in ('operator.sh', 'work.py'):
            shutil.copyfile(source / name, make / name)
        result = subprocess.run(
            ['script', '--quiet', '--return', '--command',
             shlex.join(['bash', '-eu', '-c', 'source "$1"; choose PROFILE "provider worker-cpu worker-cuda" > "$2"', 'bash', str(make / 'operator.sh'), str(self.root / 'selected')]), '/dev/null'],
            input='1\n', text=True, capture_output=True,
            env={'PATH': '/usr/bin:/bin', 'REPRO_EXPLICIT_INPUTS': ''}, timeout=10,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual((self.root / 'selected').read_text().strip(), 'worker-cpu')
        self.assertNotIn('not-an-allowed-profile', result.stdout)

    def test_daily_timer_uses_this_checkout_and_preserves_other_definitions(self):
        with patch('work.Path.home', return_value=self.root), patch('work.subprocess.run') as execute:
            install_timer(self.root)
            install_timer(self.root)
        units = self.root / '.config/systemd/user'
        timer = next(units.glob('*.timer'))
        self.assertIn('OnCalendar=daily\nPersistent=true', timer.read_text())
        service = next(units.glob('*.service'))
        self.assertIn(str(self.root / 'make/work.py'), service.read_text())
        self.assertEqual(execute.call_args_list[-1].args[0], ['systemctl', '--user', 'enable', '--now', timer.name])
        service.write_text('operator-owned replacement')
        with patch('work.Path.home', return_value=self.root), patch('work.subprocess.run') as execute:
            with self.assertRaises(FileExistsError):
                install_timer(self.root)
        execute.assert_not_called()
        self.assertEqual(service.read_text(), 'operator-owned replacement')

    def test_other_writers_cannot_replace_trusted_run_directories(self):
        self.publish()
        (self.root / 'tmp').chmod(0o777)
        with self.assertRaisesRegex(ValueError, 'only the operator'):
            clean_runs(self.root)

    def test_timer_arguments_preserve_literal_systemd_special_characters(self):
        unusual = self.root / 'repo $literal%"\\path'
        service = next(value for name, value in timer_units(unusual).items() if name.endswith('.service'))
        self.assertIn('$$literal%%\\"\\\\path', service)
