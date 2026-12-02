"""Checkpoint overlays remain owned until their acquisition finishes."""
import json
import hashlib
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from make import weights
from make.bootstrap.acquisition.tools.work import read_record


class WeightRunTests(unittest.TestCase):
    def test_success_records_the_volume_and_failure_retains_the_exact_overlay(self):
        for failed in (False, True):
            with self.subTest(failed=failed), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                config = {'services': {'download': {'image': 'curl:pinned', 'network_mode': 'none', 'depends_on': {}}},
                          'volumes': {'checkpoints': {'name': 'fixture-checkpoints'}}}
                bake = {'target': {'provider': {'args': {'PYTHON_BASE': 'python:pinned'}}}}
                def launch(arguments, **options):
                    overlay = Path(arguments[arguments.index('--compose') + 1])
                    self.assertEqual(read_record(overlay)['volumes']['checkpoints']['name'], 'fixture-checkpoints')
                    self.assertEqual(overlay.stat().st_mode & 0o777, 0o600)
                    self.assertIsNotNone(options['stdout'])
                    if failed:
                        raise subprocess.CalledProcessError(23, arguments)
                    return subprocess.CompletedProcess(arguments, 0)
                with patch.object(weights, 'ROOT', root), patch.object(weights.subprocess, 'check_output', side_effect=[json.dumps(config), json.dumps(bake), 'a' * 40]), patch.object(weights.subprocess, 'run', side_effect=launch), patch.dict(os.environ, {'IMAGE_NAMESPACE': 'fixture'}), patch('sys.argv', ['weights.py', '--host', 'unix:///fixture.sock', '--proxy', 'none']):
                    if failed:
                        with self.assertRaises(subprocess.CalledProcessError): weights.main()
                    else:
                        weights.main()
                (run,) = (root / 'tmp').iterdir()
                self.assertEqual(run.name.endswith('.in-progress'), failed)
                self.assertTrue((run / 'inputs/worker.json').is_file())
                if not failed:
                    self.assertEqual(read_record(run / 'weights.json')['volume'], 'fixture-checkpoints')
                    self.assertEqual(read_record(run / 'weights.json')['configuration_sha256'], hashlib.sha256((run / 'inputs/worker.json').read_bytes()).hexdigest())
