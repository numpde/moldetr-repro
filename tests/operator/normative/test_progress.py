"""Progress reaches the terminal before completion without contaminating JSON."""

import selectors
import subprocess
import sys
import unittest



class ProgressTests(unittest.TestCase):
    def test_tool_stderr_streams_while_stdout_is_captured(self):
        program = '''
import os
from pathlib import Path
import sys
from make.build import Build
build = Build.__new__(Build)
build.pool = Path('/unused')
build.environment = os.environ.copy()
build.container = lambda *args, **kwargs: [sys.executable, '-u', '-c',
    'import json, sys; print("tool working", file=sys.stderr); sys.stdin.readline(); print(json.dumps(dict(ready=True)))']
sys.stdout.write(build.wheelhouse_tool('unused-image', Path('/unused-stage'), 'check'))
'''

        with subprocess.Popen(
            [sys.executable, '-B', '-c', program],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True
        ) as process:
            try:
                with selectors.DefaultSelector() as ready:
                    ready.register(process.stderr, selectors.EVENT_READ)
                    self.assertTrue(ready.select(timeout=5), 'Progress was hidden until tool completion')

                self.assertEqual(process.stderr.readline(), 'tool working\n')
            finally:
                (stdout, stderr) = process.communicate('\n', timeout=5)

            self.assertEqual(process.returncode, 0, stderr)
            self.assertEqual(stdout, '{"ready": true}\n')
