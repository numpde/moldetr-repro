"""Pinned tool acquisition invokes the released owner with explicit inputs."""

import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from make import build as build_module


class ArtifactOwnerTests(unittest.TestCase):
    def test_wheelhouse_acquisition_mounts_released_owner_and_own_declaration(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            pool = root / 'pool'
            pool.mkdir()
            (root / 'builds').mkdir()
            payload = b'verified tool fixture'
            checksum = hashlib.sha256(payload).hexdigest()
            pin = {'name': 'versioned-tool.pyz', 'url': 'https://example.invalid/tool.pyz', 'sha256': checksum}
            (root / 'builds/wheelhouse-release.json').write_text(json.dumps(pin))
            (pool / pin['name']).write_bytes(payload)
            builder = build_module.Build.__new__(build_module.Build)
            builder.pool = pool
            builder.bake = Mock(return_value={'args': {'PYTHON_BASE': 'selected-python'}})
            builder.require_image = Mock()
            builder.acquisition_command = Mock(return_value=['owned-acquisition'])
            builder.run = Mock()

            with patch.object(build_module, 'ROOT', root):
                selected = builder.wheelhouse_artifacts(acquire=True)

            self.assertEqual((pool / pin['name'], checksum), selected)
            builder.acquisition_command.assert_called_once_with(
                'selected-python',
                [(pool, '/pool'),
                 (root / 'builds/wheelhouse-release.json', '/wheelhouse-release.json'),
                 (root / 'make/bootstrap/acquisition/acquisition_tool/adapters/public_release.py', '/public_release.py')],
                ['-B', '/public_release.py', '--declaration', '/wheelhouse-release.json', '--pool', '/pool'],
                writable_pool=True,
            )
            builder.run.assert_called_once_with(['owned-acquisition'])
