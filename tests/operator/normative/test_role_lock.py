"""Bind each actual image environment to its one authored package project."""

from pathlib import Path
import re
import tomllib
from unittest import TestCase


class DeclaredEnvironmentTests(TestCase):
    def test_actual_environments_use_one_complete_lock_and_shared_recipe(self):
        repository_root = Path(__file__).resolve().parents[3]
        declaration = (repository_root / 'compose/images.yaml').read_text()
        environment_references = re.findall(r'project: \.\./(builds/[^\s]+/pyproject\.toml)', declaration)

        self.assertTrue(environment_references)

        for project_relative_path in environment_references:
            with self.subTest(environment=project_relative_path):
                project_path = repository_root / project_relative_path
                package_intent = tomllib.loads(project_path.read_text())

                self.assertTrue(package_intent['project']['dependencies'])
                self.assertIn('lock: ../' + str(Path(project_relative_path).with_name('wheelhouse.lock')), declaration)
                self.assertFalse(project_path.with_name('pylock.toml').exists())

        self.assertIn('${HUB_RELEASE_ROOT:?Run through make}/images/python.Dockerfile', declaration)
        self.assertNotIn('service: lock', declaration)

    def test_cuda_uses_the_current_runtime_contract_and_public_sources(self):
        repository_root = Path(__file__).resolve().parents[3]
        cpu = tomllib.loads((repository_root / 'builds/worker-cpu/pyproject.toml').read_text())
        cuda = tomllib.loads((repository_root / 'builds/worker-cuda/pyproject.toml').read_text())

        self.assertEqual(cpu['project']['requires-python'], cuda['project']['requires-python'])

        for source in cuda['tool']['wheelhouse']['sources'].values():
            if isinstance(source, dict):
                self.assertNotIn('path', source)

        for package in ('provider-core', 'nmr-input'):
            cpu_dependencies = [
                item
                for item in cpu['project']['dependencies']
                if item.split('[')[0].startswith(package + '==') or item.startswith(package + '[')
            ]

            cuda_dependencies = [
                item
                for item in cuda['project']['dependencies']
                if item.split('[')[0].startswith(package + '==') or item.startswith(package + '[')
            ]

            self.assertEqual(bool(cpu_dependencies), bool(cuda_dependencies))

            if cpu_dependencies:
                self.assertEqual(cpu_dependencies[0].split('==')[1], cuda_dependencies[0].split('==')[1])
