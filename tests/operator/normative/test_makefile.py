"""Check the real product front doors against the shipped common fragment."""

from pathlib import Path
import subprocess
from unittest import TestCase


class FrontDoorTests(TestCase):
    def test_help_exposes_shared_workflows_and_real_model_recipe(self):
        repository_root = Path(__file__).resolve().parents[3]

        result = subprocess.run(
            ['make', '-f', str(repository_root / 'Makefile'), 'help'],
            cwd=repository_root,
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
        )

        for command in ('packages/lock', 'packages/stage', 'packages/apply', 'build', 'images/retire', 'test/model'):
            self.assertIn('make ' + command, result.stdout)

    def test_literal_common_front_doors_have_no_model_runtime_controller(self):
        repository_root = Path(__file__).resolve().parents[3]
        makefile = (repository_root / 'Makefile').read_text()

        self.assertIn('include $(REPOSITORY_ROOT)/make/bootstrap/acquisition/tools/provider.mk', makefile)

        for displaced_owner in ('make.build', 'make.runtime', 'make.image_inputs', 'ASSUME_GPU', 'override PROFILES'):
            self.assertNotIn(displaced_owner, makefile)

        self.assertIn('weights.sh" --operation', makefile)
