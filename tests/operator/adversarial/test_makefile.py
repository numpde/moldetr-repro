"""The scientific CUDA target builds without a host hardware exemption."""

from pathlib import Path
from unittest import TestCase


class DeviceAdmissionTests(TestCase):
    def test_image_construction_does_not_claim_gpu_execution(self):
        repository_root = Path(__file__).resolve().parents[3]
        makefile = (repository_root / 'Makefile').read_text()

        self.assertNotIn('ASSUME_GPU', makefile)
        self.assertNotIn('gpu/check', makefile)
        deployment = (repository_root / 'deployments/nmr-dapp32-com/compose.yaml').read_text()

        if 'service: worker-cuda' in deployment:
            self.assertIn('devices:', deployment)
            self.assertIn('capabilities:', deployment)
