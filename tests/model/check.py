"""Qualify prepared release weights against published S10 results and the SDK.

Run through make test/model. The CPU image supplies the actual binding and model;
only public reference data and this test are mounted from the checkout. Missing
checkpoints are failures, so a green result always includes real inference.
"""

import asyncio
from dataclasses import asdict
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
import unittest

import numpy as np
import torch
from provider_core.batch_call import BatchCall, BatchPolicy
from provider_core.execution_setup import ExecutionSettings

from binding import Inference, construct
from wire import ModelFailure, PredictionBatch, PredictionRequest, PredictionResult


class RealWorkerTests(unittest.IsolatedAsyncioTestCase):
    async def stop_runner(self, process):
        if process.poll() is None:
            process.terminate()
        try:
            await asyncio.to_thread(process.wait, timeout=15)
        except subprocess.TimeoutExpired:
            process.kill()
            await asyncio.to_thread(process.wait, timeout=5)
            raise

    async def test_release_checkpoint_predictions_batches_and_retirement(self):
        rows = [line.split() for line in Path('/reference/checkpoints.sha256').read_text().splitlines()
                if line.strip() and not line.startswith('#')]
        (source_sha256, _, filename), = rows
        checkpoint = Path('/checkpoints') / filename
        receipt = json.loads(checkpoint.with_name(filename + '.sanitized.json').read_text())
        with checkpoint.open('rb') as stream:
            prepared_sha256 = hashlib.file_digest(stream, 'sha256').hexdigest()
        self.assertEqual(prepared_sha256, receipt['files'][filename])

        with np.load('/reference/roi_S10_example.npz', allow_pickle=False) as archive:
            amplitudes = np.real(archive['spectrum_padded']).tolist()
            axis = archive['ppm_axis_padded']
            calibration = dict(ppm_left=float(axis[0]), ppm_right=float(axis[-1]))
        requests = [PredictionRequest(amplitudes, noise_seed=seed, **calibration) for seed in (0, 17)]
        started = time.monotonic()
        direct = Inference(checkpoint_path=str(checkpoint), device='cpu')
        try:
            direct.initialize(assets=None)
            self.assertEqual({parameter.device.type for parameter in direct.model.parameters()}, {'cpu'})
            self.assertFalse(direct.model.training)
            expected = direct.predict_batch(batch=PredictionBatch(requests)).replies
        finally:
            direct.close()
        direct_seconds = time.monotonic() - started

        reference = json.loads(Path('/reference/figure_predictions.json').read_text())['figures']['example_prediction']['rows']
        self.assertIsInstance(expected[0], PredictionResult)
        self.assertIsInstance(expected[1], PredictionResult)
        self.assertNotEqual(expected[0], expected[1], 'Distinct seeded results make batch routing observable')
        self.assertEqual(len(expected[0].predictions), len(reference))
        for prediction, published in zip(expected[0].predictions, reference, strict=True):
            self.assertEqual(prediction['proton_count'], published['protons'])
            self.assertAlmostEqual(prediction['chemical_shift_ppm'], published['shift_ppm'], delta=.01)
            self.assertAlmostEqual(prediction['coupling_constants_hz'][0], published['max_j_hz'], delta=.05)
            self.assertAlmostEqual(prediction['linewidth_hz'], published['linewidth_hz'], delta=.05)

        temporary = TemporaryDirectory(prefix='moldetr-model-')
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        endpoint, scratch, status = [root / name for name in ('endpoint', 'scratch', 'status')]
        for directory in (endpoint, scratch, status):
            directory.mkdir(mode=0o700)
        lease = endpoint / '.owner-session.lock'
        lease.touch(mode=0o600)
        socket = endpoint / 'runner.sock'
        runner = subprocess.Popen([
            sys.executable, '-B', '-m', 'provider_core.runner',
            '--role', 'moldetr', '--socket', str(socket), '--scratch', str(scratch),
            '--status-directory', str(status), '--owner-session-lifetime',
            '--startup-seconds', '30', '--terminate-seconds', '10',
            '--kill-seconds', '5', '--cleanup-seconds', '10',
            '--', sys.executable, '-B', '-m', 'provider_core.process_worker',
        ], stdin=subprocess.DEVNULL)
        self.addAsyncCleanup(self.stop_runner, runner)
        async with asyncio.timeout(30):
            while not socket.exists():
                self.assertIsNone(runner.poll(), 'SDK runner exited before opening its socket')
                await asyncio.sleep(.02)

        settings = ExecutionSettings({
            'backend': 'process',
            'host': dict(input_bytes=2097152, result_bytes=262144, state_values=1,
                         progress_records=1, initialization_seconds=120, retirement_seconds=30),
            'operation_policy': dict(queue_stop_request_seconds=5, execution_stop_request_seconds=120,
                                     execution_stop_grace_seconds=10, cleanup_overdue_flag_seconds=30,
                                     reject_encoded_input_over_bytes=2097152, reject_encoded_result_over_bytes=262144),
            'resource_requirement': [dict(kind='cpu', amount=2, unit='thread', selector='generic', exclusive=False)],
        })
        call = settings.open_process_call(
            runner=dict(role='moldetr', socket=str(socket), lease_file=str(lease), startup_seconds=30, retirement_seconds=30),
            contribution_type=Inference, constructor=construct,
            startup=dict(checkpoint_path=str(checkpoint), device='cpu'), method=Inference.predict_batch,
        )
        started = time.monotonic()
        async with call:
            session = call.host.session
            operation = session.operation
            cold = await call(scientific_input=PredictionBatch([requests[0]]))
            self.assertEqual(cold.replies, [expected[0]])
            cold_seconds = time.monotonic() - started
            started = time.monotonic()
            policy = BatchPolicy(maximum_entries=3, collection_seconds=.05,
                                 maximum_queued_input_bytes=2097152, maximum_entry_input_bytes=524288)
            async with BatchCall.from_dataclass(call=call, policy=policy) as batches:
                entries = [await batches.prepare(request) for request in (requests[1], PredictionRequest([]), requests[0])]
                try:
                    replies = await asyncio.gather(*(entry.execute(require_execution=lambda: None) for entry in entries))
                finally:
                    await asyncio.gather(*(entry.retire() for entry in entries))
            self.assertEqual(replies[0], expected[1])
            self.assertIsInstance(replies[1], ModelFailure)
            self.assertEqual(replies[1].exception_type, 'ValueError')
            self.assertIn('exactly 6144', replies[1].message)
            self.assertEqual(replies[2], expected[0])
            self.assertIs(call.host.session, session)
            self.assertEqual(session.operation, operation)
            warm_seconds = time.monotonic() - started

        self.assertTrue(call.host.retired)
        self.assertEqual(session.retirement.returncode, 0)
        self.assertTrue(session.retirement.scratch_released)
        self.assertEqual(list(scratch.iterdir()), [])
        await self.stop_runner(runner)
        self.assertEqual(runner.returncode, 0)
        print(json.dumps({
            'python': platform.python_version(), 'torch': torch.__version__,
            'sdk': importlib.metadata.version('provider-core'), 'device': 'cpu',
            'declared_source_sha256': source_sha256, 'prepared_checkpoint_sha256': prepared_sha256,
            'reference': 'roi_S10_example.npz', 'direct_seconds': direct_seconds,
            'sdk_cold_seconds': cold_seconds, 'sdk_warm_batch_seconds': warm_seconds,
            'predictions': expected[0].predictions, 'batch_reply_types': [type(reply).__name__ for reply in replies],
            'retirement': asdict(session.retirement), 'runner_returncode': runner.returncode,
        }), flush=True)


if __name__ == '__main__':
    unittest.main()
