"""Qualify prepared release weights against published S10 results and the SDK.

Run through make test/model. The selected image supplies the actual binding and model;
Public reference data, this test and the JobInput adapter are mounted from the checkout. Missing
checkpoints are failures, so a green result always includes real inference.
"""

import argparse
import asyncio
from dataclasses import asdict, replace
import hashlib
import importlib.metadata
import json
import math
import pathlib
import platform
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
import unittest

import numpy as np
import torch
from provider_core.conversation import ToolRejected
from nmr_diagnostics import render
from provider_core.validation.upstream.nmr.v1.upload_response import UploadMember, UploadSet
from job_input import JobInput, SelectionEvidence
from input_check import NativeInputExpiryTests
from job_input_fixtures import acknowledged_job
from provider_core.diagnostic_reporting import ReportingSettings

from provider_core.batch_call import BatchCall, BatchPolicy
from provider_core.execution_setup import ExecutionSettings
from provider_core.runner_session import RunnerSession
from provider_core.upload_file import VerifiedUploadFile
from provider_core.uploads import UploadLimits

from binding import Inference, InputReader, construct, construct_input

from wire import (
    CenterWindow,
    ExplicitWindow,
    InputSelection,
    ModelFailure,
    PredictionBatch,
    PredictionRequest,
    PredictionResult,
)


class RealWorkerTests(unittest.IsolatedAsyncioTestCase):
    device: torch.device

    async def check_input_workflow(self, settings, amplitudes, axis):
        """Prepare exact S10 amplitudes in a source-only worker before prediction."""

        with TemporaryDirectory(prefix='moldetr-uploads-') as directory:
            source = pathlib.Path(directory) / 'spectrum.nmrium'

            source.write_text(
                json.dumps(
                    {
                        'version': 21,
                        'data': {
                            'spectra': [
                                {
                                    'id': 'S10',
                                    'info': {'nucleus': '1H', 'dimension': 1, 'isFid': False},
                                    'data': {'x': axis.tolist(), 're': amplitudes},
                                }
                            ]
                        },
                    }
                )
            )

            contents = source.read_bytes()

            receipt = VerifiedUploadFile(
                'job:s10',
                'upload:s10',
                len(contents),
                'sha256:' + hashlib.sha256(contents).hexdigest(),
                source.name
            )

            class FixtureAcquisition:
                job_ref = receipt.job_ref
                observed_membership = None
                limits = UploadLimits(1048576, 1048576, 20, 180)

                async def inspect(self):
                    self.observed_membership = UploadSet(
                        receipt.job_ref,
                        (UploadMember(receipt.upload_ref, 'S10 fixture', receipt.byte_length, receipt.content_hash),),
                    )

                    return self.observed_membership

                async def _acquire_to(self, upload_ref, *, workspace, on_verified):
                    writer = workspace.incoming_file(
                        expected_bytes=receipt.byte_length,
                        expected_hash=receipt.content_hash
                    )

                    await writer.create()
                    await writer.validate()

                    for start in range(0, len(contents), 65536):
                        await writer.write(contents[start : start + 65536])

                    committed = await writer.finish()
                    verified = replace(receipt, name=committed['name'])

                    on_verified(verified)

                    return verified

                async def retire(self):
                    pass

            (runner_config, runner, scratch) = await self.start_runner(role='moldetr-input', source_cache=True)
            session = RunnerSession.from_config(runner_config)

            async with settings.open_contribution(
                contribution_type=InputReader,
                constructor=construct_input,
                startup={},
                process_session=session,
            ) as (host, hosted):
                inputs = JobInput(
                    acknowledged=acknowledged_job(receipt.job_ref),
                    reporting=ReportingSettings(),
                    diagnostic_secrets=(),
                    uploads=FixtureAcquisition(),
                    host=host,
                    contribution=hosted,
                    operation_policy=settings.operation_policy,
                    retirement_seconds=host.reader_retirement_seconds + 2,
                    expires_at=time.monotonic() + 180,
                )

                await inputs.open()
                evidence = SelectionEvidence('S10 deposit metadata: 500.13 MHz.', 'Complete published padded S10 ROI.')

                def require_execution():
                    pass

                try:
                    inspected = await inputs.inspect_source('upload:s10', require_execution=require_execution)
                    (representation,) = inspected.representations

                    selection = InputSelection(
                        representation.id,
                        'as_stored',
                        500.13,
                        ExplicitWindow(float(axis[0]), float(axis[-1]), 'as_stored', 0),
                    )

                    center_ppm = (float(axis[0]) + float(axis[-1])) / 2

                    centered_preparation = await inputs.prepare_input(
                        replace(selection, window=CenterWindow(center_ppm)),
                        evidence=SelectionEvidence(
                            'S10 deposit metadata: 500.13 MHz.',
                            'Use the center of the complete published S10 source range.',
                        ),
                        require_execution=require_execution,
                    )

                    self.assertEqual(6144, len(centered_preparation.prediction_input.amplitudes))
                    self.assertEqual('center', centered_preparation.provenance['window']['request_mode'])
                    self.assertEqual(center_ppm, centered_preparation.provenance['window']['center_ppm'])
                    self.assertEqual(5.12, centered_preparation.provenance['window']['points_per_hz'])

                    self.assertAlmostEqual(
                        center_ppm,
                        (
                            centered_preparation.prediction_input.ppm_left
                            + centered_preparation.prediction_input.ppm_right
                        )
                        / 2,
                    )

                    with self.assertRaises(ToolRejected):
                        await inputs.prepare_input(
                            replace(selection, frequency_mhz=0.0),
                            evidence=evidence,
                            require_execution=require_execution,
                        )

                    prepared = await inputs.prepare_input(
                        selection,
                        evidence=evidence,
                        require_execution=require_execution
                    )

                    self.assertEqual(prepared.provenance['selection_evidence'], asdict(evidence))

                    self.assertEqual(prepared.prediction_input.amplitudes, amplitudes)
                    self.assertEqual(prepared.provenance['sources'][0]['sha256'], receipt.content_hash)
                finally:
                    await inputs.retire()
                    self.assertFalse(inputs.workspace.directory.exists())

            self.assertEqual(session.retirement.returncode, 0)
            self.assertTrue(session.retirement.scratch_released)
            self.assertEqual(list(scratch.iterdir()), [])
            await self.stop_runner(runner)
            self.assertEqual(runner.returncode, 0)
            self.assertTrue(source.exists(), 'Worker retirement must not delete provider-owned Uploads')

            return centered_preparation.prediction_input

    async def start_runner(self, *, role, source_cache):
        temporary = TemporaryDirectory(prefix=role + '-')

        self.addCleanup(temporary.cleanup)
        root = pathlib.Path(temporary.name)
        (endpoint, scratch, status) = [(root / name) for name in ('endpoint', 'scratch', 'status')]

        for directory in (endpoint, scratch, status):
            directory.mkdir(mode=0o700)

        lease = endpoint / '.owner-session.lock'

        lease.touch(mode=0o600)
        socket = endpoint / 'runner.sock'

        runner = subprocess.Popen(
            [
                sys.executable,
                '-B',
                '-m',
                'provider_core.runner',
                '--role',
                role,
                '--socket',
                str(socket),
                '--scratch',
                str(scratch),
                '--status-directory',
                str(status),
                '--owner-session-lifetime',
                *(['--source-cache'] if source_cache else []),
                '--startup-seconds',
                '30',
                '--terminate-seconds',
                '10',
                '--kill-seconds',
                '5',
                '--cleanup-seconds',
                '10',
                '--',
                sys.executable,
                '-B',
                '-m',
                'provider_core.process_worker',
            ],
            stdin=subprocess.DEVNULL,
        )

        self.addAsyncCleanup(self.stop_runner, runner)

        async with asyncio.timeout(30):
            while not socket.exists():
                self.assertIsNone(runner.poll(), 'SDK runner exited before opening its socket')
                await asyncio.sleep(0.02)

        config = dict(role=role, socket=str(socket), lease_file=str(lease), startup_seconds=30, retirement_seconds=30)

        return (config, runner, scratch)

    async def stop_runner(self, runner_process):
        if runner_process.poll() is None:
            runner_process.terminate()

        try:
            await asyncio.to_thread(runner_process.wait, timeout=15)
        except subprocess.TimeoutExpired:
            runner_process.kill()
            await asyncio.to_thread(runner_process.wait, timeout=5)
            raise

    async def test_release_checkpoint_predictions_batches_and_retirement(self):
        rows = [
            line.split()
            for line in pathlib.Path('/reference/checkpoints.sha256').read_text().splitlines()
            if line.strip() and not line.startswith('#')
        ]

        ((source_sha256, _, filename),) = rows
        checkpoint = pathlib.Path('/checkpoints') / filename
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

        if self.device.type == 'cuda':
            self.assertTrue(torch.cuda.is_available(), 'CUDA was requested but is unavailable in the selected worker')

        direct = Inference(checkpoint_path=str(checkpoint), device=str(self.device))

        try:
            direct.initialize(assets=None)
            self.assertEqual({parameter.device for parameter in direct.model.parameters()}, {self.device})
            self.assertFalse(direct.model.training)
            expected = direct.predict_batch(batch=PredictionBatch(requests)).replies
        finally:
            direct.close()

        direct_seconds = time.monotonic() - started

        reference = json.loads(pathlib.Path('/reference/figure_predictions.json').read_text())['figures'][
            'example_prediction'
        ]['rows']

        self.assertIsInstance(expected[0], PredictionResult)
        self.assertIsInstance(expected[1], PredictionResult)
        self.assertNotEqual(expected[0], expected[1], 'Distinct seeded results make batch routing observable')
        self.assertEqual(len(expected[0].predictions), len(reference))

        for (prediction, published) in zip(expected[0].predictions, reference, strict=True):
            self.assertEqual(prediction['proton_count'], published['protons'])
            self.assertAlmostEqual(prediction['chemical_shift_ppm'], published['shift_ppm'], delta=0.01)
            self.assertAlmostEqual(prediction['coupling_constants_hz'][0], published['max_j_hz'], delta=0.05)
            self.assertAlmostEqual(prediction['linewidth_hz'], published['linewidth_hz'], delta=0.05)

        settings = ExecutionSettings(
            {
                'backend': 'process',
                'host': dict(
                    input_bytes=2097152,
                    result_bytes=262144,
                    state_values=1,
                    progress_records=1,
                    initialization_seconds=120,
                    retirement_seconds=30,
                ),
                'operation_policy': dict(
                    queue_stop_request_seconds=5,
                    execution_stop_request_seconds=120,
                    execution_stop_grace_seconds=10,
                    cleanup_overdue_flag_seconds=30,
                    reject_encoded_input_over_bytes=2097152,
                    reject_encoded_result_over_bytes=262144,
                ),
                'resource_requirement': [
                    dict(kind='cpu', amount=2, unit='thread', selector='generic', exclusive=False)
                ],
            }
        )

        centered_request = await self.check_input_workflow(settings, amplitudes, axis)
        (runner_config, runner, scratch) = await self.start_runner(role='moldetr', source_cache=False)

        call = settings.open_process_call(
            runner=runner_config,
            contribution_type=Inference,
            constructor=construct,
            startup=dict(checkpoint_path=str(checkpoint), device=str(self.device)),
            method=Inference.predict_batch,
        )

        started = time.monotonic()

        async with call:
            session = call.host.session
            operation = session.operation
            cold = await call(scientific_input=PredictionBatch([requests[0]]))

            self.assertEqual(cold.replies, [expected[0]])
            cold_seconds = time.monotonic() - started

            centered_batch = await call(scientific_input=PredictionBatch([centered_request]))

            self.assertEqual(1, len(centered_batch.replies))
            self.assertIsInstance(centered_batch.replies[0], PredictionResult)
            self.assertGreater(len(centered_batch.replies[0].predictions), 0)

            for prediction in centered_batch.replies[0].predictions:
                chemical_shift_ppm = prediction['chemical_shift_ppm']

                self.assertIsNotNone(chemical_shift_ppm)
                self.assertTrue(math.isfinite(chemical_shift_ppm))
                self.assertGreaterEqual(chemical_shift_ppm, centered_request.ppm_right)
                self.assertLessEqual(chemical_shift_ppm, centered_request.ppm_left)

            started = time.monotonic()

            policy = BatchPolicy(
                maximum_entries=3,
                collection_seconds=0.05,
                maximum_queued_input_bytes=2097152,
                maximum_entry_input_bytes=524288,
            )

            async with BatchCall.from_dataclass(call=call, policy=policy) as batches:
                batch_entries = [
                    await batches.prepare(prediction_request)
                    for prediction_request in (requests[1], PredictionRequest([]), requests[0])
                ]

                try:
                    replies = await asyncio.gather(
                        *(
                            entry.execute(require_execution=lambda: None)
                            for entry in batch_entries
                        )
                    )
                finally:
                    await asyncio.gather(*(entry.retire() for entry in batch_entries))

            self.assertEqual(replies[0], expected[1])
            self.assertIsInstance(replies[1], ModelFailure)
            self.assertTrue(replies[1].diagnostic.error_type.endswith('ValueError'))
            self.assertNotIn(str(amplitudes), render(replies[1].diagnostic))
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

        print(
            json.dumps(
                {
                    'python': platform.python_version(),
                    'torch': torch.__version__,
                    'sdk': importlib.metadata.version('provider-core'),
                    'device': str(self.device),
                    'declared_source_sha256': source_sha256,
                    'prepared_checkpoint_sha256': prepared_sha256,
                    'reference': 'roi_S10_example.npz',
                    'direct_seconds': direct_seconds,
                    'sdk_cold_seconds': cold_seconds,
                    'sdk_warm_batch_seconds': warm_seconds,
                    'predictions': expected[0].predictions,
                    'batch_reply_types': [
                        type(batch_reply).__name__
                        for batch_reply in replies
                    ],
                    'retirement': asdict(session.retirement),
                    'runner_returncode': runner.returncode,
                }
            ),
            flush=True,
        )


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument('--device', choices=('cpu', 'cuda:0'), required=True)
    (selected, unittest_arguments) = parser.parse_known_args()
    RealWorkerTests.device = torch.device(selected.device)

    unittest.main(argv=[sys.argv[0], *unittest_arguments])
