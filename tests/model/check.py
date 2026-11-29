"""Qualify prepared release weights against published S10 results and the SDK.

Run through make test/model. The CPU image supplies the actual binding and model;
Public reference data, this test and the JobInput adapter are mounted from the checkout. Missing
checkpoints are failures, so a green result always includes real inference.
"""

import asyncio
from dataclasses import asdict, replace
import hashlib
import importlib.metadata
import json
import os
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

from provider_core.batch_call import BatchCall, BatchPolicy
from provider_core.execution_setup import ExecutionSettings
from provider_core.hosting import NotAdmitted, Outcome, observe_cleanup
from provider_core.runner_session import RunnerSession
from provider_core.submission import Submission
from provider_core.upload_file import VerifiedUploadFile

from binding import Inference, construct

from wire import (
    InputSelection,
    ModelFailure,
    PredictionBatch,
    PredictionRequest,
    PredictionResult,
)


class RealWorkerTests(unittest.IsolatedAsyncioTestCase):
    async def check_input_workflow(self, settings, runner_config, checkpoint, amplitudes, axis, expected):
        """Keep inspection and preparation in one real SDK analysis, then predict."""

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
                        }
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

                async def inspect(self):
                    return UploadSet(receipt.job_ref, (UploadMember(receipt.upload_ref, 'S10 fixture', receipt.byte_length, receipt.content_hash),))

                async def acquire_file(self, upload_ref, *, directory_fd, retirement_seconds):
                    descriptor = os.open(receipt.name, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600, dir_fd=directory_fd)

                    with os.fdopen(descriptor, 'wb') as stream:
                        stream.write(contents)

                    return receipt

                async def retire(self):
                    pass

            session = RunnerSession.from_config(runner_config)

            async with settings.open_contribution(
                contribution_type=Inference,
                constructor=construct,
                startup=dict(checkpoint_path=str(checkpoint), device='cpu'),
                process_session=session,
            ) as (host, hosted):
                inputs = JobInput(
                    uploads=FixtureAcquisition(),
                    directory=pathlib.Path(directory) / 'acquired',
                    host=host,
                    contribution=hosted,
                    operation_policy=settings.operation_policy,
                    maximum_bytes=1048576,
                    maximum_total_bytes=1048576,
                    retirement_seconds=host.reader_retirement_seconds + 2,
                    file_retirement_seconds=1,
                    expires_at=time.monotonic() + 180,
                )

                await inputs.open()
                analysis = inputs.analysis
                evidence = SelectionEvidence('S10 deposit metadata: 500.13 MHz.', 'Complete published padded S10 ROI.')

                def require_execution():
                    pass

                async def invoke(method, scientific_input, outcome=Outcome.SUCCEEDED):
                    call = hosted.call(method=method)

                    submission = Submission.from_call(
                        analysis_executor=analysis,
                        call_binding=call,
                        scientific_input=scientific_input,
                        states={},
                        reservation_ref=analysis.reservation(allocation=hosted.allocation),
                        operation_policy=settings.operation_policy,
                    )

                    operation = submission.submit()

                    self.assertNotIsInstance(operation, NotAdmitted)

                    async with asyncio.timeout(120):
                        observation = await submission.wait()

                    self.assertIs(observation.outcome, outcome, observation.failures)

                    if outcome is Outcome.SUCCEEDED:
                        try:
                            return call.result_codec.decode(payload=await operation.read_result(observation.result))
                        finally:
                            cleanup = await observe_cleanup(operation.release_result(observation.result))

                            self.assertTrue(cleanup.settled)
                            self.assertEqual(cleanup.failures, ())

                try:
                    inspected = await inputs.inspect_source('upload:s10', require_execution=require_execution)
                    (representation,) = inspected.representations

                    selection = InputSelection(
                        representation.id,
                        'as_stored',
                        float(axis[0]),
                        float(axis[-1]),
                        500.13,
                        'as_stored',
                        0
                    )

                    with self.assertRaises(ToolRejected):
                        await inputs.prepare_input(replace(selection, frequency_mhz=0.), evidence=evidence, require_execution=require_execution)

                    prepared = await inputs.prepare_input(selection, evidence=evidence, require_execution=require_execution)

                    self.assertEqual(prepared.provenance['selection_evidence'], asdict(evidence))

                    self.assertEqual(prepared.prediction_input.amplitudes, amplitudes)
                    self.assertEqual(prepared.provenance['sources'][0]['sha256'], receipt.content_hash)
                    predicted = await invoke(Inference.predict_batch, PredictionBatch([prepared.prediction_input]))
                    (prediction_result,) = predicted.replies

                    self.assertIsInstance(prediction_result, PredictionResult)

                    self.assertEqual(
                        [p['proton_count'] for p in prediction_result.predictions],
                        [p['proton_count'] for p in expected.predictions]
                    )

                    for (actual, reference) in zip(prediction_result.predictions, expected.predictions, strict=True):
                        self.assertAlmostEqual(actual['chemical_shift_ppm'], reference['chemical_shift_ppm'])

                        self.assertAlmostEqual(
                            actual['chemical_shift_hz'],
                            reference['chemical_shift_hz'] * 5.12 / prepared.prediction_input.points_per_hz
                        )
                finally:
                    await inputs.retire()
                    self.assertFalse(inputs.workspace.directory.exists())

            self.assertEqual(session.retirement.returncode, 0)
            self.assertTrue(session.retirement.scratch_released)
            self.assertTrue(source.exists(), 'Worker retirement must not delete provider-owned Uploads')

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
            line.split() for line in pathlib.Path('/reference/checkpoints.sha256').read_text().splitlines()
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
        direct = Inference(checkpoint_path=str(checkpoint), device='cpu')

        try:
            direct.initialize(assets=None)
            self.assertEqual({parameter.device.type for parameter in direct.model.parameters()}, {'cpu'})
            self.assertFalse(direct.model.training)
            expected = direct.predict_batch(batch=PredictionBatch(requests)).replies
        finally:
            direct.close()

        direct_seconds = time.monotonic() - started

        reference = json.loads(pathlib.Path('/reference/figure_predictions.json').read_text())['figures']['example_prediction']['rows']

        self.assertIsInstance(expected[0], PredictionResult)
        self.assertIsInstance(expected[1], PredictionResult)
        self.assertNotEqual(expected[0], expected[1], 'Distinct seeded results make batch routing observable')
        self.assertEqual(len(expected[0].predictions), len(reference))

        for (prediction, published) in zip(expected[0].predictions, reference, strict=True):
            self.assertEqual(prediction['proton_count'], published['protons'])
            self.assertAlmostEqual(prediction['chemical_shift_ppm'], published['shift_ppm'], delta=.01)
            self.assertAlmostEqual(prediction['coupling_constants_hz'][0], published['max_j_hz'], delta=.05)
            self.assertAlmostEqual(prediction['linewidth_hz'], published['linewidth_hz'], delta=.05)

        temporary = TemporaryDirectory(prefix='moldetr-model-')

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
                'moldetr',
                '--socket',
                str(socket),
                '--scratch',
                str(scratch),
                '--status-directory',
                str(status),
                '--owner-session-lifetime',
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
            stdin=subprocess.DEVNULL
        )

        self.addAsyncCleanup(self.stop_runner, runner)

        async with asyncio.timeout(30):
            while not socket.exists():
                self.assertIsNone(runner.poll(), 'SDK runner exited before opening its socket')
                await asyncio.sleep(.02)

        settings = ExecutionSettings(
            {
                'backend': 'process',
                'host': dict(
                    input_bytes=2097152,
                    result_bytes=262144,
                    state_values=1,
                    progress_records=1,
                    initialization_seconds=120,
                    retirement_seconds=30
                ),
                'operation_policy': dict(
                    queue_stop_request_seconds=5,
                    execution_stop_request_seconds=120,
                    execution_stop_grace_seconds=10,
                    cleanup_overdue_flag_seconds=30,
                    reject_encoded_input_over_bytes=2097152,
                    reject_encoded_result_over_bytes=262144
                ),
                'resource_requirement': [dict(kind='cpu', amount=2, unit='thread', selector='generic', exclusive=False)],
            }
        )

        runner_config = dict(role='moldetr', socket=str(socket), lease_file=str(lease), startup_seconds=30, retirement_seconds=30)

        await self.check_input_workflow(settings, runner_config, checkpoint, amplitudes, axis, expected[0])

        call = settings.open_process_call(
            runner=runner_config,
            contribution_type=Inference,
            constructor=construct,
            startup=dict(checkpoint_path=str(checkpoint), device='cpu'),
            method=Inference.predict_batch,
        )

        started = time.monotonic()

        async with call:
            session = call.host.session
            operation = session.operation
            cold = await call(scientific_input=PredictionBatch([requests[0]]))

            self.assertEqual(cold.replies, [expected[0]])
            cold_seconds = time.monotonic() - started
            started = time.monotonic()

            policy = BatchPolicy(
                maximum_entries=3,
                collection_seconds=.05,
                maximum_queued_input_bytes=2097152,
                maximum_entry_input_bytes=524288
            )

            async with BatchCall.from_dataclass(call=call, policy=policy) as batches:
                batch_entries = [await batches.prepare(prediction_request) for prediction_request in (requests[1], PredictionRequest([]), requests[0])]

                try:
                    replies = await asyncio.gather(*(entry.execute(require_execution=lambda: None) for entry in batch_entries))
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
                    'device': 'cpu',
                    'declared_source_sha256': source_sha256,
                    'prepared_checkpoint_sha256': prepared_sha256,
                    'reference': 'roi_S10_example.npz',
                    'direct_seconds': direct_seconds,
                    'sdk_cold_seconds': cold_seconds,
                    'sdk_warm_batch_seconds': warm_seconds,
                    'predictions': expected[0].predictions,
                    'batch_reply_types': [type(batch_reply).__name__ for batch_reply in replies],
                    'retirement': asdict(session.retirement),
                    'runner_returncode': runner.returncode,
                }
            ),
            flush=True
        )


if __name__ == '__main__':
    unittest.main()
