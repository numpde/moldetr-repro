"""Small native batch witnesses reporting ownership without loading a model."""

import asyncio
import json
import logging
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from nmr_diagnostics import DiagnosticError, snapshot
from provider_core.batch_call import BatchCall, BatchPolicy
from provider_core.execution_setup import ExecutionSettings
from provider_core.scientific import Contribution, operation
from wire import ModelFailure, PredictionBatch, PredictionBatchResult


class ReportingBatch(Contribution):
    def __init__(self, *, startup):
        super().__init__()
        self.witness = Path(startup['witness'])

    @operation()
    def calculate(self, *, batch: PredictionBatch) -> PredictionBatchResult:
        with self.witness.open('a') as stream:
            stream.write(
                json.dumps(
                    {
                        'order': [
                            request.noise_seed
                            for request in batch.requests
                        ],
                        'logging_level': logging.getLogger().getEffectiveLevel(),
                    }
                )
                + '\n'
            )

        try:
            raise OSError('BATCH-NATIVE-EXTERNAL-CANARY')
        except OSError as cause:
            try:
                raise DiagnosticError(t'Batch fixture refused the supplied entries') from cause
            except DiagnosticError as failure:
                diagnostic = snapshot(failure)

        return PredictionBatchResult([ModelFailure(diagnostic) for _request in batch.requests])


def construct(*, startup):
    return ReportingBatch(startup=startup)


async def start_reporting_batch(test, load_reporting):
    root = Path(test.enterContext(TemporaryDirectory(prefix='moldetr-reporting-')))
    (endpoint, scratch, status) = ((root / name) for name in ('endpoint', 'scratch', 'status'))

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
            'reporting-batch',
            '--socket',
            str(socket),
            '--scratch',
            str(scratch),
            '--status-directory',
            str(status),
            '--owner-session-lifetime',
            '--startup-seconds',
            '5',
            '--terminate-seconds',
            '.2',
            '--kill-seconds',
            '1',
            '--cleanup-seconds',
            '1',
            '--',
            sys.executable,
            '-B',
            '-m',
            'provider_core.process_worker',
        ],
        stdin=subprocess.DEVNULL,
    )

    async def retire_runner():
        if runner.poll() is None:
            runner.terminate()

        await asyncio.to_thread(runner.wait, timeout=5)

    test.addAsyncCleanup(retire_runner)

    async with asyncio.timeout(5):
        while not socket.exists():
            test.assertIsNone(runner.poll())
            await asyncio.sleep(0.01)

    settings = ExecutionSettings(
        {
            'backend': 'process',
            'host': {
                'input_bytes': 8192,
                'result_bytes': 8192,
                'state_values': 1,
                'progress_records': 1,
                'initialization_seconds': 5,
                'retirement_seconds': 5,
            },
            'operation_policy': {
                'queue_stop_request_seconds': 5,
                'execution_stop_request_seconds': 5,
                'cleanup_overdue_flag_seconds': 5,
                'reject_encoded_input_over_bytes': 8192,
                'reject_encoded_result_over_bytes': 8192,
            },
            'resource_requirement': [],
        }
    )

    witness = root / 'batch.jsonl'

    call = settings.open_process_call(
        runner={
            'socket': str(socket),
            'lease_file': str(lease),
            'role': 'reporting-batch',
            'startup_seconds': 5,
            'retirement_seconds': 3,
        },
        contribution_type=ReportingBatch,
        constructor=construct,
        startup={'witness': str(witness)},
        method=ReportingBatch.calculate,
        load_reporting=load_reporting,
    )

    await test.enterAsyncContext(call)

    batches = BatchCall.from_dataclass(
        call=call,
        policy=BatchPolicy(
            maximum_entries=2,
            collection_seconds=0.1,
            maximum_queued_input_bytes=4096,
            maximum_entry_input_bytes=2048,
        ),
    )

    return (witness, call, batches)
