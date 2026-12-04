"""Actual JobInput fixed expiry through an installed native SDK worker, without Torch."""

import asyncio
import pathlib
import os
import signal
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
import unittest
from unittest.mock import patch
from dataclasses import replace

from nmr_diagnostics import Sensitivity, render
from provider_core.conversation import ToolRejected
from wire import ExplicitWindow, InputSelection
from job_input import SelectionEvidence
from provider_core.hosting import OperationPolicy
from provider_core.process_host import ProcessExecutionHost
from provider_core.runner_session import RunnerSession
from provider_core.upload_workspace import UploadWorkspaceExpired
from provider_core.uploads import UploadInputRejected
from provider_core.validation.upstream.nmr.v1.upload_response import UploadSet
from provider_core.interpreter import ModelWindowExpired
from wire import InspectionRequest

from job_input import JobInput
from job_input_fixtures import AcquiredSources, acknowledged_job
from provider_core.diagnostic_reporting import ReportingSettings
from binding import InputReader


class NativeInputExpiryTests(unittest.IsolatedAsyncioTestCase):
    async def check_expiry(self, *, blocked):
        torch_was_loaded = ('torch' in sys.modules)

        with TemporaryDirectory(prefix='moldetr-expiry-proof-') as temporary:
            root = pathlib.Path(temporary)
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
                    'moldetr-input-proof',
                    '--socket',
                    str(socket),
                    '--scratch',
                    str(scratch),
                    '--status-directory',
                    str(status),
                    '--owner-session-lifetime',
                    '--source-cache',
                    '--startup-seconds',
                    '10',
                    '--terminate-seconds',
                    '.2',
                    '--kill-seconds',
                    '1',
                    '--cleanup-seconds',
                    '1',
                    '--',
                    sys.executable,
                    '-B',
                    str(pathlib.Path(__file__).with_name('input_fixture.py')),
                ],
                stdin=subprocess.DEVNULL,
            )

            host = None
            inputs = None
            pending = None

            try:
                async with asyncio.timeout(10):
                    while not socket.exists():
                        self.assertIsNone(runner.poll())
                        await asyncio.sleep(0.02)

                identity = lease.stat()

                session = RunnerSession(
                    socket,
                    role='moldetr-input-proof',
                    expected_lock_identity=(identity.st_dev, identity.st_ino),
                    startup_seconds=10,
                    retirement_seconds=3,
                )

                host = ProcessExecutionHost(
                    session=session,
                    input_bytes=1048576,
                    result_bytes=1048576,
                    state_values=1,
                    progress_records=1,
                    initialization_seconds=10,
                    retirement_seconds=0.2,
                )

                await host.__aenter__()
                witness = root / 'read-started'

                contribution = await host.start(
                    contribution_type=InputReader,
                    constructor='input_fixture:construct',
                    startup={'block': blocked, 'witness': str(witness)},
                    requirements=frozenset(),
                )

                uploads = AcquiredSources()

                # Policy is supplied once by this caller. SDK owns its expiry timer.
                expires_at = time.monotonic() + 8

                inputs = JobInput(
                    acknowledged=acknowledged_job(uploads.job_ref),
                    reporting=ReportingSettings(),
                    diagnostic_secrets=(),
                    uploads=uploads,
                    host=host,
                    contribution=contribution,
                    operation_policy=OperationPolicy(5, 60, 5, 1048576, 1048576),
                    retirement_seconds=4,
                    expires_at=expires_at,
                )

                await inputs.open()
                pending = asyncio.create_task(inputs.inspect_source('upload:fixture', require_execution=lambda: None))

                if blocked:
                    async with asyncio.timeout(1.5):
                        while not witness.exists():
                            await asyncio.sleep(0.01)

                    child_pid = int(witness.read_text())

                    self.assertTrue(inputs.workspace.directory.exists())
                    pending.cancel()

                    try:
                        await pending
                    except asyncio.CancelledError:
                        pass
                else:
                    inventory = await pending

                    self.assertEqual(len(inventory.representations), 1)
                    child_pid = host.process_id
                    original_analysis = inputs.calls
                    representation = inventory.representations[0]
                    evidence = SelectionEvidence('Explicit 400 MHz fixture.', 'Explicit 3 to 0 ppm fixture.')

                    rejected_selection = InputSelection(
                        representation.id,
                        'as_stored',
                        -9876.0,
                        ExplicitWindow(3.0, 0.0, 'linear', 0)
                    )

                    with self.assertRaises(ToolRejected) as rejected:
                        await inputs.prepare_input(
                            rejected_selection,
                            evidence=evidence,
                            require_execution=lambda: None
                        )

                    self.assertNotIn('-9876', str(rejected.exception))
                    self.assertIsNotNone(rejected.exception.error.origin)
                    self.assertEqual(frozenset({rejected.exception.error.origin}), rejected.exception.input_origins)

                    self.assertEqual(
                        inputs.input_diagnostics[-1].failure_snapshot.occurrence,
                        rejected.exception.error.occurrence
                    )

                    feedback = render(
                        rejected.exception.error,
                        allowed=frozenset({Sensitivity.PUBLIC, Sensitivity.INPUT}),
                        origins=rejected.exception.input_origins,
                    )

                    self.assertIn('frequency_mhz=-9876.0', feedback)

                    valid_selection = InputSelection(
                        representation.id,
                        'as_stored',
                        400.0,
                        ExplicitWindow(3.0, 0.0, 'linear', 0)
                    )

                    prepared = await inputs.prepare_input(
                        valid_selection,
                        evidence=evidence,
                        require_execution=lambda: None
                    )

                    self.assertEqual(len(prepared.prediction_input.amplitudes), 6144)
                    self.assertIs(inputs.calls, original_analysis)

                    with self.assertRaises(ModelWindowExpired):
                        await inputs.inspect_source(
                            'upload:fixture',
                            require_execution=lambda: None,
                            start_not_after=time.monotonic() - 1
                        )

                    await inputs.inspect_source('upload:fixture', require_execution=lambda: None)
                    self.assertEqual(uploads.transfers, 1)
                    files = inputs.workspace.selection({'upload:fixture'})
                    uploads.member = replace(uploads.member, description='Changed observed description')

                    await inputs.workspace.inspect()

                    def require_current_files():
                        inputs.workspace.require_available(selection=files)

                    with self.assertRaises(UploadInputRejected):
                        await inputs.calls.invoke(
                            method=InputReader.inspect_source,
                            scientific_input=InspectionRequest(files, 'upload:fixture'),
                            require_execution=require_current_files,
                        )

                    with self.assertRaises(ToolRejected):
                        await inputs.inspect_source('upload:fixture', require_execution=lambda: None)

                    await inputs.inspect_source('upload:fixture', require_execution=lambda: None)
                    self.assertEqual(uploads.transfers, 2)
                    self.assertIs(inputs.calls, original_analysis)
                    await self.check_failed_grant_reconciliation(inputs, uploads, valid_selection, evidence)

                    print(
                        {
                            'expired_unstarted_call_reused_same_analysis': True,
                            'stale_selection_rejected_before_submit': True,
                            'changed_member_reacquired': True,
                        },
                        flush=True,
                    )

                async with asyncio.timeout_at(expires_at + 1):
                    await inputs.workspace.wait_closed()

                self.assertLess(time.monotonic(), expires_at)
                self.assertFalse(inputs.workspace.directory.exists())
                self.assertTrue(inputs.workspace.receipts)
                original_calls = inputs.calls

                with self.assertRaises(UploadWorkspaceExpired):
                    await inputs.inspect_source('upload:fixture', require_execution=lambda: None)

                self.assertIs(inputs.calls, original_calls)

                if blocked:
                    with self.assertRaises(ProcessLookupError):
                        os.kill(child_pid, 0)

                    self.assertEqual(session.retirement.returncode, -signal.SIGKILL)
                    self.assertTrue(session.retirement.scratch_released)
                    self.assertFalse((root / 'effect').exists())
                    self.assertEqual(list(scratch.iterdir()), [])
                else:
                    self.assertFalse(host.retiring)
                    os.kill(child_pid, 0)

                self.assertEqual('torch' in sys.modules, torch_was_loaded)

                print(
                    {
                        'blocked': blocked,
                        'removed_before_deadline': True,
                        'post_expiry_dispatch_denied': True,
                        'native_returncode': None if session.retirement is None else session.retirement.returncode,
                    },
                    flush=True,
                )
            finally:
                if inputs is not None:
                    unreported = inputs.calls.unreported_failure

                    if blocked:
                        self.assertIsNotNone(unreported)
                        cleanup_failure = OSError('Authored independent workspace cleanup failure')

                        with patch.object(inputs.workspace, 'retire', side_effect=cleanup_failure):
                            with self.assertRaises(BaseExceptionGroup) as joined:
                                await inputs.retire()

                        self.assertIn(cleanup_failure, joined.exception.exceptions)
                        self.assertIn(unreported, joined.exception.exceptions)
                        print({'unreported_call_and_cleanup_both_retained': True}, flush=True)

                    if unreported is not None:
                        with self.assertRaises(type(unreported)) as held:
                            await inputs.retire()

                        self.assertIs(held.exception, unreported)
                    else:
                        await inputs.retire()

                if host is not None:
                    control = host.retire()
                    cleanup = await control.observe(after=None, wait_seconds=0)

                    async with asyncio.timeout(6):
                        while not cleanup.settled:
                            cleanup = await control.observe(after=cleanup.revision, wait_seconds=1)

                    self.assertTrue(cleanup.settled)
                    self.assertEqual(bool(cleanup.failures), blocked)
                    print({"historical_cleanup_failures_retained": len(cleanup.failures)}, flush=True)

                if runner.poll() is None:
                    runner.terminate()

                await asyncio.to_thread(runner.wait, timeout=5)

    async def check_failed_grant_reconciliation(self, inputs, uploads, selection, evidence):
        second = replace(uploads.member, upload_ref='upload:other')
        current = [uploads.member, second]
        original_membership = tuple(current)
        original_acquire = uploads._acquire_to
        refusal = UploadInputRejected('Authored grant refresh changed the source list')

        async def inspect_current():
            uploads.observed_membership = UploadSet(uploads.job_ref, tuple(current))

            return uploads.observed_membership

        async def acquire_current(upload_ref, **kwargs):
            if upload_ref != second.upload_ref:
                return await original_acquire(upload_ref, **kwargs)

            changed = replace(uploads.member, description='Changed during refused grant')
            uploads.observed_membership = UploadSet(uploads.job_ref, (changed,))

            # The next API inspection restores A; this cannot revive its receipt
            # or erase the intervening observation that invalidated the choice.
            current[:] = original_membership

            raise refusal

        uploads.inspect = inspect_current
        uploads._acquire_to = acquire_current

        with self.assertRaises(ToolRejected):
            await inputs.inspect_source(uploads.member.upload_ref, require_execution=lambda: None)

        await inputs.inspect_source(uploads.member.upload_ref, require_execution=lambda: None)
        before = uploads.transfers

        with self.assertRaises(ToolRejected) as rejected:
            await inputs.inspect_source(second.upload_ref, require_execution=lambda: None)

        self.assertIs(rejected.exception.__cause__, refusal)
        self.assertIn('Job Uploads changed', str(rejected.exception))

        with self.assertRaisesRegex(ToolRejected, 'Inspect the representation'):
            await inputs.prepare_input(selection, evidence=evidence, require_execution=lambda: None)

        await inputs.inspect_source(uploads.member.upload_ref, require_execution=lambda: None)
        self.assertEqual(uploads.transfers, before + 1)

        print(
            {'failed_grant_membership_reconciled': True, 'old_representation_requires_reinspection': True},
            flush=True
        )

    async def test_idle_expiry_preserves_warm_host(self):
        await self.check_expiry(blocked=False)

    async def test_cancelled_late_reader_is_killed_before_source_removal(self):
        await self.check_expiry(blocked=True)


if __name__ == '__main__':
    unittest.main()
