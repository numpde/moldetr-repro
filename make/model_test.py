"""Qualify MolDeTr release weights and the CPU SDK worker without a deployment."""

import logging

log = logging.getLogger(__name__)


def check(runtime, *, root):
    log.info('Checking the prepared checkpoint, published S10 predictions and CPU SDK worker')
    runtime.run(runtime.docker + [
        'compose', '--project-directory', str(root), '--env-file', '/dev/null',
        '-f', str(root / 'compose/test-model.yaml'),
        'run', '--rm', '--no-deps', '--pull', 'never', '--interactive=false', '-T', 'model',
    ])
    log.info('CPU model and SDK tests passed')
