"""Run the declared checkpoint downloader through the shared acquisition owner."""

import argparse
import json
import logging
import os
from pathlib import Path
import subprocess
import hashlib

from make.bootstrap.acquisition.tools.work import retained_run, write_record

ROOT = Path(__file__).resolve().parents[1]
log = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument('--host', required=True)
    parser.add_argument('--proxy', required=True)
    args = parser.parse_args()

    log.info('Preparing checkpoint download configuration')
    docker = ['docker', '--host', args.host]

    composition = json.loads(
        subprocess.check_output(
            docker + [
                'compose',
                '--project-directory',
                str(ROOT),
                '--env-file',
                '/dev/null',
                '-f',
                str(ROOT / 'compose/weights.yaml'),
                '-f',
                str(ROOT / 'model/weights.yaml'),
                'config',
                '--format',
                'json'
            ],
            text=True
        )
    )

    download = composition['services']['download']

    # The application owns its image, command, resource limits and volume access.
    # The acquisition owner supplies networking and helper lifecycle.
    del download['network_mode']

    del download['depends_on']
    volume = composition['volumes']['checkpoints']

    caller = {
        'services': {'worker-online': download},
        'volumes': {'checkpoints': {'external': True, 'name': volume['name']}}
    }

    bake = json.loads(
        subprocess.check_output(
            docker + [
                'buildx',
                'bake',
                '-f',
                str(ROOT / 'compose/images.yaml'),
                '--print',
                'provider'
            ],
            text=True
        )
    )

    image = bake['target']['provider']['args']['PYTHON_BASE']

    revision = subprocess.check_output(['git', '-C', str(ROOT), 'rev-parse', 'HEAD'], text=True).strip()
    request = {'profile': 'checkpoints', 'engine': args.host, 'revision': revision, 'dependencies': []}
    with retained_run(ROOT, 'weights-download', request, 'weights.json') as run:
        log.info('Weights artifacts: %s', run)
        overlay = run / 'inputs/worker.json'
        write_record(overlay, caller)
        log.info('Downloading or verifying pinned checkpoints in %s', volume['name'])

        with (run / 'logs/download.log').open('x') as output:
            os.fchmod(output.fileno(), 0o600)
            subprocess.run(
                [
                    'bash',
                    str(ROOT / 'make/acquisition.sh'),
                    args.host,
                    image,
                    args.proxy,
                    '--compose',
                    str(overlay),
                    'worker-online',
                    os.environ['IMAGE_NAMESPACE'] + '-weights-writer'
                ],
                check=True, stdout=output, stderr=subprocess.STDOUT
            )
        write_record(run / 'weights.json', {'volume': volume['name'], 'configuration_sha256': hashlib.sha256(overlay.read_bytes()).hexdigest()})

    log.info('Checkpoint download and source verification complete')


if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO, format='%(message)s')
    try:
        main()
    except subprocess.CalledProcessError as error:
        raise SystemExit(error.returncode)
