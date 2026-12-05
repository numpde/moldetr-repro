"""Pure, bounded planning helpers for a direct Bash deployment owner."""

import argparse
import json
import re
from pathlib import Path

from make.bootstrap.acquisition.tools.deployment import (
    capacity_probe,
    capacity_projection_request,
    capacity_native_request,
    observed_service_images,
    service_probe,
    write_argv,
)

APPLICATION_PROJECTION = '''import json, sys, tomllib
from pathlib import Path
import application
request = json.loads(Path(sys.argv[1]).read_text())
deployment = tomllib.loads(request['configuration'])
print(json.dumps(application.source_capacity(deployment)))
'''

NATIVE_CAPACITY_CHECK = '''import json, sys
from pathlib import Path
from binding import source_staging_bytes
from provider_core.deployment_capacity import require_source_capacity
from provider_core.deployment_errors import SourceCapacityRejected
from provider_core.diagnostics import failure_evidence, write_stderr
request = json.loads(Path(sys.argv[1]).read_text())
try:
    require_source_capacity(
        request['service'],
        scratch_path=request['scratch_path'],
        retained_bytes=request['retained_bytes'],
        staging_bytes=source_staging_bytes(),
        working_bytes=request['working_bytes'],
    )
except SourceCapacityRejected as error:
    write_stderr(json.dumps({
        'operation': 'check source deployment capacity',
        'failure': failure_evidence(error, secrets=()),
    }).encode())
    raise SystemExit(2) from None
print('true')
'''


def compose_argv(root, deployment, *, api, project=None, extra_files=()):
    root = Path(root).resolve(strict=True)
    directory = root / "deployments" / deployment

    if (re.fullmatch(r"[a-z0-9][a-z0-9_-]*", deployment) is None) or not directory.is_dir():
        raise ValueError(f"Cannot select {deployment=}: choose an existing deployment")

    arguments = [
        "compose",
        "--project-directory",
        str(root),
        "--env-file",
        "/dev/null",
        "-f",
        str(root / "compose/inference.yaml"),
        "-f",
        str(directory / "compose.yaml"),
    ]

    if api:
        arguments.extend(["-f", str(root / "compose/provider.yaml"), "-f", str(directory / "provider.yaml")])

    for path in extra_files:
        arguments.extend(["-f", str(root / path)])

    if project:
        arguments.extend(["--project-name", project])

    return arguments


def provider_config_probe(rendered_path, references_path, image_facts_path, prefix):
    """Choose the app's probe command; the SDK projects exact generic grants."""
    rendered = json.loads(Path(rendered_path).read_text())

    observed_images = observed_service_images(
        rendered,
        references_path=Path(references_path),
        image_facts_path=Path(image_facts_path)
    )

    service = rendered['services']['provider']

    for volume in service.get('volumes', []):
        if volume['type'] not in ('bind', 'volume'):
            raise ValueError(f'Cannot prepare provider preflight: unsupported provider mount {volume["type"]!r}')

    mounts = [volume for volume in service.get('volumes', []) if volume['type'] == 'bind']
    command = service.get('command')

    if not isinstance(command, list) or not all(isinstance(value, str) for value in command):
        raise ValueError('Cannot prepare provider preflight: command must be a literal argument list')

    service_probe(rendered, 'provider', observed_images['provider'], prefix, [*command, '--check-config'], mounts)


def main():
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="action", required=True)
    compose = commands.add_parser("compose-argv")

    compose.add_argument("root")
    compose.add_argument("deployment")
    compose.add_argument("output")
    compose.add_argument("--api", action="store_true")
    compose.add_argument("--project")
    compose.add_argument("--extra-file", action="append", default=[])

    for action in ('projection', 'native', 'images'):
        phase = commands.add_parser(action)

        phase.add_argument('rendered', type=Path)
        phase.add_argument('output', type=Path)

        if action == 'native':
            phase.add_argument('projection', type=Path)

    config = commands.add_parser('config-probe')

    config.add_argument('rendered', type=Path)
    config.add_argument('references', type=Path)
    config.add_argument('image_facts', type=Path)
    config.add_argument('output', type=Path)
    check = commands.add_parser('require-capacity')

    check.add_argument('result', type=Path)
    args = parser.parse_args()

    if args.action == "compose-argv":
        write_argv(
            args.output,
            compose_argv(args.root, args.deployment, api=args.api, project=args.project, extra_files=args.extra_file),
        )
    elif args.action == 'require-capacity':
        if json.loads(args.result.read_text()) is not True:
            raise ValueError('Native source capacity probe did not confirm admission')
    elif args.action == 'config-probe':
        provider_config_probe(args.rendered, args.references, args.image_facts, args.output)
    else:
        rendered = json.loads(args.rendered.read_text())

        if args.action == 'projection':
            capacity_probe(args.output, capacity_projection_request(rendered), APPLICATION_PROJECTION)
        elif args.action == 'native':
            capacity_probe(
                args.output,
                capacity_native_request(rendered, json.loads(args.projection.read_text())),
                NATIVE_CAPACITY_CHECK,
            )
        else:
            write_argv(
                args.output,
                [
                    service['image']
                    for service in rendered['services'].values()
                    if not service.get('profiles')
                ],
            )


if __name__ == "__main__":
    main()
