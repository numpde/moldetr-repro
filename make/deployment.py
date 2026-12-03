"""Pure, bounded planning helpers for a direct Bash deployment owner."""

import argparse
import json
from pathlib import Path
import re

from make.bootstrap.acquisition.tools.deployment import service_probe, write_argv
from make.capacity import APPLICATION_PROJECTION, NATIVE_CAPACITY_CHECK, native_request, projection_request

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

    if not api:
        arguments.extend(["--profile", "manual"])

    if api:
        arguments.extend(["-f", str(root / "compose/provider.yaml"), "-f", str(directory / "provider.yaml")])

    for path in extra_files:
        arguments.extend(["-f", str(root / path)])

    if project:
        arguments.extend(["--project-name", project])

    return arguments


def capacity_probe(prefix, request, program):
    """Grant the offline probe its one captured request, never the checkout."""
    prefix = Path(prefix)

    if request is None:
        write_argv(prefix.with_suffix('.image'), [])
        write_argv(prefix.with_suffix('.volumes'), [])

        return

    (image, contents) = request
    request_path = prefix.with_suffix('.json')

    with request_path.open('xb') as stream:
        stream.write(contents)

    write_argv(prefix.with_suffix('.image'), [image])
    write_argv(prefix.with_suffix('.options'), [])
    write_argv(prefix.with_suffix('.volumes'), [])

    write_argv(
        prefix.with_suffix('.grants'),
        [
            '--read-only',
            '--cap-drop',
            'ALL',
            '--security-opt',
            'no-new-privileges:true',
            '--pids-limit',
            '32',
            '--cpus',
            '1',
            '--memory',
            '256m',
            '--tmpfs',
            '/tmp:rw,nosuid,nodev,noexec,size=16m',
            '--env',
            'PROVIDER_CORE_IN_CONTAINER=1',
            '--env',
            'PYTHONDONTWRITEBYTECODE=1',
            '--env',
            'OPENBLAS_NUM_THREADS=1',
            '--env',
            'OMP_NUM_THREADS=1',
            '--env',
            'MKL_NUM_THREADS=1',
            '--mount',
            f'type=bind,src={request_path},dst=/request.json,readonly',
            '--entrypoint',
            'python',
        ],
    )

    write_argv(prefix.with_suffix('.application'), ['-B', '-c', program, '/request.json'])


def provider_config_probe(rendered_path, references_path, image_facts_path, prefix):
    """Choose the app's probe command; the SDK projects exact generic grants."""
    rendered = json.loads(Path(rendered_path).read_text())
    raw_references = Path(references_path).read_bytes()
    if raw_references and not raw_references.endswith(b'\0'):
        raise ValueError('Cannot prepare provider preflight: image references are not NUL terminated')
    references = [part.decode() for part in raw_references.split(b'\0')[:-1]]
    image_facts = [json.loads(line) for line in Path(image_facts_path).read_text().splitlines() if line]
    expected = [service['image'] for service in rendered['services'].values() if not service.get('profiles')]
    if references != expected or len(references) != len(image_facts):
        raise ValueError('Cannot prepare provider preflight: inspected image facts do not match rendered Compose order')
    service = rendered['services']['provider']
    references_index = references.index(service['image'])
    for volume in service.get('volumes', []):
        if volume['type'] not in ('bind', 'volume'):
            raise ValueError(f'Cannot prepare provider preflight: unsupported provider mount {volume["type"]!r}')
    mounts = [volume for volume in service.get('volumes', []) if volume['type'] == 'bind']
    command = service.get('command')
    if not isinstance(command, list) or not all(isinstance(value, str) for value in command):
        raise ValueError('Cannot prepare provider preflight: command must be a literal argument list')
    service_probe(rendered, 'provider', image_facts[references_index], prefix,
                  [*command, '--check-config'], mounts)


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
            capacity_probe(args.output, projection_request(rendered), APPLICATION_PROJECTION)
        elif args.action == 'native':
            capacity_probe(
                args.output,
                native_request(rendered, json.loads(args.projection.read_text())),
                NATIVE_CAPACITY_CHECK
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
