"""Pure, bounded planning helpers for a direct Bash deployment owner."""

import argparse
import json
import os
from pathlib import Path
import re

from make.capacity import APPLICATION_PROJECTION, NATIVE_CAPACITY_CHECK, native_request, projection_request


def write_argv(path, arguments):
    """Write literal argv as NUL-separated bytes; the caller never evaluates text."""
    destination = Path(path)

    if not all((isinstance(value, str) and ("\0" not in value)) for value in arguments):
        raise ValueError("Deployment plan contains a non-text argument")

    destination.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    descriptor = os.open(destination, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)

    with os.fdopen(descriptor, "wb") as stream:
        for value in arguments:
            stream.write(os.fsencode(value) + b"\0")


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


def inventory(root, project, inspect_path, output):
    root = str(Path(root).resolve(strict=True))

    # Docker emits one narrowly formatted JSON object per container. This file
    # intentionally excludes Config.Env and all other application secrets.
    containers = [json.loads(line) for line in Path(inspect_path).read_text().splitlines() if line]

    providers = []

    for container in containers:
        if (container["working_dir"] != root) or (container["project"] != project):
            raise ValueError(f"Cannot change deployment: container {container['id']} belongs to another checkout or project")

        if container["service"] == "provider":
            providers.append(container["id"])

    if len(providers) > 1:
        raise ValueError("Cannot change deployment: more than one provider is present")

    if containers and (not providers):
        raise RuntimeError("Cannot change deployment: workers remain but the provider is absent, so SDK retirement is unconfirmed; inspect the retained services")

    write_argv(output, providers)


def require_stopped(path):
    state = json.loads(Path(path).read_text())

    if (state["Running"] is not False) or (state["ExitCode"] != 0):
        raise RuntimeError(f"Provider retirement is unconfirmed: {state['Running']=}, {state['ExitCode']=}")


def capacity_probe(prefix, request, program):
    """Grant the offline probe its one captured request, never the checkout."""
    prefix = Path(prefix)

    if request is None:
        write_argv(prefix.with_suffix('.image'), [])

        return

    (image, contents) = request
    request_path = prefix.with_suffix('.json')

    with request_path.open('xb') as stream:
        stream.write(contents)

    write_argv(prefix.with_suffix('.image'), [image])
    write_argv(prefix.with_suffix('.options'), [])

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


def provider_config_probe(rendered, image_facts, prefix):
    """Check configuration with its exact file grants, without runtime volumes."""
    service = rendered['services']['provider']
    # Runtime state and orchestration are absent; execution grants must be
    # represented explicitly so a new service grant cannot silently disappear.
    supported = {
        'image', 'user', 'command', 'entrypoint', 'init', 'read_only', 'cap_drop',
        'security_opt', 'pids_limit', 'cpus', 'mem_limit', 'memswap_limit', 'tmpfs',
        'group_add', 'environment', 'volumes', 'configs', 'secrets', 'platform',
        'depends_on', 'logging', 'network_mode', 'pull_policy',
        'stop_grace_period', 'stop_signal',
    }
    unsupported = service.keys() - supported
    if unsupported:
        raise ValueError(f'Provider config preflight cannot represent service settings: {sorted(unsupported)=}')
    selected = [item for item in rendered['services'].values() if not item.get('profiles')]
    index = [item['image'] for item in selected].index(service['image'])
    image = image_facts[index]
    user = service.get('user') or image['user']

    if re.fullmatch(r'[0-9]+:[0-9]+', user) is None:
        raise ValueError('Provider config preflight requires an explicit numeric UID:GID')

    if service.get('network_mode') != 'none':
        raise ValueError('Provider config preflight requires the selected offline provider')

    grants = []

    for (key, option) in (('init', '--init'), ('read_only', '--read-only')):
        if service.get(key):
            grants.append(option)

    for (key, option) in (
        ('cap_drop', '--cap-drop'),
        ('security_opt', '--security-opt'),
        ('tmpfs', '--tmpfs'),
        ('group_add', '--group-add'),
    ):
        for value in service.get(key, []):
            grants.extend([option, str(value)])

    for (key, option) in (
        ('pids_limit', '--pids-limit'),
        ('cpus', '--cpus'),
        ('mem_limit', '--memory'),
        ('memswap_limit', '--memory-swap'),
        ('platform', '--platform'),
    ):
        if key in service:
            grants.extend([option, str(service[key])])

    for (name, value) in service.get('environment', {}).items():
        grants.extend(['--env', f'{name}={value}'])

    for volume in service.get('volumes', []):
        if volume['type'] == 'volume':
            continue

        if (volume['type'] != 'bind') or (volume.get('read_only') is not True):
            raise ValueError('Provider config preflight only grants read-only binds')

        if volume.keys() - {'type', 'source', 'target', 'read_only', 'bind'}:
            raise ValueError('Provider config preflight cannot represent these mount options')

        if set(volume.get('bind', {})) - {'create_host_path'}:
            raise ValueError('Provider config preflight cannot represent these bind options')

        grants.extend(bind_grant(volume['source'], volume['target']))

    for field in ('configs', 'secrets'):
        for binding in service.get(field, []):
            if set(binding) - {'source', 'target'}:
                raise ValueError(f'Provider config preflight cannot represent {field=} ownership options')

            definition = rendered[field][binding['source']]

            grants.extend(bind_grant(definition['file'], binding['target']))

    command = service['command']
    entrypoint = service.get('entrypoint')

    if entrypoint is not None:
        if not isinstance(entrypoint, list) or (not entrypoint):
            raise ValueError('Provider config preflight requires a literal nonempty entrypoint list')

        grants.extend(['--entrypoint', entrypoint[0]])
        command = entrypoint[1:] + command

    write_argv(prefix.with_suffix('.image'), [image['id']])
    write_argv(prefix.with_suffix('.options'), ['--container-user', user])
    write_argv(prefix.with_suffix('.grants'), grants)
    write_argv(prefix.with_suffix('.application'), [*command, '--check-config'])


def bind_grant(source, target):
    if any(((',' in value) or ('\0' in value)) for value in (source, target)):
        raise ValueError('Provider config preflight bind paths cannot contain comma or NUL')

    return ['--mount', f'type=bind,src={source},dst={target},readonly']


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
    members = commands.add_parser("inventory")

    members.add_argument("root")
    members.add_argument("project")
    members.add_argument("inspect")
    members.add_argument("output")
    stopped = commands.add_parser("require-stopped")

    stopped.add_argument("state")

    for action in ('projection', 'native', 'images'):
        phase = commands.add_parser(action)

        phase.add_argument('rendered', type=Path)
        phase.add_argument('output', type=Path)

        if action == 'native':
            phase.add_argument('projection', type=Path)

    config = commands.add_parser('config-probe')

    config.add_argument('rendered', type=Path)
    config.add_argument('images', type=Path)
    config.add_argument('output', type=Path)
    check = commands.add_parser('require-capacity')

    check.add_argument('result', type=Path)
    args = parser.parse_args()

    if args.action == "compose-argv":
        write_argv(
            args.output,
            compose_argv(args.root, args.deployment, api=args.api, project=args.project, extra_files=args.extra_file),
        )
    elif args.action == "inventory":
        inventory(args.root, json.loads(Path(args.project).read_text())['name'], args.inspect, args.output)
    elif args.action == 'require-stopped':
        require_stopped(args.state)
    elif args.action == 'require-capacity':
        if json.loads(args.result.read_text()) is not True:
            raise ValueError('Native source capacity probe did not confirm admission')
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
        elif args.action == 'config-probe':
            provider_config_probe(
                rendered,
                [
                    json.loads(line)
                    for line in args.images.read_text().splitlines()
                ],
                args.output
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
