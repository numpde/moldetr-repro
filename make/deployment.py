"""Pure, bounded planning helpers for a direct Bash deployment owner."""

import json
import sys
from pathlib import Path

from hub.deployment import (
    capacity_native_request,
    capacity_probe,
    capacity_projection_request,
    compose_argv as deployment_argv,
    configuration_probe,
    observed_service_images,
    write_argv,
)

APPLICATION_PROJECTION = '''import json, sys, tomllib
from pathlib import Path
import application
request = json.loads(Path(sys.argv[1]).read_text())
deployment = tomllib.loads(request['configuration'])
print(json.dumps(application.source_capacity(deployment)))
'''


def compose_argv(root: str | Path, deployment: str) -> list[str]:
    """Select both inference and provider services for MolDeTr."""

    return deployment_argv(root, deployment, inference=True, provider=True)


def provider_config_probe(rendered_deployment: dict[str, object], probe_directory: Path) -> None:
    """Bind the provider check to the inspected image and configuration."""

    observed_images = observed_service_images(
        rendered_deployment,
        ('provider',),
        image_facts_path=probe_directory / 'image-facts.json',
    )

    configuration_probe(rendered_deployment, 'provider', observed_images['provider'], probe_directory / 'config')


def main() -> None:
    """Match the exact positional calls made by make/deploy.sh."""

    match sys.argv[1:]:
        case ['compose-argv', repository_root, deployment, argv_path]:
            write_argv(argv_path, compose_argv(repository_root, deployment))
        case ['prepare', rendered_path, inputs_path]:
            probe_directory = Path(inputs_path)
            rendered_deployment = json.loads(Path(rendered_path).read_text())

            provider_config_probe(rendered_deployment, probe_directory)

            capacity_probe(
                probe_directory / 'projection',
                capacity_projection_request(rendered_deployment),
                ['-c', APPLICATION_PROJECTION],
            )
        case ['native', rendered_path, native_prefix, projection_path]:
            rendered_deployment = json.loads(Path(rendered_path).read_text())
            capacity_projection = json.loads(Path(projection_path).read_text())
            native_request = capacity_native_request(rendered_deployment, capacity_projection)

            # A missing image plan is a failure. Only an explicit null permits a skip.
            if native_request is None:
                Path(native_prefix).with_suffix('.skip').touch(mode=0o600, exist_ok=False)

                return

            capacity_probe(
                native_prefix,
                native_request,
                ['-m', 'provider_core.deployment_capacity', 'binding'],
            )
        case ['require-capacity', result_path]:
            if not (json.loads(Path(result_path).read_text()) is True):
                raise ValueError('Native source capacity probe did not confirm admission. Inspect logs/native.stdout.')
        case _:
            raise SystemExit('Invalid deployment planner arguments. Check the call in make/deploy.sh.')


if __name__ == '__main__':
    main()
