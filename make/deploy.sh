#!/usr/bin/env bash
set -euo pipefail
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
source "${HUB_RELEASE_ROOT:?Run through make}/tools/deployment.sh"
deployment_compose_argv() {
    deployment_plan python3 -B -m make.deployment compose-argv "$1" "$2" "$3"
}

deployment_admit() {
    local rendered=$2 run=$3
    # Preserve Mol's app-owned projection and native source-capacity checks.
    deployment_plan python3 -B -m make.deployment projection \
        "$rendered" "$run/inputs/projection"
    deployment_probe projection
    deployment_plan python3 -B -m make.deployment native \
        "$rendered" "$run/inputs/native" "$run/logs/projection.stdout"
    if [[ -s $run/inputs/native.image ]]; then
        deployment_probe native
        deployment_plan python3 -B -m make.deployment require-capacity "$run/logs/native.stdout"
    fi

    deployment_plan python3 -B -m make.deployment config-probe \
        "$rendered" "$run/inputs/image-facts.json" "$run/inputs/config"
    deployment_probe config
}

deployment_run "$root" "$@"
