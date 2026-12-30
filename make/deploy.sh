#!/usr/bin/env bash
set -euo pipefail
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
source "${HUB_RELEASE_ROOT:?Run through make}/tools/deployment.sh"
deployment_compose_argv() {
    deployment_plan python3 -B -m make.deployment compose-argv "$1" "$2" "$3"
}

deployment_admit() {
    local rendered=$2 run=$3
    deployment_plan python3 -B -m make.deployment prepare \
        "$rendered" "$run/inputs"
    deployment_probe projection
    deployment_plan python3 -B -m make.deployment native \
        "$rendered" "$run/inputs/native" "$run/logs/projection.stdout"
    if [[ ! -f $run/inputs/native.skip ]]; then
        deployment_probe native
        deployment_plan python3 -B -m make.deployment require-capacity "$run/logs/native.stdout"
    fi

    deployment_probe config
}

deployment_run "$root" "$@"
