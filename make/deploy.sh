#!/usr/bin/env bash
# Hold the checkout lease through preflight, cooperative retirement and mutation.
set -euo pipefail
umask 077
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
operation=$1 endpoint=$2 deployment=$3
case "$operation" in up|down) ;; *) printf 'Unknown deployment operation: %s\n' "$operation" >&2; exit 2 ;; esac
exec {lease}< "$root"
flock --exclusive --nonblock --conflict-exit-code 75 "$lease"
cd -- "$root"
export PYTHONPATH=$root
bundle=$root/make/bootstrap/acquisition
source "$bundle/tools/inference_native.sh"
source "$bundle/tools/docker_client.sh"
inference_retirement_confirmed=true
docker_client_directory=
run= probe_pending=false mutation_pending=false completed=false

work() { python3 -B "$bundle/tools/work.py" --root "$root" "$@"; }
plan() { controller_native 'plan deployment' untimed stdio python3 -B -m make.deployment "$@"; }
client() { controller_native 'deployment client' untimed stdio "${engine[@]}" "$@"; }

finish() {
    local status=$? cleanup_status
    trap - EXIT
    trap '' HUP INT TERM
    if "$inference_retirement_confirmed"; then
        if docker_client_cleanup; then :; else
            cleanup_status=$?
            if [[ $status == 0 ]]; then status=$cleanup_status; fi
        fi
    fi
    if [[ -n $run ]]; then
        if "$inference_retirement_confirmed" && ! "$probe_pending" && ! "$mutation_pending"; then
            if [[ $status == 0 ]] && "$completed"; then
                work complete "$run" || status=$?
            elif [[ $status != 0 ]]; then
                work fail "$run" --exit-status "$status" || :
            fi
        fi
        printf 'Deployment evidence: %s (terminal publication may have renamed this directory).\n' "$run" >&2
    fi
    exit "$status"
}
trap finish EXIT
trap 'exit 129' HUP
trap 'exit 130' INT
trap 'exit 143' TERM

revision=$(git rev-parse HEAD)
run=$(work begin --operation deployment --profile "$deployment/$operation" --engine "$endpoint" \
    --revision "$revision" --output deployment.json)
controller_native 'verify acquisition source' untimed stdio python3 -I -S -B \
    "$bundle/acquisition_tool/source_update.py" verify --source-dir "$bundle" \
    > "$run/logs/source-verification.log" 2>&1
NMR_SELECTED_DOCKER_ENDPOINT=$endpoint
if docker_client_prepare run; then :; else
    printf '%s' "$docker_client_diagnostic" >&2
    exit 2
fi
plan compose-argv "$root" "$deployment" "$run/inputs/compose.argv" --api
mapfile -d '' -t compose < "$run/inputs/compose.argv"
client "${compose[@]}" config --format json > "$run/inputs/rendered.json" 2> "$run/logs/config.log"

preflight() {
    local name=$1 status=0
    probe_pending=true
    if controller_native 'offline deployment preflight' untimed stdio \
        bash "$root/make/preflight.sh" "$bundle" "$endpoint" "$run/inputs/$name" "$run/logs/$name.retired" \
        > "$run/logs/$name.stdout" 2> "$run/logs/$name.stderr"; then :; else status=$?; fi
    if "$inference_retirement_confirmed" && [[ -f $run/logs/$name.retired && ! -L $run/logs/$name.retired ]] \
        && cmp -s "$run/logs/$name.retired" <(printf 'retired\n'); then
        probe_pending=false
    else
        printf 'Cannot confirm offline %s preflight retirement; retained %s.\n' "$name" "$run" >&2
        if [[ $status == 0 ]]; then status=2; fi
    fi
    return "$status"
}

if [[ $operation == up ]]; then
    plan projection "$run/inputs/rendered.json" "$run/inputs/projection"
    preflight projection
    plan native "$run/inputs/rendered.json" "$run/inputs/native" "$run/logs/projection.stdout"
    if [[ -s $run/inputs/native.image ]]; then
        preflight native
        plan require-capacity "$run/logs/native.stdout"
    fi
    plan images "$run/inputs/rendered.json" "$run/inputs/images.argv"
    mapfile -d '' -t images < "$run/inputs/images.argv"
    client image inspect --format '{"id":{{json .Id}},"user":{{json .Config.User}}}' "${images[@]}" \
        > "$run/inputs/images.jsonl" 2> "$run/logs/images.log"
    plan config-probe "$run/inputs/rendered.json" "$run/inputs/images.jsonl" "$run/inputs/config"
    preflight config
fi

client "${compose[@]}" ps --all --quiet > "$run/inputs/containers.txt" 2> "$run/logs/ps.log"
mapfile -t containers < "$run/inputs/containers.txt"
if [[ ${#containers[@]} != 0 ]]; then
    client container inspect --format \
        '{"id":{{json .Id}},"working_dir":{{json (index .Config.Labels "com.docker.compose.project.working_dir")}},"project":{{json (index .Config.Labels "com.docker.compose.project")}},"service":{{json (index .Config.Labels "com.docker.compose.service")}}}' \
        "${containers[@]}" > "$run/inputs/containers.jsonl" 2> "$run/logs/inspect.log"
else
    : > "$run/inputs/containers.jsonl"
fi
plan inventory "$root" "$run/inputs/rendered.json" "$run/inputs/containers.jsonl" "$run/inputs/provider.argv"
mapfile -d '' -t providers < "$run/inputs/provider.argv"
for provider in "${providers[@]}"; do
    mutation_pending=true
    client stop --signal SIGTERM --timeout -1 "$provider" > "$run/logs/stop.log" 2>&1
    client container inspect --format '{"Running":{{json .State.Running}},"ExitCode":{{json .State.ExitCode}}}' \
        "$provider" > "$run/inputs/provider-state.json" 2> "$run/logs/state.log"
    plan require-stopped "$run/inputs/provider-state.json"
    mutation_pending=false
done
mutation_pending=true
if [[ $operation == up ]]; then
    client "${compose[@]}" up -d --no-build --pull never --wait --wait-timeout 150 > "$run/logs/up.log" 2>&1
else
    client "${compose[@]}" down > "$run/logs/down.log" 2>&1
fi
mutation_pending=false
printf '0\n' > "$run/logs/$operation.exit-status"
printf '{"operation":"%s","compose_completed":true}\n' "$operation" > "$run/deployment.json"
completed=true
