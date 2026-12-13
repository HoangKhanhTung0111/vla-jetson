#!/usr/bin/env bash
# Provision the WSL-side forwarders and controller once per private demo session.
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ $# -lt 2 || $# -gt 3 ]]; then
    echo "Usage: $0 SSH_TARGET RUNNER_TOKEN_FILE [SSH_EXECUTABLE]" >&2
    exit 2
fi
python=${PLAYGROUND_PYTHON:-$HOME/.venvs/vla-phase5/bin/python}
export LIBERO_CONFIG_PATH=${LIBERO_CONFIG_PATH:-$HOME/.venvs/vla-phase5/libero-config}
export HF_HUB_OFFLINE=1 MUJOCO_GL=${MUJOCO_GL:-glfw}
grpc=${PLAYGROUND_GRPC_PORT:-18746}
dashboard=${PLAYGROUND_DASHBOARD_PORT:-18750}
children=()
runner=
cleanup() {
    if [[ -n "$runner" ]]; then
        kill -TERM "$runner" 2>/dev/null || true
        wait "$runner" 2>/dev/null || true
    fi
    if ((${#children[@]})); then
        kill -TERM "${children[@]}" 2>/dev/null || true
        wait "${children[@]}" 2>/dev/null || true
    fi
}
trap cleanup EXIT
trap 'exit 130' INT TERM

"$python" -m scripts.edge_ssh_bridge --ssh-target "$1" --ssh-executable "${3:-ssh.exe}" \
    --local-port "$grpc" --remote-port "${PLAYGROUND_REMOTE_GRPC_PORT:-18746}" &
children+=("$!")
"$python" -m scripts.edge_ssh_bridge --ssh-target "$1" --ssh-executable "${3:-ssh.exe}" \
    --local-port "$dashboard" --remote-port "${PLAYGROUND_REMOTE_DASHBOARD_PORT:-8750}" &
children+=("$!")
"$python" -m vla_jetson.playground_runner --token-file "$2" --gateway-port "$grpc" \
    --dashboard-port "$dashboard" --output "${PLAYGROUND_OUTPUT:-artifacts/playground/runs}" &
runner=$!
wait -n "$runner" "${children[@]}"
