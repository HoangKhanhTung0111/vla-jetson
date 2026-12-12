#!/usr/bin/env bash
set -euo pipefail

: "${TRITON_HOME:?Set the extracted Triton directory containing bin, lib and backends}"
: "${VLA_ASSETS:?Set an absolute path to the validated Phase 5 LIBERO assets}"
: "${VLA_ENGINES:?Set an absolute path to the Phase 6 selective W8A8 engine manifest}"
: "${VLA_PYTHON_SITE:?Set an absolute path to the Python 3.10 policy site-packages}"

project=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
server="$TRITON_HOME/bin/tritonserver"
python_backend="$TRITON_HOME/backends/python"
export LD_LIBRARY_PATH="$TRITON_HOME/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONPATH="$project${VLA_PYTHON_OVERLAY:+:$VLA_PYTHON_OVERLAY}:$VLA_PYTHON_SITE${PYTHONPATH:+:$PYTHONPATH}"
export HF_HUB_OFFLINE=1 PYTHONNOUSERSITE=1
export VLA_PYTHON="${VLA_PYTHON:-$project/.venv-phase2/bin/python}"
export VLA_ASSETS VLA_ENGINES
test -x "$VLA_PYTHON"

if [[ $(uname -m) != aarch64 ]]; then
    echo 'The Phase 7 Triton release expects an aarch64 Jetson.' >&2
    exit 1
fi
for binary in "$server" "$python_backend/libtriton_python.so" "$python_backend/triton_python_backend_stub"; do
    test -r "$binary"
    links=$(ldd "$binary")
    if [[ "$links" == *"not found"* ]]; then
        printf '%s\n' "$links" >&2
        exit 1
    fi
    if [[ "$binary" == */triton_python_backend_stub && "$links" != *"libpython3.10.so"* ]]; then
        echo 'The policy environment requires a Python 3.10 backend stub.' >&2
        exit 1
    fi
done

if [[ ${1:-} == --check ]]; then
    exec "$server" --help
fi
exec "$server" --model-repository="$project/deploy/phase7/model_repository" \
    --backend-directory="$TRITON_HOME/backends" --model-control-mode=explicit --disable-auto-complete-config \
    --http-address=127.0.0.1 --http-port="${TRITON_HTTP_PORT:-8800}" --allow-grpc=false \
    --metrics-address=127.0.0.1 --metrics-port="${TRITON_METRICS_PORT:-8802}" --allow-gpu-metrics=false
