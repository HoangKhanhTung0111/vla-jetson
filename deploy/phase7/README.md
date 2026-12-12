# Phase 7 deployment

The [remote workflow](../../docs/REMOTE_WORKFLOW.md#phase-7-grpc-edge-backend) starts the Jetson gateway and connects the simulator. The repository below is the Triton deployment path. The [technical report](../../docs/PHASE7_EDGE_REPORT.md) compares it with the direct Python worker control.

## Model repository

```text
model_repository/
  smolvla_speed/
    config.pbtxt
    1/model.py
  smolvla_memory/
    config.pbtxt
    1/model.py
```

Triton pins version `1` of each model and starts in explicit mode with neither version loaded. Each config declares a single non-batched Python instance. The instance kind describes the host-side input and output buffers. The Python code explicitly uses CUDA for model execution and loads the same Phase 6.5 profiles. The speed profile uses the validated selective TensorRT plans and captures the expert CUDA Graph inside the Python policy. The memory profile uses the original eager FP16 policy. A request to the local Triton server carries a binary `UINT8` tensor with an operation byte and a serialized Protocol Buffers payload. The gateway handles admission, gRPC and episode ownership.

## Native Triton preflight

NVIDIA's 2.49 release includes an iGPU archive and lists TensorRT 10.3.0.26 and Python 3.10 for IGX. The measured Orin NX board has TensorRT 10.3.0.30 and Python 3.10.12. The exact AArch64 executable and Python stub linked to the installed CUDA and Python libraries after resolving one host dependency in the project directory. Triton 2.50 and 2.51 list TensorRT 10.4 and 10.5 in their iGPU notes, respectively. [2.49 release](https://github.com/triton-inference-server/server/releases/tag/v2.49.0) · [2.50 release](https://github.com/triton-inference-server/server/releases/tag/v2.50.0) · [2.51 release](https://github.com/triton-inference-server/server/releases/tag/v2.51.0)

The 1.81 GB release asset requires download approval. Extract the approved archive into an isolated artifacts directory. Use the executable directory's parent for `TRITON_HOME`, so that it contains both `bin/` and `backends/`. Keep the archive digest with the run.

```bash
# After download approval, on the Jetson.
mkdir -p artifacts/phase7/triton-2.49
curl --fail --location --retry 2 \
    https://github.com/triton-inference-server/server/releases/download/v2.49.0/tritonserver2.49.0-igpu.tar.gz \
    --output artifacts/phase7/triton-2.49.tar.gz
printf '%s  %s\n' c3bad4858351fc83dfbfa4b1e95e70dc7d6452ded89ff3d413ab4e2357766070 \
    artifacts/phase7/triton-2.49.tar.gz | sha256sum -c
tar -xf artifacts/phase7/triton-2.49.tar.gz -C artifacts/phase7/triton-2.49
find artifacts/phase7/triton-2.49 -path '*/bin/tritonserver' -print
```

Set `TRITON_HOME` to that directory and tell the Python stub where to import the existing environment and model assets. The launcher checks the executable, Python backend and stub with `ldd`. Then it checks that the stub links against Python 3.10. The first service run should verify Triton liveness, versioned model readiness, and exact outputs before simulation.

`ldd` found one missing library on the validated Ubuntu 22.04 image, `libb64.so.0d`. Download the 9 kB Jammy package and extract it locally if the preflight reports the same dependency. `apt-get download` retrieves the package file, and `dpkg-deb -x` unpacks it in the current directory. The loader path is scoped to this launch environment. The board's installed packages stay intact.

```bash
mkdir -p artifacts/phase7/triton-os-libs
(
    cd artifacts/phase7/triton-os-libs
    apt-get download libb64-0d:arm64=1.2-5
    dpkg-deb -x libb64-0d_1.2-5_arm64.deb .
)
export LD_LIBRARY_PATH="$PWD/artifacts/phase7/triton-os-libs/usr/lib/aarch64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
```

The embedded Python stub needed the NumPy 1.x ABI for stable inference on this build. Keep that wheel in a Triton-only overlay. The original policy environment and the direct-worker control continue to use NumPy 2.2.6. The wrapper removes the stub's system package paths before it imports the policy and applies the chosen virtual environment's `.pth` entries.

```bash
.venv-phase2/bin/python -m pip install --only-binary=:all: --no-deps \
    --target artifacts/phase7/triton-python-deps numpy==1.26.4
export VLA_ASSETS="$PWD/artifacts/phase5/assets"
export VLA_ENGINES="$PWD/artifacts/phase6/trt-selective/engines.json"
export VLA_PYTHON_SITE="$PWD/.venv-phase2/lib/python3.10/site-packages"
export VLA_PYTHON_OVERLAY="$PWD/artifacts/phase7/triton-python-deps"
bash deploy/phase7/run_triton.sh --check
bash deploy/phase7/run_triton.sh
```

In another Jetson terminal, start the gateway with `--triton-port 8800`, then use the client and replay commands in the remote workflow. Store Triton measurements in separate output directories. The Triton HTTP and metrics ports are 8800 and 8802. The gRPC gateway and its monitoring endpoints use 8746 and 8747.

## Conditional Docker Compose deployment

The Compose file uses NVIDIA's L4T JetPack 36.4 image. It mounts the verified model, engine, Python environment and unpacked Triton files read-only. Host networking keeps the same loopback endpoints and avoids exposing a port on all interfaces. The Triton container gets the NVIDIA runtime and a larger shared memory segment for the Python backend. The gateway uses a CPU-only container. Both use the invoking operator's UID and GID. The image is about 5.22 GB and needs separate download approval. [NGC image](https://catalog.ngc.nvidia.com/orgs/nvidia/-/containers/l4t-jetpack/r36.4.0/tags)

```bash
export EDGE_UID=$(id -u) EDGE_GID=$(id -g)
export EDGE_PROJECT="$PWD" EDGE_TRITON="$TRITON_HOME"
docker compose -f deploy/phase7/compose.yaml config --quiet
docker compose -f deploy/phase7/compose.yaml up
```

Use `config --quiet` to check the manifest and environment before pulling or starting. Verify that the container can resolve the Python stub, CUDA and TensorRT libraries and that the board telemetry tools are visible to the Python backend. A passing Compose syntax check only verifies configuration. The same output and on-device benchmark gates apply to this deployment.
