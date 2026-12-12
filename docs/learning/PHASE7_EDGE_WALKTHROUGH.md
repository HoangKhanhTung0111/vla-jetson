# Phase 7 gRPC edge backend

The simulator stays on the PC. The Jetson receives observations and returns action chunks. Keeping MuJoCo on the PC gives the Jetson's GPU and shared memory to the policy, and makes it possible to time the network and model separately. The [technical report](../PHASE7_EDGE_REPORT.md) contains the measurements, and the [remote workflow](../REMOTE_WORKFLOW.md#phase-7-grpc-edge-backend) contains the commands.

## Follow one prediction

```mermaid
flowchart LR
  subgraph PC["Local PC or WSL"]
    Env["LIBERO and MuJoCo"]
    Scheduler["Four-action scheduler"]
    Client["gRPC client"]
    Env -->|cameras and Panda state| Scheduler
    Scheduler -->|adapted observation| Client
    Scheduler -->|selected action| Env
  end
  Client <-->|Protocol Buffers inside SSH| Edge
  subgraph Jetson["Jetson Orin NX"]
    Edge["gRPC gateway"]
    Worker["Control, isolated Python worker"]
    Triton["Triton explicit repository"]
    Speed["Speed-first policy process"]
    Policy["One loaded SmolVLA profile"]
    Metrics["Loopback health and metrics"]
    Edge -.-> Worker
    Edge -->|loopback binary HTTP| Triton
    Worker -.-> Policy
    Triton --> Speed --> Policy
    Triton -->|memory-first| Policy
    Edge --> Metrics
  end
```

1. The rollout adapter converts LIBERO's two cameras to row-major RGB bytes with the established camera orientation. Each image has shape `[256, 256, 3]` and occupies 196,608 bytes. The eight state values are position, rotation representation and two gripper positions as defined by the pinned LeRobot processor. The instruction is UTF-8. Two camera frames and the noise account for nearly all of the roughly 400 kB request. [Phase 5 contract](../PHASE5_LIBERO_REPORT.md)
2. The client also sends the exact initial flow noise as little-endian FP32 bytes, shaped `[50, 32]`. Replaying these bytes keeps the random input fixed. The gateway reconstructs the original observation, validates field lengths and finite numbers, and forwards the request.
3. The same checkpoint and preprocessing produce a batch of one. The worker runs the registered profile and sends denormalized actions as `50 × 7` FP32 values. The reply echoes the observation step and SHA-256 of the noise. The client checks both before using any action.
4. The simulator clips the selected action to its controller bounds, executes it, and records the next observation. The seven channels represent relative translation and rotation commands plus a gripper command. Success comes from the environment's task predicate.

## Understand the service boundary

The Protocol Buffers file is the contract. It specifies field numbers and types independently of Python. gRPC uses those messages over HTTP/2 and gives each call a deadline and a status code. The generated `edge_pb2.py` and `edge_pb2_grpc.py` come from the checked-in schema. `grpcio` runs the transport, `protobuf` handles message encoding, and `typing-extensions` supplies typing features on Python 3.10. SSH authenticates and encrypts the connection. The gateway, internal Triton API and monitoring HTTP endpoint bind to loopback. Anyone allowed to reach the forwarded gateway can also select a model, so this setup is for a trusted operator. [Schema](../../vla_jetson/edge.proto)

When the schema changes, regenerate the bindings with the isolated code-generation wheel. `-I.` resolves imports relative to the repository root, and the two output options generate the message types and gRPC client and server bindings.

```bash
p="$HOME/.venvs/vla-phase5/bin/python"
"$p" -m pip install --only-binary=:all: --no-deps --target artifacts/phase7/protoc grpcio-tools==1.76.0
PYTHONPATH=artifacts/phase7/protoc "$p" -m grpc_tools.protoc -I. \
    --python_out=. --grpc_python_out=. vla_jetson/edge.proto
```

`Health` reports the loaded profile, version and checkpoint identity. `SelectProfile` unloads the previous model before loading a replacement. The measured worker uses a fresh process per profile, and the old process exits before the next starts. The Triton adapter uses explicit repository control, with readiness and repository-state checks in between. A single inference slot protects the mutable CUDA Graph buffers. A second request receives `RESOURCE_EXHAUSTED` when that slot is occupied. A client deadline may expire after CUDA work has started. The server keeps the slot busy until the current operation exits and rejects duplicate or out-of-order requests for an episode. An abandoned episode lease clears on the next model operation after the idle timeout. Stateless warm-ups use an empty lease.

## Understand the Jetson compatibility checks

Triton starts its Python backend in a separate embedded interpreter called a stub. Match its Python ABI with `ldd` before loading a model. The board could resolve Python 3.10 and CUDA, but the server also needed `libb64.so.0d`. Extracting that small package into a project directory and extending `LD_LIBRARY_PATH` gave the launcher access to it.

A library check can pass while a Python import still fails. The embedded Python process initially found the host's SciPy and loaded it against the policy's newer NumPy. The model code excludes those global package directories, then processes the virtual environment's `.pth` files. The Triton-only NumPy overlay isolates the tensor-buffer dependency from the original policy environment. Replay the same observations after any such change because a successful model load leaves output correctness untested. [Native preflight and commands](../../deploy/phase7/README.md)

A successful import can also fail at process exit. In the debugger, the Torch-only stub exited normally. Adding the TensorRT import triggered an abort during pybind11 shutdown. Speed-first now imports TensorRT in a worker launched with the virtual environment's Python executable, which owns all of its GPU objects. Triton still controls model versions and unloads the worker. This adds a local pipe for inference bytes. Memory-first continues to execute inside its stub. [Shutdown investigation and switching results](../PHASE7_EDGE_REPORT.md#unload-fix-and-docker-validation)

## Synchronous and asynchronous chunks

In synchronous mode, the simulator observes step 4, waits for the new chunk, then applies its first action at step 4. With the one-step prefetch, it sends step 3's observation while it applies the last action from the old chunk. At step 4 it waits only for the outstanding part of the request and starts at index 1 of the new chunk. Starting at index 0 would apply a prediction meant for the previous step. Both schedulers execute four actions between replans. Prefetch changes the age of the observation, so the experiment compares task outcomes as well as latency. It keeps one request in flight and drains an unused terminal prediction before stopping telemetry.

## Read and reproduce the measurements

- Compare the exact-input replay with each profile's Phase 6.5 output first. The effect of five denoising updates and selective INT8 is already present in the speed reference. Backend migration adds a separate correctness check.
- Read `inference_ms` as the synchronized model interval. `server_ms` is the policy call including preprocessing and postprocessing. `edge_service_ms` includes validation, the backend hop and reply assembly inside the gateway. Client RTT adds the client and transport. The observation-sized `Probe` takes the same route and validates the observation without loading or running the policy.
- Use the Jetson's measured episode duration for steps/s and the sampled input rail for board energy. `tegrastats` reports shared CPU/GPU board RAM. CUDA reserved bytes describe the PyTorch allocator only. The Phase 6.5 Nsight result is a separate measurement of traced CUDA allocation lifetimes that also sees TensorRT allocations.
- Start with `health` and `/readyz`. Use a small replay before running MuJoCo. For `UNAVAILABLE`, read the Jetson service log and verify checkpoint and engine digests, the selected power mode, and the Python environment. If an endpoint works on the Jetson but fails from WSL, check the local SSH bridge independently with `health` and `Probe`. If a run ends early, inspect `steps.jsonl` and the recorded stop reason.
