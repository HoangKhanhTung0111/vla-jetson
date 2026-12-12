# Phase 7 LIBERO edge service

Both Phase 6.5 profiles executed on the physical Jetson through the versioned gRPC gateway and NVIDIA Triton Inference Server 2.49.0. Speed-first uses the selective TensorRT engines and expert CUDA Graph in a worker managed by Triton's Python backend. Memory-first uses eager FP16. The standalone Python worker is the original service control. The follow-up exercises the native and Docker Compose deployments on the same board.

## Phase 6.5 memory and profile audit

The Phase 7 audit rechecked 387 archived checksums, replayed both SQLite CUDA allocation traces for each of the 11 variants, and reproduced the published deployment frontier. The replay matches allocation and release events by address and preserves live bytes across startup and steady-state boundaries. Each trace covered at least the steady-state PyTorch reserve. Nsight counts observed CUDA allocations, including TensorRT allocations visible to the tracer. Trace scope leaves out other board users, firmware, and unobserved memory. `tegrastats` reports sampled unified board RAM, which already includes GPU-backed DRAM. Treat the figures as separate views. Subtracting independently sampled peaks cannot recover an exact TensorRT allocation total.

| Phase 6.5 profile | Board RAM in timing pass | CUDA startup / steady | Checkpoint and plans |
| --- | ---: | ---: | ---: |
| Speed-first, selective W8A8 with expert graph and five updates | 7,251 MiB | 2.604 / 2.240 GiB | 2.19 GB |
| Memory-first, eager FP16 with ten updates | 6,149 MiB | 1.569 / 1.569 GiB | 1.22 GB |

The deployment filter applied the frozen 0.04 mean chunk MAE and 0.04 worst first-action MAE limits and required task measurements. Nondominance compared latency, board RAM, traced CUDA peak, deployment storage, energy, and task failure rate. Speed-first ranked latency then energy. Memory-first ranked sampled board RAM, traced CUDA, storage and latency, in that order. The balanced rule minimized the largest normalized deficit, then the sum of deficits, then latency. Eager FP16 won that tie-break by leading the three footprint measures while all three frontier points tied on success in four scenes. The third frontier member was FP16 TensorRT with expert graph and five updates. These are Phase 6.5 rankings. The smaller Phase 7 protocol tests service migration. [Phase 6.5 Pareto report](PHASE6_5_PARETO_REPORT.md)

## Jetson and Triton compatibility

| Check | Result |
| --- | --- |
| Installed policy stack | AArch64 Jetson Linux 36.4.7, Ubuntu 22.04.5, Python 3.10.12, CUDA 12.6, TensorRT 10.3.0.30, NVIDIA PyTorch 2.8.0, LeRobot 0.4.4 |
| Triton 2.49 iGPU | NVIDIA lists TensorRT 10.3.0.26 and Python 3.10 for its IGX package. The exact AArch64 executable, CPython 3.10 stub and both repository models ran on the Orin NX with the host TensorRT 10.3.0.30 stack. The archive SHA-256 is recorded in the deployment instructions. |
| Triton 2.50 and 2.51 iGPU | NVIDIA lists TensorRT 10.4 and 10.5, respectively. The installed plans and libraries stay on 10.3. |
| Docker | Engine 29.0.2, Compose 2.40.3, and NVIDIA runtime 1.18.0 were available. The follow-up used the pinned L4T JetPack r36.4.0 image. |

Triton manages the two versioned models through explicit repository calls. Each Python backend instance accepts CPU byte buffers and executes the CUDA policy in its stub. NVIDIA's Jetson notes describe Python GPU-tensor and CUDA shared memory limitations. CPU buffers between the gateway and Triton avoid those paths. GPU power, temperature and shared RAM come from the Jetson directly. [Triton 2.49 release](https://github.com/triton-inference-server/server/releases/tag/v2.49.0) · [Triton Jetson notes](https://docs.nvidia.com/deeplearning/triton-inference-server/archives/triton-inference-server-2490/user-guide/docs/user_guide/jetson.html) · [Deployment configuration](../deploy/phase7/README.md)

The initial launcher check found a missing `libb64.so.0d`. The Ubuntu ARM64 package was unpacked into a project-local loader directory. A first model load also discovered that Triton's embedded CPython could import the host's SciPy against the virtual environment's NumPy 2.2.6. The stub now excludes global package directories and applies the validated virtual environment's `.pth` files. Triton tensor replies also needed a Triton-only NumPy 1.26.4 overlay. This keeps the direct worker environment and all installed system packages intact.

## Triton gRPC replay and transport

The first successful Triton replay used the same 24 calls per profile and MAXN mode 0 as the Python worker control. The 48 predictions matched their Phase 6.5 profile references bit for bit. Each deployment kept one version-1 model resident. Triton's repository reported the outgoing version unavailable before the next load.

| Profile | Model mean / p95 (ms) | Loopback RTT mean / p95 (ms) | Gateway minus policy mean (ms) | Serial chunks/s | Board J/chunk |
| --- | ---: | ---: | ---: | ---: | ---: |
| Speed-first | 149.69 / 151.64 | 162.64 / 166.30 | 4.31 | 6.11 | 3.06 |
| Memory-first | 1,562.26 / 1,592.14 | 1,573.52 / 1,603.43 | 3.61 | 0.635 | 17.90 |

| Profile | Load or switch time | Load or switch peak shared RAM | Steady peak shared RAM |
| --- | ---: | ---: | ---: |
| Speed-first from unloaded | 68.16 s | 7,153 MiB | 7,182 MiB |
| Memory-first after speed-first | 37.88 s | 7,179 MiB | 5,820 MiB |

The final unload took 2.93 seconds. The speed and memory workers recorded the same PyTorch allocator peaks as the direct controls. Triton also configured a 256 MiB pinned host pool and a 64 MiB CUDA pool. The higher sampled board peaks cannot be attributed precisely from separately measured runs. The first speed load followed archive extraction and process restart. Loading times depend on cache state. Mean gateway time above the policy rose by 2.36 ms for speed and 1.63 ms for memory relative to the direct worker. Model timing also varied between the runs, especially for memory-first.

The original embedded speed-first policy emitted `free(): invalid pointer` during stub teardown. Triton stayed live, reported the model unloaded, and loaded memory-first successfully. A follow-up then synchronized CUDA, reset the captured graph, and released TensorRT contexts, engines and runtimes in dependency order. Its 12 matched speed predictions stayed exact, and the native teardown warning persisted. The process-isolation follow-up below verifies the fix. [PyTorch graph reset](https://docs.pytorch.org/docs/stable/generated/torch.cuda.CUDAGraph.html) · [TensorRT object lifetimes](https://docs.nvidia.com/deeplearning/tensorrt/latest/architecture/how-trt-works.html)

Thirty idle RPCs used a fixed 399,748-byte observation. On Jetson loopback, average health and observation-probe RTT were 0.73 and 1.49 ms. On the Windows OpenSSH forward, they were 148.61 and 1,067.26 ms, with observation-probe p95 of 1,321.95 ms. The probe validated fields with no model inference. These are round-trip measurements including client and server framing and the SSH route. A later Tailscale status check reported a relay. The larger transfer dominated the latency on the measured route. The Python worker's separate Windows sweep ran during archive transfer and is retained as evidence for those conditions.

## Matched replay with the Python worker control

Each profile used two warm-up calls and 24 measurements across the same 12 Phase 6.5 validation inputs, twice each, at MAXN index 0. The model runner preserves the checkpoint and TensorRT engine hash checks. It synchronizes CUDA around model inference and records preprocessing and postprocessing separately. Cross-profile drift uses eager FP16 as the reference. Same-profile drift checks transport and serving changes.

Both profiles use `HuggingFaceVLA/smolvla_libero` revision `6721902bc4d61e50a3bfdb11dfb4cb626f05d102`. The selective engine manifest used on the Jetson has SHA-256 `102d4240df328cb88ea946263bc2e4cbc95c03999f374a4112384cdd141d9f20`. [Pinned checkpoint](https://huggingface.co/HuggingFaceVLA/smolvla_libero/tree/6721902bc4d61e50a3bfdb11dfb4cb626f05d102)

| Profile | Model mean / p95 (ms) | gRPC RTT mean / p95 (ms) | Gateway minus policy mean (ms) | Serial chunks/s | Board J/chunk | Max change vs same profile |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Speed-first | 147.72 / 149.21 | 157.29 / 158.80 | 1.96 | 6.32 | 2.99 | 0 |
| Memory-first | 1,493.77 / 1,521.87 | 1,503.00 / 1,530.79 | 1.98 | 0.665 | 17.23 | 0 |

Compared with the eager FP16 actions, speed-first measured 0.00622 mean chunk MAE and 0.01958 worst first-action MAE. Both passed the frozen gates. The gateway overhead includes the message conversion, isolated-process hop and output validation. It excludes the policy's own pre/postprocessing. Throughput is the count in the complete serial Jetson measurement window. The energy estimate integrates the sampled VDD_IN rail over that same window.

| Profile | Load or switch time | Peak shared RAM at load or switch | Peak shared RAM in steady state | Steady PyTorch allocated / reserved |
| --- | ---: | ---: | ---: | ---: |
| Speed-first from unloaded | 34.75 s | 6,400 MiB | 6,388 MiB | 1.174 / 1.199 GiB |
| Memory-first after speed-first | 34.16 s | 6,389 MiB | 5,299 MiB | 1.183 / 1.561 GiB |

The memory-first switch peak includes the transition out of speed-first. Switch timings are single observations on the already used board. They end when the checkpoint and plans are initialized and ready for a first request. Warm-up and CUDA Graph capture run after the switch. The final unload took 1.56 seconds, after which the gateway's RSS was about 46 MiB. The speed worker's smaller PyTorch reserve coexists with higher shared memory use because the reserve covers the PyTorch allocator. The earlier Nsight traces capture additional device allocations in the same model path. The Phase 7 gateway exposes board RAM and process counters and avoids adding them to allocator statistics.

## Closed-loop scheduler comparison with the Python worker

The PC ran LIBERO/MuJoCo in WSL. The Jetson predicted actions over gRPC through the Windows OpenSSH relay. The pilot used task 0 in Object and Spatial with initial state 2, seeds 6501 and 6502, execution horizon four, two warm-ups and a 280-step cap. Each synchronous trajectory matched the corresponding Phase 6.5 executed actions exactly. Elapsed time below is from the Jetson service clock.

| Profile and scheduler | Object 6501 | Spatial 6502 | Jetson elapsed Object / Spatial |
| --- | --- | --- | ---: |
| Speed-first synchronous | Success at 151 | Step limit | 40.54 / 72.48 s |
| Speed-first one-step prefetch | Step limit | Step limit | 66.46 / 67.08 s |
| Memory-first synchronous | Success at 137 | Step limit | 82.24 / 167.40 s |
| Memory-first one-step prefetch | Step limit | Step limit | 155.20 / 175.14 s |

Prefetch starts a prediction one simulator step before the next action block and advances the returned action index to account for that age. It can overlap communication and inference with simulator work. It also uses an earlier observation and that observation's seeded noise. The speed-first Spatial pilot ran 5.40 seconds faster with prefetch at the same step count, but prefetch lost Object success on both profiles. Synchronous execution remains the default. The approved archive download overlapped the last memory-first prefetch rollout, so its timing and energy may also reflect background traffic and board work. The pilot is limited to these two scenes.

## Closed loop through Triton

The Triton run repeated Object task 0, initial state 2 and seed 6501 under both profiles and schedulers. The simulator stayed on the PC and executed four actions per replan for up to 280 steps. Startup observations matched the Phase 6.5 hashes. Both synchronous runs reproduced every executed reference action. The table uses the Jetson service clock for elapsed time and integrates the input rail for energy.

| Profile and scheduler | Task outcome | Jetson elapsed (s) | Steps/s | Board J/step | Peak shared RAM (MiB) |
| --- | --- | ---: | ---: | ---: | ---: |
| Speed-first synchronous | Success at 151 | 40.29 | 3.75 | 2.64 | 6,927 |
| Speed-first one-step prefetch | Step limit at 280 | 63.71 | 4.40 | 2.33 | 6,939 |
| Memory-first synchronous | Success at 137 | 82.00 | 1.67 | 6.11 | 5,653 |
| Memory-first one-step prefetch | Step limit at 280 | 162.01 | 1.73 | 5.92 | 5,659 |

Prefetch increased the simulated step rate for both profiles on this Object seed and neither prefetched rollout completed the task. Use synchronous scheduling as the default. With synchronous scheduling, client RTT averaged 932 ms for speed-first and 2,321 ms for memory-first on the WSL relay path. These durations include the model and full transport. The study covers one matched scene on Triton and two on the worker control.

## Protocol and service behavior

The version-1 API carries two RGB images, instruction, state and exact initial noise and returns a verified 50-by-7 action chunk. One inference slot protects each loaded policy and graph. Deadlines, a request-size cap, finite-number checks, lease ownership and monotonic request sequences catch failed or conflicting calls. The gateway measures requests and model switches, reports liveness and readiness, and serves Prometheus-format counters on a separate loopback port. The sampled input-rail reading and GPU temperature reflect the latest measured episode. The SSH tunnel supplies authentication and encryption for the trusted client. [Architecture and walkthrough](learning/PHASE7_EDGE_WALKTHROUGH.md)

## Unload fix and Docker validation

On the physical board, a Torch-only Triton Python stub exited normally under GDB. Adding the TensorRT import to that stub was enough to reproduce `SIGABRT` in `pybind11::finalize_interpreter()` without creating an engine or running inference. The ordered CUDA Graph and TensorRT cleanup attempt had left the abort unchanged. The exact allocator incompatibility inside the bundled extensions remains unidentified.

The speed stub now runs the policy in a fresh Python child process. Triton still owns repository load and unload. The child owns the TensorRT runtime, CUDA Graph, and buffers, and exchanges the existing prediction bytes over a local pipe. The worker synchronizes CUDA and releases the graph and TensorRT objects before exit. The stub joins the worker and checks its exit status. GDB observed a normal stub exit after 12 bitwise-matched speed predictions. Two further native runs switched in opposite orders and verified 48 more bitwise matches without the abort. Memory-first remains embedded in its own Python stub.

Docker validation used NVIDIA's pinned ARM64 image and the host's matching TensorRT 10.3.0.30 stack. The image required `libarchive13` for the Triton Python backend and OpenBLAS with its Fortran runtime for the PyTorch wheel. Those libraries were unpacked under the project directory. The Triton container mounted the host telemetry tools and current power-mode files read-only. It reported MAXN 0 and produced board power and temperature samples. The container's `nvpmodel` prints a device-tree lookup warning while reading the mode successfully. The health check uses the mounted Python interpreter because the image lacks curl. [Pinned image](https://catalog.ngc.nvidia.com/orgs/nvidia/-/containers/l4t-jetpack/r36.4.0/tags) · [Compose instructions](../deploy/phase7/README.md)

The container deployment completed two replay runs in opposite switching orders. All 48 predictions matched their references bit-for-bit. Both model versions unloaded cleanly after each run. The ranges below cover the two observed run means and describe these replay windows.

| Deployment | Speed-first model mean (ms) | Memory-first model mean (ms) |
| --- | ---: | ---: |
| Native Triton with isolated speed worker | 149.80–152.53 | 1,576.93–1,622.86 |
| Docker Compose with isolated speed worker | 147.61–148.35 | 1,584.16–1,602.90 |

The PC simulator then completed the same synchronous Object task through the Docker gateway in 151 steps. Its initial observation and every executed action matched the native Triton reference. The run used seed 6501, initial state 2 and a four-action horizon. It took 72.50 seconds on the Jetson service clock over the SSH route. All 68 tests passed on the physical Jetson. [Hardening measurements](data/phase7-hardening.json)

## Evidence

The original `artifacts/phase7` archive retains 12 rollout videos, step traces, JSON and CSV replays, telemetry, and launch and test logs. The follow-up in `artifacts/phase7-hardening` keeps the Docker rollout, Compose and debugger logs, repeated switching replays, and a separate checksum manifest. Video frame counts match the executed step counts plus the initial frame. [Triton results](data/phase7-edge.json) · [Python worker control](data/phase7-python-control.json) · [Phase 6.5 memory audit](data/phase7-memory-audit.json) · [Reproduction commands](REMOTE_WORKFLOW.md#phase-7-grpc-edge-backend)
