# Phase 6 TensorRT and native INT8 on Jetson

## Environment and fixed benchmark track

The board ran Jetson Linux 36.4.7, CUDA 12.6, TensorRT 10.3.0 and PyTorch 2.8.0 in MAXN mode 0. The system TensorRT bindings were loaded after the existing isolated environment on the Python import path. ONNX 1.18.0 was installed in a project-local dependency directory from its 17.4 MB aarch64 wheel. The tests and serving path did not need a system package change. Nsight Systems 2024.5.4 captured CUDA work from the same process used for offline policy inference. [TensorRT 10.3 release notes](https://docs.nvidia.com/deeplearning/tensorrt/10.x.x/getting-started/release-notes-10/10.3.0.html)

The LIBERO policy is `HuggingFaceVLA/smolvla_libero` at revision `6721902bc4d61e50a3bfdb11dfb4cb626f05d102`, with 604,934,176 parameters. The policy asset and its exact input, action and normalization contract come from Phase 5. The experiments below use only this Panda/LIBERO track. [Phase 5 checkpoint and normalization](PHASE5_LIBERO_REPORT.md)

## Export and FP16 control

Jetson exported three opset-19 graphs with the PyTorch 2.8 TorchScript ONNX exporter. The graph entry points are the vision encoder and connector (one camera per call), the language prefix and KV cache, and one action-expert denoising step. The two 64-token camera streams, 48 prompt slots and a state token give 177 prefix tokens. The expert reuses 64 key/value buffers from the prefix and updates the 50 × 32 latent across ten calls. PyTorch handles the interface state projection, fixed position and mask geometry and the Euler update. The action and time projections are inside the expert engine in FP16.

The initial vision graph failed parser validation because the 10.3 `Range` importer rejects FP16 endpoints. The replacement uses original positional IDs extracted from the all-valid fixed image geometry and verifies the upstream vision output exactly before export. All three FP16 component engines then serialized and reloaded on the physical board. The FP16 engines showed no TF32-named tactics in their inspector output.

## Calibration, validation and evaluation

Calibration uses task 1 of `libero_object` (init 3, seed 5101), task 1 of `libero_spatial` (init 4, seed 5102) and task 0 of `libero_goal` (init 5, seed 5103). Validation uses task 2 of `libero_object` (init 6, seed 6101) and task 2 of `libero_spatial` (init 7, seed 6102). The short live rollouts record observations at steps 0, 4, 8, 12, 16 and 20. Validation supplies 12 matched action chunks, after two unmeasured warm-up calls, with identical observation and noise bytes across runtimes.

The selection gate requires mean chunk MAE ≤ 0.04 and worst per-observation first-action MAE ≤ 0.04 in normalized controller coordinates. This gate filters candidates for the closed-loop pilot. A two-arm speed comparison should use the same task, init index, seed, action execution horizon and denoising schedule. The held-out closed-loop cases are object 0 at init 0/seed 43 and init 1/seed 44, and spatial 0 at init 0/seed 42. The evaluation uses up to 280 steps and replans after four actions. The separate horizon audit holds scene and runtime fixed and changes when the simulator requests another chunk. [Walkthrough](learning/PHASE6_TENSORRT_WALKTHROUGH.md)

## Matched Jetson validation

| Runtime | Denoising steps | Model mean / p50 / p95 | Chunks/s | Chunk MAE | Worst first-action MAE |
| --- | ---: | ---: | ---: | ---: | ---: |
| PyTorch FP16 | 10 | 1,492.88 / 1,490.75 / 1,520.45 ms | 0.67 | Control | Control |
| TensorRT FP16 | 10 | 226.17 / 226.06 / 227.85 ms | 4.42 | 0.00066 | 0.00178 |
| Selective W8A8 | 10 | 221.18 / 221.15 / 221.88 ms | 4.52 | 0.00139 | 0.00256 |
| Maximum-coverage W8A8 | 10 | 188.83 / 188.79 / 189.21 ms | 5.30 | 0.08054 | 0.13637 |

TensorRT FP16 supplied a 6.60× model speedup over eager PyTorch at the same ten flow updates. Selective W8A8 removed a further 2.2% of the TensorRT time on this 12-input pass. Maximum-coverage W8A8 ran 16.5% faster than TensorRT FP16 and exceeded both drift limits. Model timings include CUDA synchronization and the whole policy prediction path inside the preprocessing and denormalization boundary.

| Runtime | Peak sampled RAM | Torch CUDA allocated / reserved | Mean board power | Estimated board energy/chunk |
| --- | ---: | ---: | ---: | ---: |
| PyTorch FP16 | 5,224 MiB | 1.18 / 1.56 GiB | 11.67 W | 17.49 J |
| TensorRT FP16 | 6,187 MiB | 1.17 / 1.56 GiB | 18.26 W | 4.22 J |
| Selective W8A8 | 6,045 MiB | 1.17 / 1.56 GiB | 18.19 W | 4.12 J |
| Maximum-coverage W8A8 | 5,877 MiB | 1.17 / 1.56 GiB | 16.74 W | 3.24 J |

The Torch allocator cannot see allocations made by TensorRT. The engine manifests record non-Torch context memory separately. This implementation keeps the PyTorch weights loaded while using TensorRT for the exported stages. Higher sampled system RAM therefore includes the cost of the additional engine contexts and weights. Energy estimates integrate the board's 100 ms nominal input-rail samples over the measurement window.

## Native INT8 coverage

| Plan and component | Requested and matched ONNX operators | Native INT8 engine layers | INT8 weight parameters |
| --- | ---: | ---: | ---: |
| Selective expert | 96 / 96 | 96 | 58,982,400 |
| Maximum vision | 72 / 72 | 48 | 84,934,656 |
| Maximum prefix | 219 / 219 | 219 | 305,356,800 |
| Maximum expert | 224 / 224 | 224 | 96,665,600 |

The inspector verified two INT8 inputs and an integer-accumulation tactic for each reported native layer. Vision merges some attention projections, which reduces the layer count after compilation. The selective plan covers 9.75% of model parameters and uses the FP16 prefix and vision plans. The maximum plan covers 80.50% and leaves the token lookup, state and action interface work, vision patch convolution, attention score arithmetic, normalization and other floating-point operators outside the selected INT8 linears. The maximum build serialized all three components.

The three serialized TensorRT plans totaled 1,010.42 MB in FP16, 962.80 MB for selective W8A8 and 571.56 MB for maximum coverage. Those files are additive to the checkpoint that is still loaded in this prototype. The corresponding reported TensorRT context sizes totaled 164.37, 164.14 and 135.88 MB.

| Warmed Nsight capture | CUDA launches | INT8 GEMM launches | All kernel time | Verified INT8 GEMM time |
| --- | ---: | ---: | ---: | ---: |
| PyTorch FP16 | 26,384 | 0 | 322.51 ms | 0.00 ms |
| TensorRT FP16 | 7,129 | 0 | 183.82 ms | 0.00 ms |
| Selective W8A8 | 6,809 | 960 | 178.55 ms | 18.13 ms (10.2%) |
| Maximum-coverage W8A8 | 7,865 | 2,555 | 151.66 ms | 63.56 ms (41.9%) |

Nsight captured one extra warmed chunk per runtime using the same validation observation. The table sums CUDA kernel durations. These durations differ from host elapsed time and include overlap where kernels overlap. The INT8 counts follow the signed input and INT32 accumulation tactic names and match the engine-verified operator counts after multiplying each component by its call count per chunk. The four captures also check that tracing leaves the warmed output unchanged.

## Independent runtime experiments

Static PyTorch flow with the same 177-token prefix averaged 1,476.49 ms, with chunk MAE 0.00016. This control tests the partitioning and padding without TensorRT. The full-policy CUDA Graph attempt failed on both eager PyTorch and TensorRT. PyTorch failed in the vision mask path, while the TensorRT path reached the prefix embedding scalar creation before CUDA invalidated capture. Capturing only the static ten-step TensorRT expert integration succeeded with the prefix left eager. Mean inference fell from 226.17 to 181.43 ms, a 19.8% reduction, and all 4,200 action values across the 12 observations exactly matched uncaptured TensorRT FP16. The captured run averaged 3.64 J per chunk.

Reducing the TensorRT FP16 Euler schedule from ten to five steps lowered mean validation inference from 226.17 to 171.51 ms, a 24.2% reduction. The observed mean chunk MAE was 0.00633 and worst first-action MAE was 0.01787. This passed the drift gate and uses a separate same-seed closed-loop comparison. The artifact uses the same FP16 plans and a different integration schedule.

## Action execution horizon

Phase 5 ran the checkpoint's default one-action execution setting, although each prediction already contains 50 actions. Phase 6's rollout records the chunk start and the offset used at every physics step. It asks for a prediction only when the chosen horizon is consumed and checks the success predicate after each action. The pilot replays Object 0 at seed 43 and init 0 on the ten-step TensorRT FP16 runtime, with the same 80-step cap.

| Actions per inference | Executed steps | Model calls | Jetson service time | Actual steps/s | Board energy |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 80 | 80 | 27.89 s | 2.87 | 435.52 J |
| 4 | 80 | 20 | 10.17 s | 7.87 | 137.67 J |
| 10 | 80 | 8 | 7.20 s | 11.12 | 82.11 J |

The pilot ended at the 80-step cap for all three horizons. The measurements show the inference-call and energy savings for this fixed window. Longer chunks increase the time between policy updates. The full evaluation below uses horizon four on all compared runtimes.

## Matched closed-loop results

Each cell shows the task outcome, executed steps and elapsed time from the Jetson service clock. The service window starts after the warm-up calls and includes client transport, simulation and video submission between inference requests. The WSL timers stay in the raw files for inspection, with the clock discrepancy documented in Phase 5. [Phase 5 clock check](PHASE5_LIBERO_REPORT.md#windows-clock-transport-check)

| Runtime | Object 0, seed 43 | Object 0, seed 44 | Spatial 0, seed 42 |
| --- | --- | --- | --- |
| PyTorch FP16, 10 updates | Success · 155 steps · 73.16 s | Limit · 280 steps · 124.78 s | Success · 68 steps · 36.07 s |
| TensorRT FP16, 10 updates | Success · 142 steps · 21.09 s | Limit · 280 steps · 41.37 s | Success · 67 steps · 16.84 s |
| Selective W8A8, 10 updates | Success · 169 steps · 23.67 s | Success · 172 steps · 24.71 s | Success · 68 steps · 14.63 s |
| TensorRT FP16, 5 updates | Success · 130 steps · 20.27 s | Success · 173 steps · 23.49 s | Success · 69 steps · 17.31 s |
| TensorRT FP16, expert graph, 10 updates | Success · 142 steps · 21.06 s | Limit · 280 steps · 33.65 s | Success · 67 steps · 15.43 s |

| Runtime | Task successes | Mean inference per call | Actual steps/s | Peak sampled RAM | Peak Torch CUDA allocated / reserved | Mean board input | Board energy per step |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| PyTorch FP16 | 2/3 | 1,493.93 ms | 2.15 | 5,435 MiB | 1.18 / 1.56 GiB | 10.95 W | 5.10 J |
| TensorRT FP16 | 2/3 | 226.64 ms | 6.17 | 6,427 MiB | 1.17 / 1.56 GiB | 12.32 W | 2.00 J |
| Selective W8A8 | 3/3 | 220.30 ms | 6.49 | 6,561 MiB | 1.17 / 1.56 GiB | 12.46 W | 1.92 J |
| TensorRT FP16, 5 updates | 3/3 | 169.57 ms | 6.09 | 6,713 MiB | 1.17 / 1.56 GiB | 11.68 W | 1.92 J |
| TensorRT FP16, expert graph | 2/3 | 181.16 ms | 6.97 | 6,763 MiB | 1.17 / 1.20 GiB | 12.71 W | 1.82 J |

The aggregate model mean weights each call equally. Step rate and joules per step divide total executed steps or energy by the corresponding summed denominators across all three episodes. Board power weights each episode's sample mean by its duration. The same runtime settings launched one isolated service at a time.

Ten-step TensorRT FP16 raised the simulator step rate by 2.11–3.18× across the three matched cases relative to PyTorch. Expert-only graph replay preserved every predicted chunk, executed action and task outcome of uncaptured TensorRT across the three episodes. It improved aggregate rate by 13% and used about 9% less board energy per simulator step. Selective W8A8 and five-step FP16 solved the seed-44 case in this pilot. Later observations differed because the trajectories responded to each policy's actions. The three trials establish a deployment result for these cases. General success rates or claims of improved action quality would require more cases. The short calibration clips primarily cover early motion, which limits conclusions about maximum W8A8 coverage during later contacts.

## Reproducible evidence

`artifacts/phase6/jetson-evidence` contains build, compatibility and serving logs, engine layer inventories and checksums, activation ranges, per-call JSON/CSV, and raw Nsight reports and SQLite exports. The serialized plans and ONNX graphs stay on the Jetson. The local `closed-*` directories contain the videos, full step traces, initial observation bytes, and raw board-telemetry CSV. Use `audit.json`, `closed-comparison.json`, `horizon-comparison.json` and `SHA256SUMS` to verify the reported measurements. All 18 rollout videos had the expected frame counts. All 268 Phase 6 evidence checksums verified. The complete Jetson suite passed 51 tests and the isolated environment passed `pip check`. [Reproduction commands](REMOTE_WORKFLOW.md#phase-6-tensorrt-libero)
