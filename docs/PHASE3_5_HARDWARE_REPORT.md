# Phase 3.5 hardware-aware quantized inference on Jetson Orin NX

## Diagnosing the regression

The board ran Jetson Linux 36.4.7 with CUDA 12.6, Torch 2.8.0, TensorRT 10.3.0, and MAXN mode 0. Nsight Systems 2024.5.4 captured the same warmed chunk in each Phase 3 implementation. The packed traces reload their original model archives. A direct output check confirmed that capture preserved each prediction.

| Trace result for one chunk | FP16 | Packed W8A16 | Packed W4A16 |
| --- | ---: | ---: | ---: |
| Total CUDA kernel launches | 13,783 | 19,576 | 31,162 |
| Kernels in dequantization ranges | 0 | 5,793 | 17,379 |
| CUDA kernel time inside linear ranges | 93.30 ms | 85.88 ms | 84.91 ms |
| GEMM/GEMV-named kernel time inside linear ranges | 87.91 ms | 80.25 ms | 79.28 ms |
| CUDA kernel time in weight reconstruction | 0 ms | 508.79 ms | 743.94 ms |
| Reconstruction kernel time from `.weight` reads | 0 ms | 84.91 ms | 116.58 ms |
| Minimum logical packed-weight and scale reads | 0 GB | 1.77 GB | 0.94 GB |
| Minimum logical dense weight writes | 0 GB | 3.23 GB | 3.23 GB |
| Explicit CUDA copy bytes in the capture | 51.12 MB | 51.12 MB | 51.12 MB |

The extra launches fall inside reconstruction ranges ahead of the FP16 linear calls. The packed path writes a dense temporary and dispatches the original linear, which verifies that this dequantization is unfused. INT4 reduced the packed bytes accessed and tripled the conversion launch count relative to INT8. Logical reads and dense writes omit temporary unpack arrays and later GEMM reads. The CUDA copy record does not capture loads and stores issued by kernels. Therefore these byte counts describe concrete tensor transfers and materializations, with no estimate of achieved DRAM bandwidth for those kernels.

Nsight Compute 2024.3.1 was installed. It returned a privileges warning and empty CSVs for all four counter runs. The current SSH user has no non-interactive sudo access. Nsight Systems GPU metrics also rejected the Orin in this setup, although CUDA and NVTX tracing worked. The study uses measured kernel durations, launch counts, and isolated throughput references to diagnose the bottlenecks. Per-kernel DRAM and SM saturation remain unverified. [JetPack profiling tools](https://docs.nvidia.com/jetson/jetpack/6.2/introduction/index.html)

## Representative GEMM timings

Shapes are `(M,K,N)` and come from the FP16 trace. Each component contributes the two shapes with the largest `calls × M × K × N`. Timings are CUDA-event medians in microseconds over 30 calls after eight warm-ups. Input casts, quantization and output conversion are included where applicable. Nonzero synthetic inputs checked INT4 against a dense BF16 oracle and INT8 against a dequantized integer-product oracle. The largest absolute errors were 0.007813 and 0.000489, respectively.

| Component | Observed shape | Calls/chunk | FP16 | Unfused W4A16 | Fused INT4 + BF16 | Native W8A8 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Vision | 1024, 768, 768 | 96 | 141.7 | 618.8 | 1655.2 | 712.7 |
| Vision | 1024, 768, 3072 | 24 | 782.0 | 1594.4 | 6263.4 | 1599.3 |
| Language prefix | 177, 960, 2560 | 32 | 143.3 | 1295.2 | 1122.5 | 561.7 |
| Language prefix | 177, 2560, 960 | 16 | 142.6 | 1288.1 | 1085.9 | 558.4 |
| Action expert | 50, 720, 2048 | 320 | 108.6 | 764.6 | 325.6 | 556.5 |
| Action expert | 50, 2048, 720 | 160 | 108.7 | 679.3 | 298.9 | 556.1 |

The streamed 64 MiB CUDA copy measured 85.0 GB/s counting reads and writes. A `2048 × 2048 × 2048` FP16 GEMM reached 10.78 TFLOP/s. Their empirical crossover is about 127 operations per byte. The sampled vision GEMMs have an ideal intensity of 279–384 operations per byte. The 768-output projection reached 8.52 TFLOP/s, roughly 79% of the dense reference. This points toward compute pressure for that vision GEMM. The prefix shapes sit near 141 operations per byte and the expert shapes at 46. On the expert shapes, dequantization alone consumed 634–727 µs, close to the full unfused operation, and the trace contains thousands of extra conversion launches. These measurements identify conversion, temporary traffic and dispatch as the regression in the packed expert. They leave exact bandwidth utilization and the reason for the sampled kernels' low utilization unresolved.

FP16 was fastest on every sampled shape. Among the low-bit kernels, the language shapes favored native INT8 and the expert shapes favored fused INT4. This informed the selective plans with FP16 vision and policy projections, including one plan assigning native INT8 to language and fused INT4 to the expert.

## Installed backend checks

TensorRT 10.3 built and ran nine isolated engines using the leading shape in each component. These are `trtexec` median GPU times in microseconds. The timing boundary differs from the PyTorch microbenchmark.

| Shape | TRT FP16 | TRT INT4 weights | TRT W8A8 | INT4 tactic in the engine inspector |
| --- | ---: | ---: | ---: | --- |
| Vision 1024, 768, 768 | 103.91 | 123.65 | 139.80 | Weight conversion followed by FP16 GEMM |
| Language 177, 960, 2560 | 94.07 | 144.20 | 95.22 | Packed INT4 weight and FP16 activation in a single fusion tactic |
| Expert 50, 720, 2048 | 35.98 | 45.33 | 33.06 | Packed INT4 weight and FP16 activation in a single fusion tactic, with K padded to 768 |

All three W8A8 engines used INT8 GEMM with INT32 accumulation, as indicated by the inspected input types and tactic names. TensorRT's expert gate W8A8 time was lower than its FP16 time in isolation. The integrated expert gate pilot tests whether that difference survives the full policy. [TensorRT 10.3 developer guide](https://docs.nvidia.com/deeplearning/tensorrt/archives/tensorrt-1030/pdf/TensorRT-Developer-Guide.pdf)

The mixed ATen policy trace captured 1,120 `tinygemm_m16n8k16_chunk_kernel` launches with `BLayout_TC_int4` (140.96 ms summed CUDA time) and 112 `cutlass_80_tensorop_i16832gemm_s8` launches (5.15 ms). Combined with the nonzero numerical oracles, these confirm BF16 activations with fused packed INT4 weights and signed INT8 multiplication with INT32 accumulation inside the policy. Casts and rescaling outside the GEMMs remain visible in the trace.

| Optional backend | Status on the existing stack |
| --- | --- |
| TensorRT-LLM and TensorRT Edge-LLM | The Python TensorRT-LLM module was absent. The consulted matrices did not establish this exact ARM64, SM 8.7, CUDA 12.6 and TensorRT 10.3 combination for SmolVLA. The Edge-LLM Orin matrix documents a newer stack. [TensorRT-LLM matrix](https://nvidia.github.io/TensorRT-LLM/reference/support-matrix.html), [Edge-LLM matrix](https://github.com/NVIDIA/TensorRT-Edge-LLM/blob/main/docs/source/user_guide/getting_started/support-matrix.md) |
| AWQ, Marlin and ExLlamaV2 | No matching extension was installed or validated on this board. AWQ documents a Jetson path. Marlin documents Ampere requirements and ExLlamaV2 requires an extension built for its software ABI. A compatible build would still need model-specific layout, shape and numerical checks for the vision encoder and denoising expert. [AWQ](https://github.com/mit-han-lab/llm-awq), [Marlin](https://github.com/IST-DASLab/marlin), [ExLlamaV2](https://github.com/turboderp-org/exllamav2) |

## Full-policy results

Four warm-ups and 32 matched measured chunks were used per condition. The FP16 control reproduced the Phase 3 FP16 outputs exactly. Each startup-staged run also reproduced every prediction from its original unfused Phase 3 archive. Policy timing covers the CUDA-synchronized model call. Pipeline timing includes preprocessing and postprocessing through the CPU action array. Archive sizes are decimal MB.

| Condition | Archive (MB) | Policy mean / p95 (ms) | Pipeline mean (ms) | Chunks/s | CUDA peak allocated / reserved (GiB) | Sampled RAM peak (MiB) | Estimated J/chunk |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| FP16 | 900.32 | 818.00 / 825.16 | 820.75 | 1.222 | 0.898 / 0.936 | 5419 | 10.75 |
| Expert fused INT4 | 761.50 | 1000.94 / 1010.84 | 1003.63 | 0.999 | 0.764 / 0.820 | 5250 | 12.73 |
| Language native W8A8 | 743.68 | 873.33 / 879.95 | 876.06 | 1.145 | 0.746 / 1.055 | 5277 | 11.39 |
| Mixed native | 604.87 | 1089.18 / 1103.72 | 1091.92 | 0.918 | 0.611 / 0.926 | 5291 | 13.70 |
| W8 archive, staged FP16 | 573.19 | 825.00 / 835.40 | 827.81 | 1.212 | 0.918 / 1.205 | 5308 | 10.94 |
| W4 archive, staged FP16 | 394.16 | 829.64 / 836.97 | 832.34 | 1.205 | 0.906 / 1.002 | 5329 | 10.92 |

Across the six runs, mean sampled `VDD_IN` ranged from 12.49 to 13.13 W. Peak GPU temperature ranged from 58.69°C to 60.13°C. Energy per chunk integrates the board-level input samples over each measured interval.

| Condition | Full-chunk demo MAE / RMSE | Paired drift MAE / RMSE vs FP16 | Native-packed logical weights in CUDA |
| --- | ---: | ---: | ---: |
| FP16 | 9.93 / 14.78 | 0.00 / 0.00 | 0 |
| Expert fused INT4 | 10.22 / 15.06 | 1.27 / 1.89 | 98,222,080 |
| Language native W8A8 | 9.49 / 13.56 | 2.09 / 3.74 | 157,286,400 |
| Mixed native | 9.77 / 13.81 | 2.52 / 4.29 | 255,508,480 |
| W8 archive, staged FP16 | 9.99 / 14.87 | 0.18 / 0.34 | 0 |
| W4 archive, staged FP16 | 10.47 / 15.38 | 3.02 / 4.69 | 0 |

**For latency and disk size**, the selection rule required drift MAE at most 0.5, mean latency within 5% of FP16, and demonstration RMSE within 5% of FP16. Among qualifying cases the W8 archive was smallest. Staging reduced the historical W8 runtime from 1,231 to 825 ms and added 180 ms of one-time weight restoration after archive load. The CUDA peak returned to roughly dense FP16 levels. W4 staging also removed the eager cost and took 288 ms to restore. Its original rounding still produced 3.02 MAE drift. These startup spans exclude checkpoint construction, archive I/O, and warm-up.

**For packed CUDA residency**, the selection rule used the Phase 2.5 FP32-to-FP16 drift of 2.73 MAE as a ceiling, the same demonstration RMSE bound, and the lowest measured latency. Language-only native W8A8 was fastest among qualifying packed paths and kept 17% less live CUDA allocation than FP16. Its allocator reservation was higher. The mixed kernel plan kept the lowest live CUDA allocation at 0.611 GiB with higher latency. The expert-only fused plan improved on the Phase 3 expert-only W4A16 runtime of 1,606 ms. Neither the measured staging runs nor the native plans established a speedup over the new dense FP16 control. The selection reflects one matched sweep on a small set of demonstrations.

The staging implementation preserves the directly reloadable Phase 3 archive and the original eager reference. It restores the packed weights into ordinary FP16 linears once. The native implementations keep compressed device buffers and leave vision, state/action projections, embeddings and normalization layers in their existing higher precision. The native INT8 path uses a scale per output row and static INT8 activations, so it changes the arithmetic relative to the earlier group-wise weight plus activation Q/DQ experiment.

The additional ATen plans `language-int4`, `both-int4`, and `expert-int8` are experimental CLI options. The end-to-end comparisons cover only the configurations in the table and the separate TensorRT pilot.

### TensorRT expert gate pilot

A separate full-policy run substituted TensorRT W8A8 in the 16 expert MLP gate projections, covering 23.59 million weights at fixed batch size one and 50 tokens. It used the independent activation calibration and quantized each output row of the gate weights. Each engine passed a model-weight numerical check against an INT32 oracle. Nsight Systems captured 160 launches of the TensorRT `sm80_xmma_gemm_i8f32_i8i32` tactic per policy chunk, totaling 5.15 ms. TensorRT consumed the Torch CUDA buffers on the current stream. FP32 input and output buffers, conversion back to FP16, and multiple engine enqueues were included in the full-policy timing.

On the same 32 windows, the mean was **888.64 ms** (p95 **904.56 ms**, **1.125 chunks/s**), with drift MAE **0.038** and RMSE **0.057**. Demonstration MAE and RMSE were **9.92** and **14.77**. The archive with serialized engines occupied **877.52 MB**. The Torch allocator peaked at **0.852 GiB** live, and sampled system RAM peaked at **7,014 MiB**. The Torch allocator cannot count TensorRT-owned allocations. Mean sampled board input power was **12.71 W**, peak GPU temperature was **58.94°C**, and estimated energy was **11.40 J/chunk**. The pilot increased end-to-end latency by **8.6%** versus FP16 despite using a fast GEMM. It stayed separate from the main selection because it changes only expert gates and uses a different runtime allocator.

## Evaluation audit and LIBERO feasibility

The workload is `lerobot/smolvla_base` at `d9f33c94a60fb382c90dea2164c96845bd955e28` on `lerobot/svla_so100_pickplace` at `87169e502b742f989b96c952bff7af55e248d467` in LeRobot dataset format v2.1. The robot is SO-100, with top and wrist cameras. State and absolute action each have six values in this order: shoulder pan, shoulder lift, elbow flex, wrist flex, wrist roll and gripper. The first five match the legacy `360/4096` degree grid. The gripper stays in its native recorded scale. Each prediction covers actions `t` through `t+49` at 30 Hz. Normalization uses episodes 3–9 and INT8 activation calibration uses 11, 21, 31 and 41. [Pinned model](https://huggingface.co/lerobot/smolvla_base/tree/d9f33c94a60fb382c90dea2164c96845bd955e28), [pinned dataset](https://huggingface.co/datasets/lerobot/svla_so100_pickplace/tree/87169e502b742f989b96c952bff7af55e248d467), [Phase 2.5 unit audit](PHASE2_5_BENCHMARK_REPORT.md#compatibility-and-alignment)

| Episode | Measurement starts |
| --- | --- |
| 10 | 34, 69, 104, 139, 174, 209, 244, 279 |
| 20 | 35, 70, 105, 140, 175, 210, 245, 280 |
| 30 | 40, 81, 122, 163, 204, 245, 286, 327 |
| 40 | 47, 94, 141, 188, 235, 282, 329, 376 |

All full runs share the recorded targets, model and data hashes, and per-window initial action-noise hash. Ground-truth MAE/RMSE measure distance from the recorded actions. Drift measures distance from the paired FP16 prediction. A drift can reduce ground-truth error on some windows without demonstrating a better policy. These are open-loop results on four episodes.

A future closed-loop LIBERO setup can run MuJoCo on a separate host and send observations to a Jetson policy endpoint. The inspected `lerobot/smolvla_libero` revision `1611e7bf8e0769ca05e39c7604fdee32a96dd82d` declares two RGB views, an 8-dimensional state, a 7-dimensional action, a 50-step predicted chunk and a 10-step execution setting. Its published processor metadata matches those dimensions. The SO-100 adapter uses six-dimensional absolute motor commands, so a LIBERO run needs the checkpoint's Panda observation and delta-action contract, including the simulator's camera mapping, normalization and gripper convention. The weights were not downloaded for this phase. [LIBERO checkpoint metadata](https://huggingface.co/lerobot/smolvla_libero/tree/1611e7bf8e0769ca05e39c7604fdee32a96dd82d), [LeRobot 0.4.4 LIBERO guide](https://huggingface.co/docs/lerobot/v0.4.4/libero)

The Jetson environment has no `libero`, `mujoco` or `grpc` module. A later integration would first reproduce a local LIBERO policy rollout in a separate simulator environment. Then it could compare action tensors for deterministic observations across the chosen transport, before measuring seeded task success, failures, response time and action-queue age under closed-loop feedback. The current LeRobot simulation/remote API is newer than the pinned 0.4.4 environment. An end-to-end transport and simulator rollout remain unverified. [Current LeRobot simulation documentation](https://huggingface.co/docs/lerobot/simulation)

## Evidence and reproduction

The local and Jetson copies under `artifacts/phase35/` contain per-trial latency and per-dimension quality data, tegrastats samples, microbenchmark samples, TensorRT layer inventories and tool logs, and the raw Nsight reports with SQLite exports. `comparison.json` and `variants.csv` pair each main run with the control. The 107-file `SHA256SUMS` manifest covers the copied evidence and the archive receipts. Model archives are retained on the Jetson. The raw files are Git-ignored because tool logs and manifests can contain local paths. [Remote workflow](REMOTE_WORKFLOW.md#phase-35-hardware-aware-inference)

All 31 tests passed on the Jetson, including the SM 8.7 known-answer test. Windows passed the 30 portable tests and skipped that target-specific check. The paired verification checked 224 finite `50 × 6` action arrays across all seven measured conditions and reconciled the original and newly written archive receipts.
