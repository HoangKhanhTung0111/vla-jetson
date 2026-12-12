# Phase 6.5 LIBERO Pareto analysis

**Validated on Jetson Orin NX 16GB.** The board completed 33 timing sessions, 22 startup-to-steady-state allocation traces, two bounded W4A16 microbenchmark builds and 16 closed-loop episodes. The archived Phase 6 reference remains below. [Phase 6 report](PHASE6_TENSORRT_REPORT.md)

All 58 tests passed on the Jetson, and `pip check` reported no broken requirements. All 16 rollout videos had the expected frame counts. The 387 Phase 6.5 evidence checksums and 596 earlier archived checksums verified.

## Repeated Jetson timing results

Each configuration ran 36 measured chunks across three fresh processes in MAXN mode 0. The table uses the median of the three round means and the pooled p95. All three PyTorch controls returned identical actions for the 12 matched inputs. The energy estimate integrates the sampled Jetson board input rail.

| Configuration | Latency / p95 (ms) | Timing-pass peak board RAM (MiB) | Board J/chunk | Mean chunk MAE | Worst first-action MAE |
| --- | ---: | ---: | ---: | ---: | ---: |
| PyTorch FP16 | 1,492.96 / 1,538.21 | 6,149 | 17.23 | 0.00000 | 0.00000 |
| PyTorch static FP16 | 1,476.63 / 1,493.12 | 6,275 | 17.20 | 0.00016 | 0.00030 |
| TensorRT FP16 | 226.89 / 227.77 | 7,253 | 4.19 | 0.00066 | 0.00178 |
| Selective W8A8 | 220.56 / 223.23 | 7,278 | 4.07 | 0.00139 | 0.00256 |
| Maximum W8A8 | 188.16 / 189.85 | 7,117 | 3.26 | 0.08054 | 0.13637 |
| FP16 + expert graph | 181.70 / 182.35 | 7,345 | 3.60 | 0.00066 | 0.00178 |
| FP16 + five updates | 169.93 / 171.31 | 7,198 | 3.19 | 0.00633 | 0.01787 |
| FP16 + expert graph + five updates | 148.87 / 151.41 | 7,158 | 2.95 | 0.00633 | 0.01787 |
| Selective W8A8 + expert graph | 178.98 / 180.07 | 7,442 | 3.47 | 0.00139 | 0.00256 |
| Selective W8A8 + five updates | 167.83 / 171.53 | 7,316 | 3.18 | 0.00622 | 0.01958 |
| Selective W8A8 + expert graph + five updates | 146.66 / 147.56 | 7,251 | 2.85 | 0.00622 | 0.01958 |

The four combined variants passed both frozen drift limits. Maximum W8A8 exceeded both. Graph replay preserved the drift values for each matched uncaptured schedule, and changing the schedule from ten to five updates produced a measurable difference in the actions. Board-RAM peaks describe the whole system, including background occupancy, which differed from the Phase 6 session.

The speed gains overlap. In selective W8A8, graph replay alone saved 41.58 ms and halving the update count alone saved 52.73 ms. Together they saved 73.90 ms. With five updates there are fewer launches left for graph replay to remove. The FP16 runs show the same pattern.

## Loading and steady-state memory

The device produced two valid allocation traces for each configuration. This table takes the higher peak at each stage. The board columns come from the profiled runs. The timing table above gives the board peak from the unprofiled inference sessions.

| Configuration | Engine / deployment (GB) | CUDA engine load (GiB) | CUDA startup / steady (GiB) | Board startup / steady (MiB) |
| --- | ---: | ---: | ---: | ---: |
| PyTorch FP16 | 0 / 1.22 | — | 1.569 / 1.569 | 6,571 / 6,579 |
| PyTorch static FP16 | 0 / 1.22 | — | 1.569 / 1.569 | 6,408 / 6,402 |
| TensorRT FP16 | 1.01 / 2.23 | 2.648 | 2.656 / 2.656 | 7,216 / 7,295 |
| Selective W8A8 | 0.96 / 2.19 | 2.594 | 2.602 / 2.602 | 7,407 / 7,445 |
| Maximum W8A8 | 0.57 / 1.79 | 2.171 | 2.179 / 2.179 | 7,290 / 7,356 |
| FP16 + expert graph | 1.01 / 2.23 | 2.648 | 2.658 / 2.295 | 7,327 / 7,349 |
| FP16 + five updates | 1.01 / 2.23 | 2.648 | 2.656 / 2.656 | 7,259 / 7,304 |
| FP16 + expert graph + five updates | 1.01 / 2.23 | 2.648 | 2.658 / 2.295 | 7,427 / 7,439 |
| Selective W8A8 + expert graph | 0.96 / 2.19 | 2.594 | 2.604 / 2.240 | 7,388 / 7,399 |
| Selective W8A8 + five updates | 0.96 / 2.19 | 2.594 | 2.602 / 2.602 | 7,451 / 7,464 |
| Selective W8A8 + expert graph + five updates | 0.96 / 2.19 | 2.594 | 2.604 / 2.240 | 7,570 / 7,571 |

The checkpoints alone peaked around 1.56 GiB of live CUDA allocations. Engine loading raised the FP16 steady allocation to 2.66 GiB before graph capture. Graph replay then reduced steady-state CUDA use. The installed PyTorch capture entry calls `torch.cuda.empty_cache()`. Its reserve fell from 1.56 to 1.20 GiB in the graph traces, consistent with the reduction in total traced allocation. Startup still needs headroom for the load and warm-up peak, including the transient graph setup.

## Offline frontier

Five qualifying points are nondominated at the measured resolution. Eager and static PyTorch trade latency for the smallest disk and CUDA footprints. Static was 16.3 ms faster, while eager used 126 MiB less sampled board RAM in the timing runs. The two graph-plus-five configurations trade a small FP16 board RAM advantage against the W8A8 configuration's lower traced CUDA footprint, storage, latency and energy. Ten-update selective W8A8 with graph replay also lands on the exact frontier because its traced CUDA peak was 1,188 bytes lower than its five-update counterpart. That difference offers little practical memory headroom. Maximum W8A8 passed execution and memory checks but missed the action quality gate.

## Additional matched LIBERO episodes

Each cell reports the observed outcome, executed steps and Jetson service elapsed time. Every configuration used the same four-action horizon, input at episode start and initial-noise schedule.

| Configuration | Object 6501 | Spatial 6502 | Object 6503 | Spatial 6504 | Steps/s | Board J/step |
| --- | --- | --- | --- | --- | ---: | ---: |
| PyTorch FP16 | Success · 137 · 80.54 s | Limit · 280 · 181.95 s | Success · 155 · 91.76 s | Limit · 280 · 170.83 s | 1.62 | 6.21 |
| TensorRT FP16 | Success · 148 · 37.76 s | Limit · 280 · 77.69 s | Success · 157 · 38.31 s | Limit · 280 · 77.47 s | 3.74 | 2.78 |
| FP16 + expert graph + five updates | Success · 152 · 30.93 s | Limit · 280 · 73.52 s | Success · 193 · 42.67 s | Limit · 280 · 68.14 s | 4.20 | 2.41 |
| Selective W8A8 + expert graph + five updates | Success · 151 · 36.95 s | Limit · 280 · 67.15 s | Success · 155 · 29.57 s | Limit · 280 · 71.47 s | 4.22 | 2.40 |

Every configuration succeeded on the same two of four cases. The individual 95% Wilson intervals span 15.0–85.0%, so the additional trials establish matched outcomes on these scenes and leave suite-wide success uncertain. The fastest combination delivered 2.60× the aggregate PyTorch step rate and used 61% less board energy per step. Its 146.66 ms model latency was only 2.21 ms below FP16 with graph and five updates, and their loop rates were close. Peak sampled closed-loop board RAM was 5,632 MiB for PyTorch, 6,431 MiB for TensorRT FP16, 6,471 MiB for FP16 graph plus five and 6,867 MiB for selective W8A8 graph plus five.

![Phase 6.5 Pareto plots for runtime memory, action drift, closed-loop success and energy](media/phase65-pareto.svg)

## Deployment frontier and profiles

Three of the four configurations with matched task results are nondominated. Eager PyTorch has the lowest board RAM, traced CUDA peak and storage. The FP16 graph-plus-five configuration retains a 93 MiB lower unprofiled board-RAM peak than the selective W8A8 equivalent. The selective combination has lower latency, energy, traced CUDA peak and storage. Both combinations dominate plain TensorRT FP16 on the measured objectives. The static PyTorch and ten-update selective graph rows retain their offline frontier membership and have no additional rollouts in this comparison. [Measured plot data](data/phase65-final.json)

| Profile | Configuration | Why it qualifies |
| --- | --- | --- |
| Speed-first | Selective W8A8 + expert CUDA Graph + five updates | 146.66 ms/chunk, 2.85 J/chunk and 4.22 simulator steps/s. Its tracked peak is 2.604 GiB at startup and 2.240 GiB in steady state. |
| Memory-first | Eager PyTorch FP16 | 1.569 GiB traced CUDA peak, 6,149 MiB sampled board peak in the timing pass and 1.22 GB deployable storage. |
| Balanced | Eager PyTorch FP16 | All three frontier points tie on their largest normalized deficit. Eager PyTorch wins the sum-of-deficits tie-break because it leads on all three footprint objectives and ties on task success. This choice accepts 1,492.96 ms/chunk. |

## TensorRT W4A16 probe

With TensorRT 10.3 at optimization level 1, the inspector showed an INT4 weight dequantization layer followed by a half-precision GEMM. It took 41.65 µs versus 28.47 µs for padded FP16. The optimization-level 3 build used a single fused `sm80_xmma_gemm_f16f16…by_fusion_tactic` layer with the original half activation and packed INT4 weights. That ran at 33.14 µs versus 28.67 µs for the equally padded FP16 control. The fused plan used 453,980 bytes versus 1,339,532 bytes for padded FP16 and ran 15.6% slower. The probe covers this one `[50, 480, 1280]` expert shape with synthetic inputs. It supplies storage and kernel evidence for that shape, while the deployment frontier uses full-policy measurements.

## Raw evidence

The local `artifacts/phase65` directory holds per-round JSON/CSV, Nsight reports and SQLite allocation events, both W4A16 build receipts and inspector logs, full 16-episode traces and videos, `closed-comparison.json`, `final.json` and the verified `SHA256SUMS`. The Jetson retains the original measurement runs. The public JSON carries the values used in the plots. [Reproduction commands](REMOTE_WORKFLOW.md#phase-65-libero-pareto-analysis)

## Historical reference

These rows use the same 12 Phase 6 validation observations and noise. Each row reports one measured session. Board RAM is the sampled whole-system peak during the offline inference benchmark. Success counts come from the separate three-episode, four-action closed-loop pilot. A dash indicates an unavailable measurement. Deployment storage counts the checkpoint, preprocessing and tokenizer files, and the engine plans required by the existing runtime. The recorded plan lengths include FP16 fallback plans for selective W8A8.

| Phase 6 configuration | Mean per chunk | Shared board RAM | Plans / deployment storage | Board energy per chunk | Chunk MAE | Pilot successes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| PyTorch FP16 | 1,492.88 ms | 5,224 MiB | 0 / 1.22 GB | 17.49 J | 0.00000 | 2/3 |
| PyTorch static FP16 | 1,476.49 ms | 5,081 MiB | 0 / 1.22 GB | 17.48 J | 0.00016 | — |
| TensorRT FP16 | 226.17 ms | 6,187 MiB | 1.01 / 2.23 GB | 4.22 J | 0.00066 | 2/3 |
| Selective W8A8 | 221.18 ms | 6,045 MiB | 0.96 / 2.19 GB | 4.12 J | 0.00139 | 3/3 |
| Maximum W8A8 | 188.83 ms | 5,877 MiB | 0.57 / 1.79 GB | 3.24 J | 0.08054 | — |
| TensorRT FP16 + expert graph | 181.43 ms | 6,648 MiB | 1.01 / 2.23 GB | 3.64 J | 0.00066 | 2/3 |
| TensorRT FP16 + five steps | 171.51 ms | 6,258 MiB | 1.01 / 2.23 GB | 3.30 J | 0.00633 | 3/3 |

![Four pairwise plots from the measured Phase 6 runs](media/phase65-phase6-reference.svg)

Static PyTorch trades latency for the smallest sampled offline board footprint. Five-step FP16 offers the shortest inference latency and the lowest board energy among runs that passed both drift limits. Selective W8A8 uses less RAM and storage than the faster qualifying TensorRT configurations. In the closed-loop memory plot, PyTorch has a smaller sampled board footprint, while selective W8A8 achieved the higher pilot success count. Graph replay kept action drift as low as TensorRT FP16 at lower latency. Maximum W8A8 exceeded the frozen drift limits. The memory panels use shared board RAM because the Phase 6 traces lack process CUDA allocation lifetimes through loading and execution.

The published JSON contains the measured inputs to all four reference plots, including explicit nulls for CUDA allocation and startup values. Run `python -m scripts.plot_phase65 --input docs/data/phase65-phase6-reference.json --output reference.svg` in the existing Matplotlib environment to recreate the figure. [Reference plot data](data/phase65-phase6-reference.json)

### Reference deployment choices

| Profile | Starting configuration | Evidence from Phase 6 |
| --- | --- | --- |
| Speed-first | TensorRT FP16, five denoising steps | 171.51 ms per chunk and 3/3 pilot successes. Expert graph with ten steps had the highest measured closed-loop rate at 6.97 steps/s. |
| Memory-first | PyTorch FP16 | 5,224 MiB sampled and the smallest deployment package among configurations with matched closed-loop results. The static PyTorch run sampled 5,081 MiB. |
| Balanced | Selective native W8A8, ten denoising steps | 221.18 ms, 4.12 J per chunk, 6,045 MiB sampled and 3/3 pilot successes. |

These are the historical starting choices from the three Phase 6 episodes. The Phase 6.5 profiles above use the repeated measurements and the additional matched cases.

## Matched protocol

- The matrix repeats seven measured Phase 6 settings and adds FP16 graph with five steps, selective W8A8 graph, selective W8A8 five steps, and selective W8A8 graph with five steps. The earlier full-policy graph failures remain documented in Phase 6.
- Three fresh-process rounds use the same 12 validation observations and noise, two warm-ups per process and MAXN index 0. The schedule puts the fresh PyTorch control first, then rotates the remaining candidates with a fixed random seed. Ranking uses the median of the per-round latency means, pooled p95, and integrated board joules per chunk. The raw JSON carries per-input actions and CSV latencies.
- Mean chunk MAE ≤ 0.04 and worst first-action MAE ≤ 0.04 are the original limits in normalized LIBERO controller coordinates. The W8A8 calibration data remains separate. The pipeline checks observation and noise hashes and recomputes drift against the fresh PyTorch control.
- Four new closed-loop cases use task 0 in object and spatial, initial states 2 and 3, and seeds 6501 to 6504. Every case executes up to four actions per request within a 280-step limit. The offline profile candidates, both controls and the fastest qualifying TensorRT FP16 configuration use these same cases. Adding the fastest FP16 configuration gives a matched comparison against the fastest quantized combination. The selector uses success only after this evaluation.
- The W4A16 probe uses one LIBERO expert gate shape, `[50, 480, 1280]` in M/K/N order. A zero-padded K=512 FP16 control isolates padding. The probe looks for packed INT4 weights and a half activation input in one inspected GEMM and runs the plan through `trtexec`. Its synthetic GEMM timing stays outside the policy ranking. [TensorRT weight-only quantization](https://docs.nvidia.com/deeplearning/tensorrt/10.x.x/inference-library/work-quantized-types.html)

## How memory enters the frontier

Two separate Nsight Systems runs per configuration capture the process from startup and use NVTX ranges for idle, checkpoint load, engine load, warm-up and steady state. The audit tracks addresses and live device allocation sizes across ranges, including TensorRT allocations visible in the CUDA trace, and retains the higher peak per stage. Host-pageable and pinned-host events stay outside the device subtotal. The checker rejects incomplete traces and verifies that the captured steady-state peak covers Torch's reserved bytes. Torch counters and CUDA driver free bytes are cross-checks. Unused CUDA pool space and firmware costs may be visible only in the board footprint. [Nsight allocation tracking](https://docs.nvidia.com/nsight-systems/UserGuide/index.html), [TensorRT runtime memory](https://developer.nvidia.com/docs/drive/drive-os/7.0.3/public/drive-os-tensorrt-developer-guide/how-trt-works.html)

Jetson CPU and GPU share physical DRAM. Each stage reports separately sampled `tegrastats` board RAM. Adding traced CUDA or Torch allocator bytes to that total would count shared pages twice. Sampling can miss brief spikes. The startup peak covers checkpoint and engine loading as well as the first warmed calls and graph capture. Plan sizes describe disk storage independently. [CUDA for Tegra memory architecture](https://docs.nvidia.com/cuda/archive/11.4.4/pdf/CUDA-for-Tegra-AppNote.pdf)

A qualifying point is dominated when another measured configuration is at least as good on every objective and strictly better on one. The offline frontier uses latency, sampled board RAM, traced CUDA allocation peak, deployable bytes and board energy. The final frontier adds the matched task failure rate. Speed-first minimizes latency. Memory-first minimizes board RAM, with CUDA bytes and storage as tie-breakers. Balanced minimizes the largest normalized deficit across the objectives. The same configuration can qualify for multiple profiles. The analysis retains runtime failures and excludes those rows from deployment selection. Candidates that complete timing need both memory traces before the shortlist is finalized. [Walkthrough](learning/PHASE6_5_PARETO_WALKTHROUGH.md), [reproduction commands](REMOTE_WORKFLOW.md#phase-65-libero-pareto-analysis)
