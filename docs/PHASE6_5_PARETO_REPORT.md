# Phase 6.5 LIBERO Pareto analysis

**Status.** The measurement and analysis tools are prepared. Jetson SSH timed out during Phase 6.5, so the combined configurations, startup memory traces, W4A16 probe and additional episodes still need on-device data. The plots and table replay the preserved Phase 6 measurements from the physical board. [Phase 6 report](PHASE6_TENSORRT_REPORT.md)

The local WSL suite passed 56 tests with two platform/dependency skips. The Windows suite passed 37 with 21 skips. All 596 checksums in the archived Phase 3.5 through Phase 6 manifests verified.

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

These choices use historical measurements and three episodes per evaluated configuration. Final profiles require the repeated Phase 6.5 measurements and new matched episodes.

## Frozen comparison for new measurements

- The matrix repeats seven measured Phase 6 settings and adds FP16 graph with five steps, selective W8A8 graph, selective W8A8 five steps, and selective W8A8 graph with five steps. The earlier full-policy graph failures remain documented in Phase 6.
- Three fresh-process rounds use the same 12 validation observations and noise, two warm-ups per process and MAXN index 0. The schedule puts the fresh PyTorch control first, then rotates the remaining candidates with a fixed random seed. Ranking uses the median of the per-round latency means, pooled p95, and integrated board joules per chunk. The raw JSON carries per-input actions and CSV latencies.
- Mean chunk MAE ≤ 0.04 and worst first-action MAE ≤ 0.04 are the original limits in normalized LIBERO controller coordinates. The W8A8 calibration data remains separate. The pipeline checks observation and noise hashes and recomputes drift against the fresh PyTorch control.
- Four new closed-loop cases use task 0 in object and spatial, initial states 2 and 3, and seeds 6501 to 6504. Every case executes up to four actions per request within a 280-step limit. The offline profile candidates and both controls are eligible for these same cases. The selector uses success only after this evaluation.
- The W4A16 probe uses one LIBERO expert gate shape, `[50, 480, 1280]` in M/K/N order. A zero-padded K=512 FP16 control isolates padding. The probe looks for packed INT4 weights and a half activation input in one inspected GEMM and runs the plan through `trtexec`. Its synthetic GEMM timing stays outside the policy ranking. [TensorRT weight-only quantization](https://docs.nvidia.com/deeplearning/tensorrt/10.x.x/inference-library/work-quantized-types.html)

## How memory enters the frontier

Two separate Nsight Systems runs per configuration capture the process from startup and use NVTX ranges for idle, checkpoint load, engine load, warm-up and steady state. The audit tracks addresses and live device allocation sizes across ranges, including TensorRT allocations visible in the CUDA trace, and retains the higher peak per stage. Host-pageable and pinned-host events stay outside the device subtotal. The checker rejects incomplete traces and verifies that the captured steady-state peak covers Torch's reserved bytes. Torch counters and CUDA driver free bytes are cross-checks. Unused CUDA pool space and firmware costs may be visible only in the board footprint. [Nsight allocation tracking](https://docs.nvidia.com/nsight-systems/UserGuide/index.html), [TensorRT runtime memory](https://developer.nvidia.com/docs/drive/drive-os/7.0.3/public/drive-os-tensorrt-developer-guide/how-trt-works.html)

Jetson CPU and GPU share physical DRAM. Each stage reports separately sampled `tegrastats` board RAM. Adding traced CUDA or Torch allocator bytes to that total would count shared pages twice. Sampling can miss brief spikes. The startup peak covers checkpoint and engine loading as well as the first warmed calls and graph capture. Plan sizes describe disk storage independently. [CUDA for Tegra memory architecture](https://docs.nvidia.com/cuda/archive/11.4.4/pdf/CUDA-for-Tegra-AppNote.pdf)

A qualifying point is dominated when another measured configuration is at least as good on every objective and strictly better on one. The offline frontier uses latency, sampled board RAM, traced CUDA allocation peak, deployable bytes and board energy. The final frontier adds the matched task failure rate. Speed-first minimizes latency. Memory-first minimizes board RAM, with CUDA bytes and storage as tie-breakers. Balanced minimizes the largest normalized deficit across the objectives. The same configuration can qualify for multiple profiles. The analysis retains runtime failures and excludes those rows from deployment selection. Candidates that complete timing need both memory traces before the shortlist is finalized. [Walkthrough](learning/PHASE6_5_PARETO_WALKTHROUGH.md), [reproduction commands](REMOTE_WORKFLOW.md#phase-65-libero-pareto-analysis)
