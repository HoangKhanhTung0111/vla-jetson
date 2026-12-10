# Phase 2.5 floating-point baseline on Jetson Orin NX 16GB

## Configuration

This benchmark reuses the verified Phase 2 software and weights. The Jetson runs aarch64 Ubuntu 22.04.5 with L4T 36.4.7 and CUDA 12.6.11. The isolated environment uses Python 3.10.12, PyTorch 2.8.0 built for CUDA 12.6, torchvision 0.23.0, Transformers 4.57.1, and LeRobot 0.4.4. The full dependency resolution is in the [Phase 2 lock](../requirements/jetson-phase2.lock.txt).

| Setting | Value |
| --- | --- |
| Policy | `lerobot/smolvla_base` at `d9f33c94a60fb382c90dea2164c96845bd955e28`. The SHA-256-verified checkpoint was loaded strictly. |
| Model storage | 906,712,520 bytes. 474 BF16 tensors contain 446,772,624 elements, and 26 FP32 tensors contain 3,273,552 elements. There are 450,046,176 live parameters. |
| Dataset | `lerobot/svla_so100_pickplace` at `87169e502b742f989b96c952bff7af55e248d467` (v2.1), 30 Hz, top and wrist cameras |
| Calibration | Episodes 3–9, 2,635 rows, separate population mean and standard deviation for state and action |
| Evaluation | Episodes 10, 20, 30, and 40, eight windows per episode, 50 action steps and six dimensions per window |
| Measurement | Four warm-ups per run, batch size 1, ten flow steps, base seed 1729, MAXN mode 0, TF32 disabled, tegrastats requested every 100 ms |
| Repetition | FP32 → FP16 → BF16, then BF16 → FP16 → FP32. Each precision scores the same 32 windows twice. |

The default checkpoint, dataset and camera mapping are the ones shown in the upstream SmolVLA fine-tuning example. This run evaluates the pretrained weights with separate normalization statistics. [Upstream SmolVLA documentation](https://huggingface.co/docs/lerobot/smolvla), [model revision](https://huggingface.co/lerobot/smolvla_base/tree/d9f33c94a60fb382c90dea2164c96845bd955e28), [dataset revision](https://huggingface.co/datasets/lerobot/svla_so100_pickplace/tree/87169e502b742f989b96c952bff7af55e248d467)

## Runtime dtypes

| Probe | FP32 | FP16 | BF16 |
| --- | --- | --- | --- |
| Resident parameters | FP32 | FP16 | BF16 |
| CUDA autocast | Off | FP16 | BF16 |
| Vision patch projection output | FP32 | FP16 | BF16 |
| First query projection output, backbone and expert | FP32 | FP16 | BF16 |
| Action output projection output | FP32 | FP16 | BF16 |
| Final policy chunk and postprocessor output | FP32 | FP32 | FP32 |

All inputs are processed with the same normalization and evaluation code. In the lower-precision modes, the policy still receives some FP32 inputs and performs FP32 operations internally. The hook audit observes specific module boundaries and the final prediction, so it cannot classify every kernel or accumulator. [Pinned SmolVLA source](https://github.com/huggingface/lerobot/blob/v0.4.4/src/lerobot/policies/smolvla/modeling_smolvla.py)

## Compatibility and alignment

- The checkpoint expects six action values. The dataset calls its robot `so100` and uses the same six names for `observation.state` and `action`. The checkpoint options for π0 Aloha adaptation and delta actions are disabled. The evaluator compares absolute recorded joint and gripper targets in their native representation.
- The checkpoint processors carry `so100.buffer.action`, `so100-blue.buffer.action`, and `so100-red.buffer.action`. The fifth entry in the `so100.buffer.action` mean is −27.42. The calibration data's fifth dimension (`main_wrist_roll`) averages +83.84. The names alone do not establish identical joint conventions or scales. The benchmark uses distinct dataset-derived state and action statistics from the reference episodes.
- Each visual observation is joined to its timestamp-checked Parquet frame. The target is the action in the same row plus the following 49 actions, all from that episode. The benchmarks use a fixed seed for the same window in both sweeps and all precision modes.
- Calibration, the earlier exploratory episodes, and Phase 2.5 evaluation are disjoint locally. The demonstration repository provides a single published training split. Exact overlap with the model's pretraining data remains unknown, and the test measures offline agreement on four episodes of one task.

The independent audit joined all 32 recorded FP32 windows to their raw Parquet rows and verified every state and target value. It reproduced the default processor's identity behavior for generic state and action and verified the reference processor's affine transforms. State and action values on the first five axes fell exactly on the legacy `360/4096` degree grid. Gripper actions ranged from 0 to 29.71 in the recorded scale and did not align to that grid. The release metadata provides no gripper calibration for converting it to a physical unit. [LeRobot calibration conventions](https://github.com/huggingface/lerobot/blob/main/docs/source/backwardcomp.mdx)

## Measured runtime and estimated board energy

Latency uses 64 observations per precision across two runs of the same 32 windows. The first sweep started at `2026-12-10T02:44:58Z` according to the Jetson clock. Memory, power, and temperature peaks are the maximum observed across the two runs. Energy and mean power are estimates from timestamped input-rail readings. Each run's largest gap was below 120 ms.

| Measurement | FP32 | FP16 + autocast | BF16 + autocast |
| --- | ---: | ---: | ---: |
| Policy latency mean / p50 / p95 (ms) | 1084.14 / 1074.71 / 1113.94 | 824.73 / 823.19 / 839.20 | 830.82 / 829.95 / 841.09 |
| Pipeline latency mean / p50 / p95 (ms) | 1086.90 / 1077.44 / 1116.74 | 827.50 / 825.92 / 841.93 | 833.61 / 832.72 / 843.83 |
| Policy / pipeline throughput (chunks/s) | 0.922 / 0.920 | 1.213 / 1.208 | 1.204 / 1.200 |
| Policy mean in sweep 1 / sweep 2 (ms) | 1076.42 / 1091.85 | 831.86 / 817.59 | 832.56 / 829.09 |
| Sampled system RAM peak (MiB) | 5861 | 5490 | 5467 |
| Peak CUDA allocated / reserved (GiB) | 1.753 / 1.844 | 0.898 / 0.936 | 0.898 / 1.260 |
| Time-weighted mean / sampled peak `VDD_IN` (W) | 17.70 / 20.55 | 13.12 / 14.51 | 13.05 / 14.53 |
| Sampled peak GPU temperature (°C) | 66.53 | 61.94 | 61.22 |
| Estimated board energy per chunk (J) | 19.32 | 10.91 | 10.94 |

Mixed FP16 and BF16 each reduced mean policy latency by about 23–24% relative to FP32. They reduced peak live CUDA allocations to about half of FP32. BF16 reserved more allocator memory than FP16 despite similar live peaks. Sampling and clock conditions limit comparisons of small differences between the two lower-precision modes. The energy estimate includes the whole measured loop and board activity.

## Component profile

Three separately instrumented chunks per precision measured these component spans. Each denoiser entry sums ten steps. Vision is nested inside the prefix embedding stage. The table pairs each mean CUDA event span with the maximum additional allocation above the stage's entry (MiB).

| Stage | FP32 ms / MiB | FP16 ms / MiB | BF16 ms / MiB |
| --- | ---: | ---: | ---: |
| Prefix embeddings | 426.96 / 40.23 | 108.85 / 24.09 | 107.40 / 25.60 |
| Vision within prefix | 425.61 / — | 107.42 / — | 105.98 / — |
| Backbone prefix KV cache | 75.97 / 19.04 | 69.06 / 13.39 | 69.64 / 14.37 |
| Expert denoising, all ten steps | 557.22 / 5.91 | 648.45 / 4.68 | 652.83 / 4.68 |

Vision accounts for nearly all the prefix-embedding time and that stage has the largest incremental allocation. Denoising is the largest time component even at FP32. In the lower-precision profiles it accounts for about 78% of the three measured stage spans and takes longer in absolute terms than in the FP32 profile. Overall latency still falls because of the much faster vision stage. These traces isolate component-level bottlenecks. They leave the reason for the expert's slower mixed-precision spans unresolved. [Profiling method](learning/PHASE2_5_WALKTHROUGH.md#timing-energy-and-profiling)

## Offline error by action dimension

Each table cell is MAE / RMSE against the recorded action in the native scale. The first five dimensions are on the legacy angle grid. Gripper uses its native numeric scale. The pooled row combines the numeric dimensions and should be read with the individual rows. Both runs score the same windows, so repetition adds timing observations and does not add new examples.

### First action

| Dimension | FP32 | FP16 + autocast | BF16 + autocast | Hold state |
| --- | ---: | ---: | ---: | ---: |
| Pooled | 3.63 / 5.31 | 3.48 / 4.98 | 3.47 / 4.96 | 1.93 / 2.97 |
| Shoulder pan | 4.90 / 6.92 | 4.64 / 6.53 | 4.64 / 6.54 | 1.31 / 2.00 |
| Shoulder lift | 4.58 / 6.30 | 4.36 / 5.88 | 4.33 / 5.82 | 2.42 / 3.55 |
| Elbow flex | 2.82 / 3.34 | 2.92 / 3.53 | 2.91 / 3.51 | 2.07 / 2.92 |
| Wrist flex | 2.66 / 3.57 | 2.59 / 3.34 | 2.57 / 3.31 | 1.35 / 1.97 |
| Wrist roll | 1.61 / 2.18 | 1.57 / 2.20 | 1.56 / 2.19 | 1.18 / 1.48 |
| Gripper | 5.22 / 7.26 | 4.83 / 6.56 | 4.82 / 6.54 | 3.23 / 4.68 |

### Full 50-step chunk

| Dimension | FP32 | FP16 + autocast | BF16 + autocast | Hold state |
| --- | ---: | ---: | ---: | ---: |
| Pooled | 10.59 / 15.52 | 9.93 / 14.78 | 9.92 / 14.77 | 10.04 / 16.17 |
| Shoulder pan | 15.60 / 22.71 | 13.60 / 21.43 | 13.64 / 21.44 | 12.73 / 22.04 |
| Shoulder lift | 14.93 / 19.84 | 14.54 / 19.01 | 14.52 / 18.96 | 15.84 / 23.17 |
| Elbow flex | 8.77 / 12.10 | 8.11 / 11.56 | 8.08 / 11.54 | 9.30 / 13.63 |
| Wrist flex | 11.23 / 15.20 | 10.15 / 14.02 | 10.14 / 14.01 | 9.56 / 14.00 |
| Wrist roll | 5.68 / 7.80 | 5.73 / 7.90 | 5.73 / 7.91 | 5.64 / 8.57 |
| Gripper | 7.30 / 9.85 | 7.45 / 9.88 | 7.43 / 9.86 | 7.15 / 9.59 |

Hold state had the lowest first-action error in every dimension. On full chunks, all model modes had lower pooled RMSE, and gains varied by joint. Model errors on the gripper exceeded the hold-state errors. Paired full-chunk drift from FP32 was 2.73 MAE / 5.14 RMSE for FP16 and 2.71 MAE / 5.11 RMSE for BF16. That drift is substantial relative to the differences in pooled demonstration error. Treat the small quality differences as descriptive results from this subset.

## Verification and evidence

All 192 measured chunks had shape `[1, 50, 6]` and finite values. The benchmark synchronized CUDA at the timing boundaries. The dtype probes and all nine profiled outputs reproduced their uninstrumented predictions exactly. All 20 unit tests passed on the Jetson and on the development host. The comparison verified matched sources, settings, targets, seeds, and episode files across every run.

Both `--native-only` probes failed before the first timed chunk. LeRobot's `state_proj` received an FP32 tensor while its weights were `Half` or `BFloat16`, and `torch.nn.functional.linear` rejected the mismatch. Basic CUDA matrix multiplication worked in both dtypes, and the measured runs used CUDA autocast to bridge such operator boundaries. The isolated environment still emits the known Torch NumPy C-API import warning. The verified RGB buffer path and explicit normalization overrides avoid the affected bridge.

The [remote workflow](REMOTE_WORKFLOW.md#phase-25-floating-point-baseline) reproduces the study. The six run folders under `artifacts/phase25/` each contain `benchmark.json`, `trials.csv`, and `tegrastats.csv`. The parent directory contains `comparison.json`, `action-audit.json`, the reference receipt, and run, test, and failed probe logs. The locally retrieved files match the Jetson's `SHA256SUMS`. [Learning walkthrough](learning/PHASE2_5_WALKTHROUGH.md)
