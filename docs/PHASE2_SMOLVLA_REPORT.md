# Phase 2 SmolVLA baseline on Jetson Orin NX 16GB

The pretrained policy ran directly on the physical Jetson. The native benchmark produced 30 finite action chunks with shape `[1, 50, 6]`. All 15 repository tests passed on the board. The checkpoint-default run establishes the performance baseline. Its action errors also expose a mismatch between the checkpoint's statistics keys and this dataset's action representation.

## Run configuration

| Item | Observed value |
| --- | --- |
| Recorded start | `2026-12-09T14:43:06.549746+00:00`, from the Jetson clock |
| Host | Orin NX 16GB, aarch64, Ubuntu 22.04.5 LTS, L4T `36.4.7`, kernel `5.15.148-tegra` |
| CUDA and Python | Toolkit `12.6.11`, PyTorch built for CUDA `12.6`, Python `3.10.12` |
| Python libraries | PyTorch `2.8.0`, torchvision `0.23.0`, LeRobot `0.4.4`, Transformers `4.57.1`, NumPy `2.2.6`, PyAV `15.0.0`, PyArrow `21.0.0`, safetensors `0.8.0` |
| Power mode and precision | `MAXN` mode `0` as reported by `nvpmodel -q`. FP32 parameters and computation with TF32 disabled, batch size 1. |
| Policy | `lerobot/smolvla_base` at `d9f33c94a60fb382c90dea2164c96845bd955e28`. Full checkpoint loaded strictly after SHA-256 verification. |
| Backbone configuration and tokenizer | `HuggingFaceTB/SmolVLM2-500M-Video-Instruct` at `7b375e1b73b11138ff12fe22c8f2822d8fe03467`. |
| Public dataset | `lerobot/svla_so100_pickplace` at `87169e502b742f989b96c952bff7af55e248d467` (LeRobot format v2.1). Episodes 0–2 at 30 Hz, with top and wrist views mapped to `camera1` and `camera2`. |
| Sampling | 4 warm-up chunks, 30 measured chunks across 3 episodes, base seed 1729, 50 actions per chunk, 10 flow steps, requested telemetry interval 100 ms. |

The upstream documentation uses this dataset and camera mapping in its fine-tuning example. The board run used the verified cached pretrained weights and fetched the smaller processor and dataset files. [SmolVLA docs](https://huggingface.co/docs/lerobot/smolvla), [checkpoint](https://huggingface.co/lerobot/smolvla_base/tree/d9f33c94a60fb382c90dea2164c96845bd955e28), [dataset](https://huggingface.co/datasets/lerobot/svla_so100_pickplace/tree/87169e502b742f989b96c952bff7af55e248d467)

## Measured checkpoint-default performance

| Metric | Measured value |
| --- | ---: |
| Live parameter count | 450,046,176 |
| Serialized checkpoint | 906,712,520 bytes (864.71 MiB) |
| Policy latency mean / p50 / p95 | 1,067.07 / 1,063.13 / 1,104.60 ms |
| Pipeline latency mean / p50 / p95 | 1,069.54 / 1,065.66 / 1,107.08 ms |
| Policy / pipeline throughput | 0.937 / 0.935 chunks/s |
| Peak CUDA allocated / reserved | 1.753 / 1.844 GiB |
| Sampled peak system RAM used | 5,591 MiB |
| Process peak RSS | 3.743 GiB, including startup |
| Mean / peak board input power (`VDD_IN`) | 17.86 / 20.74 W |
| Mean / peak GPU temperature | 63.50 / 66.75 °C |

The measured loop lasted 32.21 s and yielded 305 tegrastats samples. CUDA synchronization brackets the actual policy call. Pipeline timing adds processor work and CPU transfer of the action chunk. Both timings exclude media decoding, initial RGB tensor conversion, file output, and warm-up. CUDA values come from PyTorch's allocator. The RAM and power samples cover the board and CUDA shares the Orin's physical RAM, so the memory columns cannot be added. Sampled peaks can miss short transients. [Measurement walkthrough](learning/PHASE2_WALKTHROUGH.md)

A second checkpoint-default run on the final source produced the same offline error scores on the same observation windows and seeds. Its measured policy latency was 1,071.00 ms mean and 1,081.16 ms p95. The replay evidence is under `artifacts/phase2/baseline-replay/`.

## Offline action agreement

The checkpoint-default policy produced valid tensor shapes but had much higher action error than holding the current state. The following metrics are in native dataset units and pool across the six action dimensions.

| Method | First action MAE / RMSE | All 50 actions MAE / RMSE |
| --- | ---: | ---: |
| Checkpoint-default SmolVLA | 77.09 / 95.62 | 76.51 / 95.08 |
| SmolVLA with separate-episode normalization | 2.95 / 4.29 | 9.05 / 13.14 |
| Hold current state | 1.97 / 3.23 | 8.97 / 14.45 |

The saved normalization tensors contain `so100.buffer.action`, `so100-blue.buffer.action`, and `so100-red.buffer.action`. The pipeline receives `observation.state` and `action`, for which the default processor found no matching statistics. For example, at episode 0 frame 36, the first shoulder-lift prediction was −0.243 while the recorded action was 177.188. This run measures the checkpoint's behavior without dataset-specific normalization. It does not establish calibrated imitation quality or robot task success.

The separate normalization check used 2,635 rows from episodes 3–9 to compute the state and action statistics. It used identical model weights, seeds, and evaluation windows from episodes 0–2. Full-chunk RMSE was lower than holding the state, while full-chunk MAE was slightly higher and both first-action errors were higher. These are descriptive results from one task, three evaluation episodes in the published train split, and overlapping windows. A robot rollout was outside this offline test.

The normalization check also generated runtime data. Its 30 chunks averaged 1,088.14 ms for the policy and 1,090.91 ms for the pipeline. The 311 tegrastats readings showed mean board input power of 17.78 W and a peak GPU temperature of 66.66 °C. These readings were collected in a separate run and include normal runtime and thermal variation.

## Reproduction and evidence

The [remote workflow](REMOTE_WORKFLOW.md#phase-2-smolvla) gives the exact setup commands and CUDA wheel source. The [dependency lock](../requirements/jetson-phase2.lock.txt) records the resulting environment. The raw checkpoint-default and normalization runs are under `artifacts/phase2/baseline/` and `artifacts/phase2/reference-normalization/` locally and on the Jetson. `benchmark.json` records predictions, aligned targets, configuration, and summaries. `trials.csv` records per-window timing and error, and `tegrastats.csv` records individual samples.
