# Phase 2.5 walkthrough

## Precision on disk and on the Jetson

Safetensors records each stored tensor's dtype, shape, and byte range in its header. The checkpoint has 474 BF16 tensors and 26 FP32 tensors. Loading that file into an FP32 policy widens the stored values for computation. The checkpoint bytes and parameter count are the same for all three modes.

FP16 has more fraction bits than BF16. BF16 has the same exponent width as FP32, which gives it a wider range than FP16. Both use two bytes per parameter. The comparison uses these execution modes.

| Mode | Resident parameters | Policy computation |
| --- | --- | --- |
| FP32 | FP32 | FP32, with CUDA TF32 disabled. |
| FP16 | FP16 | CUDA autocast in FP16. The audit checks the output dtype of the vision, backbone-query, expert-query, and action projections. |
| BF16 | BF16 | CUDA autocast in BF16. The same module outputs are checked with BF16. |

The processor supplies FP32 observations, integer token IDs, and a Boolean token mask. SmolVLA keeps parts of its noise, attention, and integration path in FP32. The final raw chunk and postprocessor output are FP32 in all three modes. The sampled projection dtypes show where the lower-precision tensors appear. They do not describe every kernel accumulator. [PyTorch AMP](https://docs.pytorch.org/docs/stable/amp.html), [pinned SmolVLA implementation](https://github.com/huggingface/lerobot/blob/v0.4.4/src/lerobot/policies/smolvla/modeling_smolvla.py)

## Action space, units, and normalization

The source dataset records one six-element arm and gripper command per frame in the same joint order as `observation.state`. The adapter uses the upstream camera mapping, with the top view in `camera1` and wrist in `camera2`. The 50-step chunk starts with the current row's `action` and continues through row `t+49`. Each requested video presentation time must match the Parquet timestamp within half a frame. The independent audit reads the recorded state and target window directly from Parquet and compares every value with the saved benchmark trials. [LeRobot SmolVLA documentation](https://huggingface.co/docs/lerobot/smolvla), [pinned dataset](https://huggingface.co/datasets/lerobot/svla_so100_pickplace/tree/87169e502b742f989b96c952bff7af55e248d467)

The first five action channels follow the legacy arm joint angle grid. The gripper is reported in its native recorded scale. Dataset metadata names the dimensions but does not carry per-joint unit annotations or the original robot's calibration file. Per-joint metrics expose differences that a pooled score can hide. [LeRobot joint calibration compatibility](https://github.com/huggingface/lerobot/blob/main/docs/source/backwardcomp.mdx)

The checkpoint's processor files supply action statistics under `so100.buffer.action`, `so100-blue.buffer.action`, and `so100-red.buffer.action`. They do not include a matching key for this pipeline's `observation.state` or `action`. Applying a saved robot-specific tensor to this dataset would require evidence for the motor convention and the matching robot. The audit tests checkpoint processing on known inputs and verifies the reference pipeline against the expected formulas `(state - mean) / std` and `action * std + mean`, including the processor's epsilon.

Use the 2,635 calibration rows from episodes 3–9 only. The loader verifies each calibration Parquet SHA-256, recomputes its mean and population standard deviation offline, and rejects a receipt that disagrees or overlaps the evaluation episodes. Phase 2.5 scores four different episodes, 10, 20, 30, and 40. The twelve scored Parquet and video files also have pinned SHA-256 values. Earlier exploratory episodes 0–2 are excluded. This controls local preprocessing leakage. The dataset's published split is `train`, and the exact pretraining provenance of the demonstrations remains unverified.

Compute each dimension's MAE and RMSE for the first action and all 50 actions. The hold-state comparator copies the initial observation state at each horizon step. In particular, a small first-action hold error is plausible because consecutive commands in a demonstration can be close to the current state. Use paired differences against FP32 as a numerical drift check and error against the recorded actions as the offline quality check.

## Timing, energy, and profiling

Each run uses eight windows per episode, batch size 1, ten flow steps, warm-up count 4, and seeds derived from 1729. Two sweeps reverse the precision order to reduce its effect on the comparison. Each mode gets a new process and eight seconds of rest before startup. The board remains at its reported power setting. Thirty-two windows are repeated, so 64 timing observations per precision still represent 32 unique inputs.

The timing path synchronizes CUDA before the pipeline, after input processing, and after the model call. The CPU receives the postprocessed chunk before the pipeline timer stops. The program checks exact shape and finite values. A separate instrumented forward pass records activation dtypes and checks drift against the same seed and frame. A comparison script rejects changes in targets, state, preset, asset or source hashes, and software versions. [CUDA synchronization](https://docs.pytorch.org/docs/stable/generated/torch.cuda.synchronize.html)

`tegrastats` requests one sample per 100 ms and records the actual host receipt time. The report integrates the instantaneous `VDD_IN` series with trapezoids and uses the nearest sample at each window boundary. It divides the estimated board energy by completed chunks. This includes the whole measured loop and other board activity. The raw JSON includes coverage and the largest sample gap. RAM is the board-wide sampled peak. CUDA allocated and reserved peaks describe PyTorch's allocator and share physical RAM with the rest of the system. [Tegrastats reference](https://docs.nvidia.com/jetson/archives/r36.5/DeveloperGuide/AT/JetsonLinuxDevelopmentTools/TegrastatsUtility.html)

The component profile runs after measurement on three trials per precision. CUDA events and explicit synchronization measure prefix embedding, backbone KV-cache construction, and each of ten expert denoising steps. The two vision calls are nested inside prefix embedding. Summing both would double-count the vision work. The allocator is reset per non-overlapping stage to record its peak above the allocation on entry. An allocation can persist into a later stage. The measured stage spans include waits and launch gaps on the CUDA timeline, so use them to identify dominant components. The uninstrumented benchmark provides the comparable latency.

On this Jetson, switching from FP32 to the FP16 mode cut the vision span from about 426 ms to 107 ms. The ten denoising steps took about 557 ms in FP32 and 648 ms in FP16. That shift leaves denoising as the main time bottleneck in mixed precision. Prefix embedding showed the largest additional CUDA allocation in each mode. The [comparative report](../PHASE2_5_BENCHMARK_REPORT.md#component-profile) includes BF16 and the per-stage memory measurements.

## Reproduce and debug

Use the existing [Phase 2.5 remote workflow](../REMOTE_WORKFLOW.md#phase-25-floating-point-baseline) and inspect `comparison.json`, `action-audit.json`, and each run's JSON and CSV files. For a smoke test use `--warmups 1 --per-episode 1 --profile-chunks 1` with a fresh output path. Verify the same input and output shapes before interpreting a performance change.

Use `--native-only` for an isolated diagnostic of cast parameters with CUDA autocast disabled. Both probes failed at `state_proj`, where FP32 state met FP16 or BF16 weights. The upstream action output projection also explicitly receives FP32 tensors. Autocast handles these operator boundaries in the benchmarked modes. On this Jetson build, the known NumPy C-API warning is still emitted when Torch imports. The project reads RGB through the buffer protocol and passes processor statistics as Python lists, so those paths work under the pinned environment.
