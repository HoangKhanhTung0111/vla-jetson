# Phase 2 walkthrough

## What SmolVLA predicts

SmolVLA conditions a continuous action generator on images, a text instruction, and the robot's current state. Its vision-language backbone is based on SmolVLM2, which combines a SigLIP vision encoder and a language model derived from SmolLM2. The released policy uses the first 16 language layers. Images become visual tokens, text becomes tokenizer IDs, and the padded state vector is projected into a token. The resulting representation conditions a smaller action transformer. [SmolVLA paper](https://arxiv.org/abs/2506.01844), [Hugging Face architecture walkthrough](https://huggingface.co/blog/smolvla)

The action expert learns a flow field from noisy action chunks to demonstration chunks. At inference it starts with Gaussian noise and refines the entire continuous chunk in ten denoising steps for the pinned configuration. Each row of the returned chunk is an action at a successive dataset time step. Running a closed-loop robot would require sending selected actions and observing the result. Here the next observations and targets are recorded demonstrations. [LeRobot SmolVLA docs](https://huggingface.co/docs/lerobot/smolvla), [released model](https://huggingface.co/lerobot/smolvla_base/tree/d9f33c94a60fb382c90dea2164c96845bd955e28)

## Tensor shapes for this baseline

| Stage | Shape or value | Interpretation |
| --- | --- | --- |
| Decoded image | `[480, 640, 3]` uint8 | One RGB frame from each of the top and wrist cameras. PyAV uses video presentation timestamps to check alignment against the Parquet rows. |
| Image passed to the processor | `[3, 480, 640]`, float32 in `[0, 1]` | Channels come first. The released processor adds the batch dimension. The policy resizes and pads to `[1, 3, 512, 512]` and rescales pixels to `[-1, 1]` before encoding. |
| Camera keys | `camera1` receives top, `camera2` receives wrist | The adapter declares the mapping once. The model expects three possible camera slots and this run supplies two. The policy supports absent camera features. |
| State | `[6]` → `[1, 6]` → `[1, 32]` | The six SO-100 joint or gripper positions use the recorded joint order. The processor applies state normalization when matching statistics are supplied. The policy pads to its internal maximum. |
| Text | One task string → token IDs and attention mask `[1, 48]` | The released tokenizer processor formats the task and pads to the checkpoint's sequence length. The mask separates real tokens from padding. |
| Action denoising | `[1, 50, 32]` | One batch, a 50-step horizon, and the policy's padded action width. |
| Policy output and target | `[1, 50, 6]` and `[50, 6]` | The policy trims the padded action dimensions. The postprocessor restores action scale when matching statistics are supplied. The evaluator removes the batch dimension. |

The checkpoint configuration and the pinned policy source define these transformations. The benchmark records the actual input and output shapes for its first measured trial in `benchmark.json`. [Pinned configuration](https://huggingface.co/lerobot/smolvla_base/blob/d9f33c94a60fb382c90dea2164c96845bd955e28/config.json), [LeRobot policy code](https://github.com/huggingface/lerobot/blob/v0.4.4/src/lerobot/policies/smolvla/modeling_smolvla.py)

## Implementation decisions

- `smolvla_assets.py` pins the policy, backbone configuration and tokenizer, and dataset independently. It verifies the available pretrained safetensors checkpoint by SHA-256, links it into the run assets, and fetches specific processor and demonstration files. It only fetches individual dataset episodes from the v2.1 revision, which stores each camera's video per episode. The v3 layout merges episodes into larger shards. [LeRobot dataset](https://huggingface.co/datasets/lerobot/svla_so100_pickplace/tree/87169e502b742f989b96c952bff7af55e248d467), [v3 format](https://huggingface.co/docs/lerobot/lerobot-dataset-v3)
- `smolvla_dataset.py` reads Parquet state and actions with PyArrow and decodes RGB with PyAV. It checks frame numbers and video time within half a frame, and slices a full target horizon entirely within one episode. Recorded arrays transfer to Torch as byte buffers because the tested Jetson wheel's NumPy 1.x bridge is incompatible with NumPy 2. The encoder still receives the expected float32 RGB tensors.
- `smolvla_benchmark.py` loads the complete policy checkpoint strictly. The local backbone configuration builds the architecture without separately loading backbone weights. Strict loading checks that parameter keys agree with the checkpoint. Checkpoint processors provide tokenization and state/action normalization. The adapter passes the original normalization tensors as lists because LeRobot's default restoration calls Torch's unavailable NumPy bridge. Parameter tensors are explicitly cast to FP32, and TF32 is disabled for matmul and cuDNN. The report counts live parameters and independently reads the serialized checkpoint's file size.
- `benchmark_metrics.py` and `tegrastats.py` keep metric calculations and telemetry parsing independent of PyTorch. Tests exercise alignment rules, known numerical examples, and distinct power rail fields without a Jetson or a model download.

## Measurement protocol

Use one batch, four warm-up chunks, and 30 measured chunks. Ten observation starts are spread deterministically across each of episodes 0–2 with complete 50-step target windows. Warm-up starts come from episode 0 and are excluded from the timed sample. Reset the action and observation queues for each observation and derive a deterministic noise seed from the base seed, `1729`, and the trial ordinal. No performance threshold is used to accept the baseline. A run is usable when all 30 chunks have finite, correctly shaped outputs, native telemetry exists, and the raw files can be inspected.

CUDA work is asynchronous. Synchronizing before and after `predict_action_chunk` lets host elapsed time include completed GPU work. **Policy latency** measures that call. **Pipeline latency** includes checkpoint preprocessing, the policy, and postprocessing through the CPU action array. Both exclude media decoding, RGB array conversion, model loading, metric calculation, and file output. P50 and p95 use linear interpolation between ordered samples. Chunks/s is the chunk count divided by summed latency for the same boundary. It measures serial inference capacity for that boundary.

Read the existing power mode using `nvpmodel -q`. Sample tegrastats at a requested 100 ms interval during the measured loop and record the actual sample count, instantaneous `VDD_IN`, GPU temperature, and RAM readings. Power is board-wide, and available sampling granularity bounds the observed peaks. Read the CUDA allocator's peak allocated bytes and peak reserved bytes after resetting the peak counters **after** warm-up. Both peaks include model and other live allocations. The process RSS high-water mark covers the whole process, including startup. CPU and GPU share physical RAM on the Orin, so these readings overlap. [Tegrastats fields](https://docs.nvidia.com/jetson/archives/r36.5/DeveloperGuide/AT/JetsonLinuxDevelopmentTools/TegrastatsUtility.html), [CUDA memory on Tegra](https://docs.nvidia.com/cuda/cuda-for-tegra-appnote/)

Compare processor outputs with the aligned demonstration using MAE and RMSE for the first action and all 50 actions. A hold-current-state baseline repeats each example's recorded state for every step. The shipped statistics apply to robot-specific keys and lack matches for this dataset's `observation.state` and `action` inputs. The default metrics therefore expose the scale mismatch. For a separate normalization check, estimate per-joint mean and population standard deviation on reference episodes 3–9, then apply them both to normalize state and restore predicted action units. Evaluation still uses episodes 0–2 with the same seeds and windows. The chosen episodes are in the dataset's published train split, windows can overlap, and there is one task. These errors measure open-loop agreement on this subset and give no estimate of robot success or held-out generalization.

## Reproduce and debug

Use the [remote workflow](../REMOTE_WORKFLOW.md#phase-2-smolvla) to sync the project, prepare a separate Python environment, and stage the pinned assets. The following command runs from the project root on the Jetson. `HF_HUB_OFFLINE=1` prevents model helpers from contacting the Hub during inference. `-s` disables the user site-packages directory while allowing the local project import. `--output` must be a new directory so previous runs stay available.

```bash
HF_HUB_OFFLINE=1 .venv-phase2/bin/python -s -m vla_jetson.smolvla_benchmark \
    --assets artifacts/phase2/assets --output artifacts/phase2/baseline
```

| Symptom | First check |
| --- | --- |
| CUDA is unavailable or torchvision fails to import | Confirm the Jetson CUDA 12.6 wheels for Torch 2.8.0 and torchvision 0.23.0. Check a CUDA tensor operation. The shared Python's older Torch and an existing mismatched torchvision were unsuitable for this environment. [Jetson wheel guidance](https://docs.pytorch.org/TensorRT/getting_started/jetpack.html) |
| Torch warns that NumPy failed to initialize | The JP6 Torch wheel's NumPy C bridge targets NumPy 1.x, while a LeRobot dependency requires NumPy 2. Keep the pinned environment and use the benchmark's byte-buffer input path. |
| Model load tries the Hub or reports missing weights | Check the asset manifest, valid `model.safetensors` link, and local backbone tokenizer/config files. The staging command requires a cached checkpoint that matches the published checksum. |
| Frame timestamps or action shapes disagree | Check the dataset revision and camera mapping before changing tolerances. A prediction from a misaligned frame would produce a valid-looking but meaningless action error. |
| Telemetry has no usable samples | Run `tegrastats --interval 100` directly and look for `RAM`, `VDD_IN`, and `gpu@`. Stop it with `Ctrl+C`. A short smoke run can miss the sampling window. |

For a smoke check, add `--warmups 1 --per-episode 1` and use a fresh output directory. This processes one measured window from each episode. The default command produces the 30-window baseline and writes `benchmark.json`, `trials.csv`, and `tegrastats.csv`. The JSON keeps the actual predicted and target chunks, software versions, and source file hashes. The CSVs contain per-trial metrics and native samples suitable for inspection or plotting.

To repeat the action-scale check, use the separate [normalization command](../REMOTE_WORKFLOW.md#action-scale-check). Its JSON records the reference episodes and the exact statistics supplied to the processor. Treat its score as a separate condition from the checkpoint-default run.
