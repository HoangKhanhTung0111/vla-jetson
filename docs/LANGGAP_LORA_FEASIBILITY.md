# LangGap LoRA feasibility for SmolVLA

## Dataset and checkpoint compatibility

The base remains `HuggingFaceVLA/smolvla_libero` at `6721902bc4d61e50a3bfdb11dfb4cb626f05d102`. The existing TensorRT engines, checkpoint files, and benchmark records remain the reference deployment. Store any future adapter and candidate export under a new experiment directory. [Pinned checkpoint](https://huggingface.co/HuggingFaceVLA/smolvla_libero/tree/6721902bc4d61e50a3bfdb11dfb4cb626f05d102)

| Published dataset revision | Episodes | Frames | Tasks | Hub storage |
| --- | ---: | ---: | ---: | ---: |
| `YC11Hou/langgap_full@5283f87d` | 4,093 | 542,955 | 56 | 3.85 GB |
| `YC11Hou/langgap_ext@c037a73c` | 2,400 | 269,490 | 16 | 1.94 GB |

Pinned metadata identifies both as LeRobot v3.0 at 10 Hz on Panda. It provides two 256×256 RGB AV1 cameras under the expected keys, float32 eight-value state and float32 seven-value actions. Extended metadata names EEF XYZ, axis-angle orientation, two gripper joints, six arm commands and gripper command. These are strong schema matches. Verify action units, signs, relative OSC mode, source trajectory timing and camera orientation by replaying selected demonstrations against their exact LangGap BDDL before approving the data for training. The recorded demonstrations run at 10 Hz and the existing benchmark simulator at 20 Hz. Measure that difference explicitly in replay. Retain the upstream instruction text including capitalization and wording. [Full dataset](https://huggingface.co/datasets/YC11Hou/langgap_full/tree/5283f87d62450ab9a2479241845cd41ab698958d) · [Extended dataset](https://huggingface.co/datasets/YC11Hou/langgap_ext/tree/c037a73c5dae2106522e7f01b69809f50cb69e9d)

The pinned Parquet task list contains four additional Object basket prompts for alphabet soup, BBQ sauce, tomato sauce and milk. The upstream mapping places the last two in the same Scene 2. A targeted pilot can use those two phrases and the corresponding canonical layout, then sample stock Object trajectories for retention. The released `π₀.₅` adaptation is a separate architecture. Its adapter cannot be loaded as a SmolVLA adapter. [LangGap mapping](https://github.com/YC11Hou/langgap/blob/main/TASK_MAPPING.md) · [Published π₀.₅ adaptation](https://huggingface.co/YC11Hou/pi05-langgap-56task-216k)

## Minimal pilot and resource budget

Use the [rank-4 configuration](../configs/langgap_lora_pilot.json) with LeRobot 0.4.4 in a separate Python environment. It targets the 64 Q/V projections in the action expert and freezes all existing weights. The verified checkpoint shapes give `276,480` trainable parameters (`r × (input + output)` per projection), about **1.05 MiB** for FP32 adapter weights before file overhead. FP32 weights, gradients and two AdamW moment buffers for the adapter account for about **4.22 MiB**, excluding implementation scratch. The base has `604,934,176` parameters. A hypothetical all-16-bit copy requires **1.13 GiB** before activations, framework allocations and dtype differences. The stock model and trainer preserve the original 50-action target shape. A microbatch of one, 500 AdamW updates, learning rate `3e-4`, 25 warm-up updates and saves at 250 and 500 form a bounded feasibility pilot. The upstream PEFT default scaling is used because the pinned LeRobot CLI exposes the rank and target modules. [LeRobot PEFT documentation](https://huggingface.co/docs/lerobot/peft) · [Pinned trainer](https://github.com/huggingface/lerobot/blob/v0.4.4/src/lerobot/scripts/lerobot_train.py)

Plan for at most 120 training episodes in the first artifact: 40 verified demonstrations each for the two Scene 2 alternates and about four examples per stock Object task. A compact export is **estimated at 0.1–0.3 GB**, scaled from the Hub bytes per frame with room for encoding and metadata differences. Dataset shard granularity can require staging up to the full **3.85 GB** to build that subset. Budget **8–12 GiB** of working disk for the data, temporary videos, 1.22 GB policy checkpoint and a separately cached pinned VLM snapshot as needed. Store train and validation manifests by source recording or augmentation lineage. The published task/episode metadata alone does not establish augmentation lineage. Keep variants together when that lineage is available and hold out entire scene families from supervised training when it is unavailable.

| Platform | Candidate precision | Estimated peak, batch 1 | Estimated training time, 500 updates | Feasibility |
| --- | --- | ---: | ---: | --- |
| RTX 4050 Laptop, 6 GB | BF16 autocast | 3.5–6.5 GiB | 4–17 min at 0.5–2 s/update | First local smoke target. Desktop use and allocator headroom can cause OOM at batch 1. |
| Kaggle T4, 16 GB per GPU | FP16 with GradScaler | 4–8 GiB | 7–25 min at 0.8–3 s/update | Stock BF16 VLM initialization needs a separate FP16 load/forward/backward check. Evaluate on one T4. |
| Colab L4, 24 GB when allocated | BF16 autocast | 4–8 GiB | 3–13 min at 0.4–1.6 s/update | Ample estimated headroom. Hardware availability and session length vary. |
| Modal A100, 40 or 80 GB | BF16 autocast | 4–9 GiB | 2–9 min at 0.25–1.1 s/update | Ample estimated headroom. This is a paid option requiring approval. |

These ranges are planning estimates for the same pilot, excluding environment setup, datasets, queueing, checkpoint I/O and simulation. They add estimated activation and framework buffers to the analytical weights floor. The time columns multiply a deliberately broad assumed update time by 500. AV1 decoding, first-step allocation and thermal limits can move the result outside those ranges. After approval, measure a 20-update smoke with finite losses and gradients. Log actual adapter targets, trainable parameter count, peak allocated/reserved VRAM, step times after warm-up, decode stalls and GPU type before choosing a training budget. T4 has no native BF16 compute support, and the local static audit found a BF16 dtype in the pinned VLM bootstrap. Treat its FP16 compatibility as a gate. [RTX laptop specs](https://www.nvidia.com/en-us/geforce/laptops/compare/) · [Kaggle accelerators](https://www.kaggle.com/product-announcements/735239) · [T4 specifications](https://www.nvidia.com/en-us/data-center/tesla-t4/) · [CUDA precision support](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/compute-capabilities.html) · [L4 specifications](https://www.nvidia.com/en-us/data-center/l4/) · [Colab availability](https://research.google.com/colaboratory/faq.html) · [Modal GPU types](https://modal.com/docs/guide/gpu)

## Preflight and reproducible configuration

The inspection command reads the existing checkpoint header and optional dataset metadata. It does not launch training or download artifacts.

```bash
python -m scripts.inspect_langgap_lora --assets artifacts/phase5/assets
```

The installed LeRobot 0.4.4 parser validated the JSON and the exact policy flags below without loading data or model tensors. The local RTX 4050 reported native BF16 support. Neither check measures peak training VRAM or proves FP16 execution on T4.

For an approved run, export the training-only dataset to the path in the JSON, validate the exact observations and actions, and stage the full `HuggingFaceTB/SmolVLM2-500M-Instruct` snapshot at `4cde9d208e19519c36917aa170fffc7e381aa0ad`. The training-loader snapshot must include weights for the original BF16 bootstrap. The pinned LeRobot trainer inherits normalization from dataset metadata when loading a pretrained policy. Preserve the base action and state normalization in this pilot by copying its stored mean/std into the derived training dataset's metadata and recording the change and the computed training-only statistics separately. Verify the saved preprocessor and postprocessor match that frozen state/action contract. Preserve task strings during the export. Use the BF16 recipe only after verifying device support. The following command starts training and is for an approved pilot.

```bash
HF_HUB_OFFLINE=1 ACCELERATE_MIXED_PRECISION=bf16 lerobot-train \
  --config_path=configs/langgap_lora_pilot.json \
  --policy.path="$PINNED_SMOLVLA_MODEL" \
  --policy.vlm_model_name="$PINNED_FULL_VLM" \
  --policy.push_to_hub=false \
  --policy.optimizer_lr=0.0003 \
  --policy.scheduler_warmup_steps=25 \
  --policy.scheduler_decay_steps=500 \
  --policy.scheduler_decay_lr=0.00003
```

## Evaluation requirement

Choose a candidate on a held-out development split with grouped demonstration lineage and disjoint simulator starts. Evaluate the frozen candidate and original model with the same checkpoint processors, prompts, noise, horizon and simulator settings. First test a small paired gate of two conditions and five starts each on one known same-scene layout and two held-out layouts, for 30 episodes per arm. Score target contact, faithful placement, wrong-target placement, canonical retention and step limits. For a candidate that passes, use the 100-pair canonical protocol and the held-out CF-Object protocol, or an explicitly separate LangGap layout split with matched conditions. Budget tens of minutes per 100-episode arm on the local GPU and record exact task IDs and starting states. Reserve Jetson engine rebuilding and native revalidation for a separately approved deployment experiment. [Standard LIBERO evidence](LIBERO_OBJECT_EVALUATION.md) · [Generalization protocol](LIBERO_CF_CAG_PLAN.md)
