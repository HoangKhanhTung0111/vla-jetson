# Hardware-Aware SmolVLA Compression and Edge Deployment

This project asks which model and runtime optimizations improve vision-language-action inference on a physical **NVIDIA Jetson Orin NX 16GB**. It follows SmolVLA from an offline SO-100 baseline through quantization and low-rank experiments, then deploys a separate LIBERO policy in closed-loop simulation with a gRPC service and live monitoring.

**[Open the public portfolio demo ↗](https://hoangkhanhtung0111.github.io/vla-jetson/)** · Read-only replay with actual LIBERO footage, recorded Jetson telemetry, and benchmark comparisons. No login or Jetson required.

The authenticated Jetson dashboard also includes a [private VLA Playground](docs/PLAYGROUND.md) with all ten standard LIBERO-Object scenes, both cameras, and matched deployment-profile comparisons.

- **6.60× FP16 model speedup** on 12 matched LIBERO inputs. PyTorch averaged 1,492.88 ms per chunk and TensorRT FP16 averaged 226.17 ms. [Phase 6 results](docs/PHASE6_TENSORRT_REPORT.md#matched-jetson-validation) · [Timing evidence](docs/data/phase9/libero.json)
- **146.66 ms per chunk** for the fastest validated LIBERO configuration in the repeated Phase 6.5 study. It combines selective native W8A8, an expert CUDA Graph, and five denoising updates. The matching TensorRT FP16 graph and schedule measured 148.87 ms by the same estimator. [Phase 6.5 results](docs/PHASE6_5_PARETO_REPORT.md#repeated-jetson-timing-results) · [Pareto data](docs/data/phase65-final.json)
- **94.60 ms per chunk, 0.653 GB deployable, and 100/100 LIBERO-Object** (129/130 across all four LIBERO suites) for the subsequent **Standalone Lean TRT + Vision SmoothQuant W8A8** deployment of `lerobot/smolvla_libero_plus` (450M) on the same Jetson Orin NX. Time-aligned async prefetch (`L=3`) eliminates 100% of 20 Hz deadline stalls (`0/589`), and visual OOD perturbations score **50/50 (100%)**. [Full report](docs/SMOLVLA_PLUS_TRT_REPORT.md) · [Summary JSON](docs/data/smolvla-plus-summary.json)
- **Packed INT4 cut the SO-100 archive by 56.2%** while making inference slower. Profiling isolated the dense weight reconstruction and extra kernel launches. This result motivated the separate runtime experiments. [Phase 3 results](docs/PHASE3_PTQ_REPORT.md#runtime-and-model-storage) · [Phase 3.5 traces](docs/PHASE3_5_HARDWARE_REPORT.md#diagnosing-the-regression)

## Live demos

| Robotics simulation | Edge monitoring and model controls |
| --- | --- |
| ![Actual LIBERO Object rollout driven by Jetson FP16 inference, showing agent and wrist views](docs/media/phase5-libero-jetson.gif) | ![Dashboard during an actual Speed-first LIBERO rollout](docs/media/phase8-dashboard.png) |
| WSL ran LIBERO/MuJoCo and the Jetson produced remote FP16 actions. [Original closed-loop report](docs/PHASE5_LIBERO_REPORT.md#physical-jetson-results) | The browser switches profiles and displays live device, service and task progress. [Dashboard time-lapse](docs/media/phase8-demo.mp4) · [Simulator video from that run](docs/media/phase8-libero.mp4) |

In the recorded Phase 8 Speed-first episode, the Object task completed in **151 simulator steps** and **27.40 s** of WSL wall time. All 38 predicted chunks matched the earlier run for the same task, seed and initial state. [Episode and comparison receipt](docs/data/phase8/rollout-summary.json)

## System architecture

```mermaid
flowchart LR
    subgraph Host[Local PC]
        Sim[LIBERO and MuJoCo in WSL]
        Browser[Browser dashboard]
    end
    subgraph Device[Jetson Orin NX]
        Gateway[gRPC inference gateway]
        Triton[Triton explicit model repository]
        Fast[Speed-first TensorRT worker]
        Small[Memory-first PyTorch worker]
        Dashboard[Authenticated Python monitor]
        Telemetry[tegrastats, CUDA driver, Triton metrics]
        Store[(SQLite history)]
    end
    Sim <-->|Observations and action chunks over SSH| Gateway
    Gateway <--> Triton
    Triton --- Fast
    Triton --- Small
    Browser <-->|SSH-forwarded HTTP| Dashboard
    Sim -->|Rollout progress and client timings| Dashboard
    Dashboard <-->|Profile control and gateway latency| Gateway
    Telemetry --> Dashboard
    Dashboard --> Store
```

Triton loads a single profile at a time. The gateway validates observations and protects the one inference slot with an episode lease. Dashboard management is token-authenticated on loopback and forwarded over SSH. [Service design](docs/PHASE7_EDGE_REPORT.md#protocol-and-service-behavior) · [Monitoring architecture](docs/learning/PHASE8_MONITORING_WALKTHROUGH.md)

## SO-100 · Offline compression experiments

The `lerobot/smolvla_base` policy was evaluated on `lerobot/svla_so100_pickplace`. Its chunk has 50 steps and six absolute controls. The first five axes are on the legacy degree grid, and the gripper stays in its recorded scale. The baseline audit identified a checkpoint-statistics key mismatch and used separate episodes for normalization. Hold-state had lower first-action error than the floating-point models. Mixed FP16 and BF16 reduced full-chunk RMSE in the sampled windows. [Baseline and calibration audit](docs/PHASE2_5_BENCHMARK_REPORT.md) · [Sanitized measurement receipts](docs/data/phase9/so100.json)

### Packed quantization · Phase 3 matched replay

| Variant | Mean model latency (ms/chunk) | Archive (MB) | Peak Torch CUDA allocated (GiB) | Full-chunk MAE vs FP16 |
| --- | ---: | ---: | ---: | ---: |
| FP16 control | 849 | 900.32 | 0.898 | 0.00 |
| Packed W8A16 | 1,231 | 573.19 | 0.678 | 0.18 |
| Packed W4A16 | 1,803 | 394.16 | 0.523 | 3.02 |
| Fake W4A16 | 812 | 900.37 | 0.898 | 3.02 |
| W8A8 Q/DQ reference | 1,742 | 573.33 | 0.684 | 2.90 |

These are storage and allocator measurements on the same windows and initial noise. The eager packed implementations reconstruct FP16 weights at inference time. Fake quantization rounds weights and then uses dense floating-point arithmetic. In Phase 3.5, restoring packed W8 weights once during startup gave **825 ms** versus its own **818 ms** FP16 control. The disk archive stayed smaller and the live CUDA peak returned to roughly FP16 levels. Native-kernel probes confirmed low-precision execution for selected shapes. They did not beat the full-policy FP16 baseline. [Phase 3 table](docs/PHASE3_PTQ_REPORT.md#runtime-and-model-storage) · [Phase 3.5 policy and profiler evidence](docs/PHASE3_5_HARDWARE_REPORT.md)

### Low-rank and tensor-network compression · Phases 4–4.5

- **Truncated SVD.** A broad rank plan cut archive bytes by **41.3%** and audited linear FLOPs by **50.9%**. Mean latency remained above both bracketing FP16 runs and demonstration RMSE rose from **14.78 to 25.70**. [Rank-quality plot](docs/figures/phase4-rank-quality.svg) · [Storage-latency plot and model results](docs/PHASE4_TENSOR_COMPRESSION_REPORT.md#measured-svd-policy-results)
- **Activation-aware SVD.** The weighted **10.41%** plan improved paired drift at the same rank budget and exceeded the frozen quality limit. The held-out plan that passed saved **2.10%** on disk, with **815.92 ms** inside its **813.28–817.26 ms** FP16 bracket. [Quality limits and held-out results](docs/PHASE4_5_ACTIVATION_AWARE_REPORT.md#held-out-results) · [Pareto plot](docs/figures/phase45-pareto.svg)
- **Tensor Train Matrix.** A direct contraction ran on the Jetson for an expert gate and was slower than the dense operator in that prototype. It stayed an isolated experiment. [Tensor Train probe](docs/PHASE4_TENSOR_COMPRESSION_REPORT.md#tensor-train-feasibility-on-the-real-expert-gate)

## LIBERO · Runtime optimization and deployment trade-offs

The Panda simulator uses `HuggingFaceVLA/smolvla_libero`, two RGB views, eight state values and seven relative control values. It is a separate checkpoint, robot and metric scale from SO-100. Phase 6 tests the FP16 backend change before adding verified native INT8. Phase 6.5 repeats the same 12 offline validation inputs three times per configuration. Closed-loop results come from a separate matched set of four held-out episodes for the four selected runtimes. [Checkpoint contract](docs/PHASE5_LIBERO_REPORT.md#checkpoint-and-simulator-contract) · [Matched protocol](docs/PHASE6_5_PARETO_REPORT.md#matched-protocol)

In a separate **100-pair LIBERO-Object evaluation**, original PyTorch on an RTX 4050 succeeded in **91/100** episodes and Speed-first on the Jetson succeeded in **94/100**. Both used ten canonical tasks, ten identical starts per task, matched initial noise and ten actions before replanning. The benchmark page lists success by task and keeps this study separate from the four-episode Phase 6.5 pilot. [Episode results and protocol](docs/LIBERO_OBJECT_EVALUATION.md) · [Public benchmark comparison](https://hoangkhanhtung0111.github.io/vla-jetson/benchmarks.html)

The next language-grounding studies are specified in the [LIBERO-CF and training-free CAG plan](docs/LIBERO_CF_CAG_PLAN.md) and [LangGap LoRA feasibility report](docs/LANGGAP_LORA_FEASIBILITY.md).

| Phase 6.5 configuration | Model ms/chunk | Peak board RAM (MiB) | Traced steady CUDA (GiB) | Deployable GB | Est. board J/chunk | FP16 drift MAE | Held-out success |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| PyTorch FP16 | 1,492.96 | 6,149 | 1.569 | 1.22 | 17.23 | 0.00000 | 2/4 |
| PyTorch static FP16 | 1,476.63 | 6,275 | 1.569 | 1.22 | 17.20 | 0.00016 | — |
| TensorRT FP16 | 226.89 | 7,253 | 2.656 | 2.23 | 4.19 | 0.00066 | 2/4 |
| Selective W8A8 | 220.56 | 7,278 | 2.602 | 2.19 | 4.07 | 0.00139 | — |
| Maximum W8A8 | 188.16 | 7,117 | 2.179 | 1.79 | 3.26 | 0.08054 | Drift gate failed |
| TensorRT FP16 + expert graph | 181.70 | 7,345 | 2.295 | 2.23 | 3.60 | 0.00066 | — |
| TensorRT FP16 + five updates | 169.93 | 7,198 | 2.656 | 2.23 | 3.19 | 0.00633 | — |
| TensorRT FP16 + expert graph + five updates | 148.87 | 7,158 | 2.295 | 2.23 | 2.95 | 0.00633 | 2/4 |
| Selective W8A8 + expert graph | 178.98 | 7,442 | 2.240 | 2.19 | 3.47 | 0.00139 | — |
| Selective W8A8 + five updates | 167.83 | 7,316 | 2.602 | 2.19 | 3.18 | 0.00622 | — |
| Selective W8A8 + expert graph + five updates | 146.66 | 7,251 | 2.240 | 2.19 | 2.85 | 0.00622 | 2/4 |

Latency is the median of three round means. The RAM column is the sampled whole-board peak in the unprofiled timing runs. The CUDA column uses separate Nsight allocation traces, which include TensorRT allocations. Jetson shares physical memory between the CPU and GPU, so the two columns overlap. Deployable size counts checkpoint, processor/tokenizer files and required engine plans. Estimated board energy integrates the input rail. A dash denotes an unevaluated closed-loop cell. [Memory methodology, startup values and raw evidence](docs/PHASE6_5_PARETO_REPORT.md#loading-and-steady-state-memory)

![Phase 6.5 Pareto plots for runtime memory, action drift, held-out success and board energy](docs/media/phase65-pareto.svg)

- **Speed-first** uses selective W8A8 with an expert CUDA Graph and five updates. **Memory-first** uses eager PyTorch FP16. **Balanced** also selects eager FP16 under the published minimax rule and tie-break. The FP16 graph-plus-five configuration is the third nondominated choice among the runtimes with matched episodes. [Decision rule and profiles](docs/PHASE6_5_PARETO_REPORT.md#deployment-frontier-and-profiles)
- **Serving and monitoring.** Native Triton and Docker Compose passed matched action replay. On the recorded Object case, synchronous replanning succeeded for both profiles and one-step prefetch reached the step cap for both. Phase 8 monitoring changed mean loopback RTT by **+0.11%** on Speed-first and **+1.19%** on Memory-first across four replay blocks. [Scheduler and service evidence](docs/PHASE7_EDGE_REPORT.md#closed-loop-through-triton) · [Monitoring overhead](docs/PHASE8_MONITORING_REPORT.md#monitoring-overhead)

## Multi-Family Edge VLA Selection & Sub-100 ms Optimization

After establishing the Phase 1–9 SmolVLA 605M baseline, the project compared four VLA families for Franka Panda control on the physical **Jetson Orin NX 16GB** (`MAXN` mode `0`) across **inference latency**, **memory**, **deployable disk size**, and **task accuracy** (canonical + in-scene object-swap stress suites), then applied a four-stage optimization pipeline to `lerobot/smolvla_libero_plus` (450M).

| Model family & runtime | Latency (`ms/chunk`) | Memory footprint | Disk size | Est. energy | Canonical accuracy | S0 swap (`/10`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`SmolVLA-Plus 450M` Zero-Torch C++/CUDA `b2-vis-sq-cpp-so`** (Orin NX, 5st) | **`90.3`** (srv `90.6`) | **`VmRSS 1,265 MiB`** (`+441 MiB` RAM, no PyTorch) | **`0.653 GB`** | **`1.97 J`** | **`20/20`** live (`object`+`goal`) | `2/10` (ref) |
| **`SmolVLA-Plus 450M` Lean TRT `b2-vis-sq`** (Orin NX, 5st) | **`94.6`** (live `93.9`) | **`VmRSS 1,946 MiB`** (`25.5 MiB` CUDA alloc) | **`0.653 GB`** | **`2.10 J`** | **`100/100`** (`129/130` 4-suite) | `2/10` |
| `SmolVLA 605M` Speed-first TRT (Orin NX, 5st) | `146.7` | `+2,262 MiB` RAM (`2.24 GiB` CUDA) | `2.19 GB` | `2.85 J` | `94/100` | `0–1/10` |
| `SmolVLA 605M` `vla.cpp` (Orin NX, 10st) | `315.3` | `+1,331 MiB` RAM | `1.13 GB` | `7.39 J` | — (`3/3` stock) | `1/10` |
| `VLA-Adapter-Pro 1.47B` (RTX 4050 eager) | `152.5` (4050) | `3,629 MiB` CUDA | `2.94 GB` | — | — (`99.6%` paper) | `2/10` |
| `π0.5-LIBERO 3B` `Q8_0` / `Q4_0` (Orin NX) | `739.3` / `749.3` | `+2,826` / `+1,844 MiB` RAM | `6.76` / `5.77 GB` | `15.33` / `15.53 J` | — (`2/2` / `1/2` S0) | **`4/10`** |

- **Four-stage Jetson optimization (`lerobot/smolvla_libero_plus` 450M, `MAXN`):**
  `torch-fp16` (`910.93 ms`, `13.28 J`, `0.912 GB`) → `trt-selective-graph-5` (`125.93 ms`, `2.67 J`, `1.544 GB`, `177/180` across 4 suites, 5-min soak `+0.58 ms` drift / `0.00 MiB` CUDA leak) → **Lean TRT** (`117.79 ms`, `2.57 J`, `0.731 GB`, `+611 MiB` RAM, zero `lerobot`/`transformers`, `mae = 1.10e-9`) → **`b2-vis-sq`** (`94.60 ms`, `2.10 J`, `0.653 GB`, **9.63× speedup**, Vision SmoothQuant W8A8 `α=0.5`, `129/130` = `99.2%`).
- **Real-time control & visual robustness (`b2-vis-sq`, live Jetson):** Time-aligned async prefetch (`L=3`, `40` tasks) cut 20 Hz deadline misses from **`582/582` (100%) → `0/589` (0.0%)** while holding **`39/40` (97.5%)**; adding linear EEF blending (`B=4`) cut boundary velocity jump **`−49.5%`** (`0.999×` interior motion) and jerk **`−23.9%`** (`37/40`). Visual OOD perturbations (`clean`, `dark −35%`, `bright +35%`, Gaussian `σ=10`, `shift 8 px`) scored **`50/50` (100%)**.
- **Zero-Torch C++/CUDA TensorRT runtime (`b2-vis-sq-cpp-so`, `MAXN`):** Replacing PyTorch (`libtorch_cuda.so`) with native C++/CUDA `libnvinfer` 10.3 + fused GPU bilinear RGB preprocessing + a 5-step GPU-resident CUDA Graph drops latency to **`90.28 ms` inference / `90.55 ms` server** (**`1.973 J/chunk`**, **`1.14 s` cold load**, **`VmRSS 1,217–1,265 MiB`**, **`+441 MiB` board RAM**; `0.0` graph-vs-nograph MAE; **`20/20` live** on `libero_object` + `libero_goal` at `90.78 ms`). Zero-Torch Python (`+383 MiB` RAM, `100.31 ms` GPU, `138.67 ms` server due to CPU NumPy resize) is kept as an ablation.
- **Reports:** [SmolVLA-Plus TRT & multi-family report](docs/SMOLVLA_PLUS_TRT_REPORT.md) · [Summary JSON](docs/data/smolvla-plus-summary.json) · [π0.5 prompt pilot](docs/PI05_PROMPT_PILOT.md) · [Alternative checkpoints](docs/ALT_CHECKPOINTS_PILOT.md) · [LangGap fine-tuning](docs/LANGGAP_LORA_PILOT_REPORT.md).

## Reproduce

A standard Python 3.10+ installation can run the public evidence check and portable tests from the repository root. Hardware-specific tests skip when their prerequisites are absent.

```bash
python -m scripts.audit_portfolio
python -m unittest discover -s tests -v
```

On the Jetson, check the installed stack before staging either policy. The measured board used **L4T 36.4.7, CUDA 12.6 and TensorRT 10.3** with Python 3.10.12. [Original hardware receipt](docs/data/phase9/device.json) · [Diagnostic field checks](docs/DIAGNOSTICS.md#read-and-verify-the-diagnostic)

```bash
python3 -m venv --without-pip .venv
.venv/bin/python -m vla_jetson.diagnostics
```

| Reproduction target | Instructions |
| --- | --- |
| SO-100 checkpoint, dataset, CUDA wheel and Jetson tests | [Isolated environment and first run](docs/REMOTE_WORKFLOW.md#phase-2-smolvla) |
| LIBERO in WSL and the separate Panda checkpoint | [Simulator and policy setup](docs/REMOTE_WORKFLOW.md#phase-5-libero-closed-loop) |
| TensorRT exports, native INT8 verification and repeated Pareto runs | [TensorRT workflow](docs/REMOTE_WORKFLOW.md#phase-6-tensorrt-libero) · [Phase 6.5 measurement workflow](docs/REMOTE_WORKFLOW.md#phase-65-libero-pareto-analysis) |
| Triton, gRPC and the authenticated dashboard | [Native Triton and pinned image](deploy/phase7/README.md) · [Compose overlay, SSH and monitoring](docs/REMOTE_WORKFLOW.md#phase-8-jetson-dashboard) |
| Audit numeric claims and find raw sources | [Evidence index](docs/PHASE9_EVIDENCE_INDEX.md) · [Technical synthesis](docs/PHASE9_TECHNICAL_REPORT.md) |
| `smolvla_libero_plus` Lean TRT, SmoothQuant, async & OOD eval | [Report & commands](docs/SMOLVLA_PLUS_TRT_REPORT.md) · [scripts](scripts/smolvla_plus_trt.py) · [lean](scripts/smolvla_plus_lean.py) · [step2](scripts/smolvla_plus_step2.py) · [async](scripts/eval_async_control.py) · [OOD](scripts/eval_ood_robustness.py) |

## Limitations and negative results

- The SO-100 evaluations score agreement to recorded actions and paired prediction drift. Overlapping windows from a small number of episodes are correlated. Pretraining overlap with the public recordings is unknown. The two Object successes and two Spatial step limits per Phase 6.5 runtime apply to those four cases.
- Native INT8 improved some kernels, and only marginally improved the matched graph-plus-five policy against TensorRT FP16. Maximum W8A8 failed its offline drift gate. The fused TensorRT W4A16 probe stored a smaller engine and ran slower than the corresponding padded FP16 kernel.
- Hypotheses about DRAM and SM utilization have limited support because this board's Nsight Compute counters were unavailable. Sampled power and temperatures can miss transients. Network residuals include SSH, serialization and RPC scheduling. Monitoring results cover serialized replay and a single recorded deployment case.
- The clean-room setup depends on obtaining the pinned external checkpoints, datasets, vendor image and matching Jetson CUDA wheel. The public repository contains summaries and selected raw results. The full original checkpoints, profiler captures and all simulator episodes remain in retained local archives. [Reproduction levels and audit gaps](docs/PHASE9_EVIDENCE_INDEX.md)

## Project notes

This is a personal engineering and learning project. AI assistance contributed to implementation, tests, documentation and audit tooling. Measured results come from retained Jetson and simulator runs, with their measurement boundaries stated in the reports. The repository has no project-level license grant. Third-party models, data and packages retain their upstream terms. [Technical audit](docs/PHASE9_TECHNICAL_REPORT.md) · [Roadmap](ROADMAP.md) · [Learning log](LEARNING_LOG.md)

[Learning curriculum](docs/learning/PROJECT_LEARNING_CURRICULUM.md) · [Interview preparation](docs/learning/INTERVIEW_PREPARATION.md) · [Role-specific résumé bullets](docs/learning/RESUME_BULLETS.md)
