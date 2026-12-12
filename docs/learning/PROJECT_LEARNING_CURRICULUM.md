# Project learning curriculum

Work through the steps in order. Each step ends with something to calculate, inspect or run. Use the public evidence for desktop exercises and the documented Jetson environment for device experiments. Keep new work under `artifacts/learning/` so the published results remain reproducible. [Project overview](../../README.md) · [Evidence index](../PHASE9_EVIDENCE_INDEX.md)

## 1. Prerequisites and setup

| Learn | Exercise | Check your understanding |
| --- | --- | --- |
| Python modules, virtual environments, Git and SHA-256 | Run `python -m scripts.audit_portfolio` from the repository root. Open a receipt and find the underlying checked-in result. Run `python -m unittest discover -s tests -v` and explain each dependency-related skip on your machine. | Explain why a hash binds a receipt to a file and why a version pin alone does not bind it to a specific wheel. |
| Linux and CUDA platform inventory | Run the diagnostic CLI. On Jetson, compare output with `uname -srm`, `nvpmodel -q`, `tegrastats` and `dpkg-query`. In the isolated environment, compare the TensorRT package inventory with the import result. | Describe L4T, CUDA toolkit and TensorRT as separate parts of the platform. |
| Tensors, matrix multiplication and action spaces | Draw both input contracts. Start at an image and state, then label the three model components and the action chunk dimensions. Track each axis when you slice the first action or average errors per dimension. | Explain why a tuned Panda checkpoint cannot be judged with the SO-100 demonstration table. |

Read the [diagnostic implementation](../../vla_jetson/diagnostics.py), [platform probes](../../vla_jetson/system_info.py), [hardware workflow](../REMOTE_WORKFLOW.md#run-on-the-board) and [SmolVLA data flow](PHASE2_WALKTHROUGH.md).

## 2. Mathematics and small exercises

| Topic | Implement or calculate | Explain aloud |
| --- | --- | --- |
| Normalization and error | Normalize and restore a vector using saved channel means and variances. Compute MAE and RMSE by hand for a small prediction, target and hold-state. Compare the first-action error to the whole-chunk error. | Distinguish agreement to a demonstration from paired drift. Identify which comparisons require identical observations and noise. |
| Low-bit arithmetic | Write a short exercise around `quantize` and `dequantize`. Start with symmetric INT8, add an asymmetric offset, then inspect per-row or group scales. Pack and unpack a signed INT4 vector with odd length. | Explain rounding, clipping, scale granularity, metadata bytes and signed nibble decoding. |
| SVD and Tensor Train Matrix | Factor a small dense matrix, plot its singular values, and measure output error as rank changes. Count `mn` versus `r(m+n)` weights. Run the toy TT-Matrix check, then read why a direct contraction can still create costly intermediates. | Predict when a FLOP reduction can lose to smaller GEMMs, memory traffic and launch overhead. |
| Activation-aware factorization | Make two input channels with very different second moments. Compare vanilla and weighted low-rank output error at the same rank. Explain how sequential reuse changes the input distribution for later layers. | Explain the regularized moment transform and why a calibration or validation window cannot be promoted to held-out evaluation. |
| Statistics and trade-offs | Recompute mean and p95 from the public samples. Integrate sampled board power with a trapezoid. Apply dominance to three invented candidates under latency and memory, then check the real profile rule. | Defend your timing boundaries and distinguish a confidence interval on recorded episode outcomes from a suite-wide reliability claim. |

Read [metric functions](../../vla_jetson/benchmark_metrics.py), [quantization](../../vla_jetson/quantization.py), [SVD](../../vla_jetson/low_rank.py), [TT direct contraction](../../vla_jetson/tensor_train.py) and [activation-weighted fitting](../../vla_jetson/activation_svd.py).

## 3. Walk through the real code

| Module | Practical exercise | Evidence of mastery |
| --- | --- | --- |
| SO-100 evaluation | Trace one trial from a pinned dataset episode through synchronized window sampling, normalization, fixed noise and the action score. Look up the matching hold-state row. | Identify the original normalization mismatch and the change that makes the hold-state comparison meaningful. [Phase 2.5 walkthrough](PHASE2_5_WALKTHROUGH.md) |
| Software PTQ and native probes | Follow a packed weight through a Linear replacement. Compare the dispatch of fake W4, packed W4 and startup-staged W8. Find where the native adapter converts or aligns tensors. | State exactly what is stored and what arithmetic runs for each path. [Quantization walkthrough](PHASE3_QUANTIZATION_WALKTHROUGH.md) · [Native kernel walkthrough](PHASE3_5_WALKTHROUGH.md) |
| Low-rank selection | Follow the plan loader to the two-factor forward path. Read the weighted validation comparison, and trace the frozen receipt into held-out scoring. | Explain why the 10% plan was rejected and why the accepted result did not establish a latency gain. [Tensor compression walkthrough](PHASE4_TENSOR_COMPRESSION_WALKTHROUGH.md) · [Activation-aware walkthrough](PHASE4_5_WALKTHROUGH.md) |
| TensorRT and profiling | Find the vision, prefix and expert ONNX boundaries. Trace explicit Q/DQ through engine inspection and the selected integer kernels. Study the memory samples before load and after graph capture. | Attribute the matched FP16 gain, the smaller selective-INT8 contribution and the effect of fewer updates separately. [TensorRT walkthrough](PHASE6_TENSORRT_WALKTHROUGH.md) · [Pareto walkthrough](PHASE6_5_PARETO_WALKTHROUGH.md) |
| WSL simulation and edge serving | Decode an observation from the protobuf contract. Walk start, predict and stop against an episode lease. Compare fresh synchronous observations with one-step prefetch. | Mark where the runtime enforces model identity, request ordering and the protected inference slot. [Simulation walkthrough](PHASE5_SIMULATION_WALKTHROUGH.md) · [Triton and gRPC walkthrough](PHASE7_EDGE_WALKTHROUGH.md) |
| Dashboard and operational validation | Read one JSON sample and locate the sources of CPU, board RAM, CUDA free, Triton pending and service latency. Compare separate load/unload timings. Use the saved Compose test responses to trace authentication and same-origin checks. | Explain the shared memory boundary, RTT residual, throughput window and why a successful health probe is distinct from a successful rollout. [Monitoring walkthrough](PHASE8_MONITORING_WALKTHROUGH.md) |

## 4. Reproduction exercise and interview checkpoint

1. **Desktop evidence review.** Run the public audit and reproduce the packed INT4 archive reduction and Phase 6 FP16 speed ratio with a calculator. Check the Phase 6.5 table's units and aggregate for each row.
2. **Jetson replay.** Using the documented environment, run the unit suite, then replay the hashed observations with the documented matching power mode, warm-ups and noise. Record the model timing separately from client RTT. Compare your replay to a same-session control. [Remote workflow](../REMOTE_WORKFLOW.md)
3. **Closed-loop debugging.** Trace the recorded LIBERO episode to the first prediction. Explain how to detect an action alignment error even if an episode succeeds. Reproduce with a private forwarded dashboard if the same environment is available. [Phase 8 reproduction](../REMOTE_WORKFLOW.md#phase-8-jetson-dashboard)
4. **Research judgment.** Make a one-slide comparison of the strongest gain and the most informative failure. Include controls, sample counts, the quality gate and an unresolved limitation. Practice explaining why the matched task outcomes and reported speedup have different scopes. [Interview questions](INTERVIEW_PREPARATION.md) · [Résumé options](RESUME_BULLETS.md)
