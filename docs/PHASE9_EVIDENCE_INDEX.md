# Phase 9 · Evidence index and audit procedure

Use this index to move from a claim to its measurement, code and original recording. Public summaries contain selected paths relative to `artifacts/`, source hashes and values. The retained checkout and Jetson contain the original run files. The public repository supports aggregate checks without those private files. The SHA-256 identifies each archived source for owners of the original files.

| Phase and measurement | Public evidence | Original evidence and audit check |
| --- | --- | --- |
| **1. Physical inventory** | [Hardware report](PHASE1_JETSON_REPORT.md) · [Diagnostic receipt](data/phase9/device.json) | Original CLI JSON, native commands and eight-test log were fetched from the Jetson. System version, usable RAM, storage and package inventory came from the CLI and independent commands in the report. The original receipt and command output contain local paths. |
| **2. Checkpoint baseline and normalization** | [Baseline and action-scale tables](PHASE2_SMOLVLA_REPORT.md) · [SO-100 run receipts](data/phase9/so100.json) | `phase2/{baseline,baseline-replay,reference-normalization}/benchmark.json` contains timing samples and network predictions against raw targets. Recomputed both timing boundaries and demonstration/hold errors. The initial normalized and checkpoint-default runs use identical input windows. |
| **2.5. Floating precision** | [Dtypes, component profile and action errors](PHASE2_5_BENCHMARK_REPORT.md) · [SO-100 run receipts](data/phase9/so100.json) | `phase25/{1,2}-{fp32,fp16,bf16}/benchmark.json`, `tegrastats.csv`, `comparison.json`, `action-audit.json`. The matched comparator reproduced the comparison. The independent action audit checks the degree grid, window alignment and gripper scale. Native-only failures are retained. |
| **3. Packed PTQ** | [Archives, latency, numeric error and kernel probes](PHASE3_PTQ_REPORT.md) · [SO-100 run receipts](data/phase9/so100.json) | `phase3/{comparison.json,variants.csv,weight_reconstruction.json,MODEL_SIZES}` plus per-variant `benchmark.json`, telemetry and TensorRT inspector. The comparator reproduced the published rows, weights coverage and FP16 pairing. The fake W4 and activation Q/DQ runs are software references. |
| **3.5. Hardware-aware quantization** | [Native trace, shape and integrated policy tables](PHASE3_5_HARDWARE_REPORT.md) · [Source receipts and kernel probes](data/phase9/so100-probes.json) | `phase35/*-kernels.json`, `*.sqlite`, `micro.json`, `comparison.json` and the per-variant JSON, including `trt-gate-pilot/`. Recomputed the six matched policy comparisons and checked the additional TensorRT pilot's timing and action scores. GPU hardware counters remained unavailable on this Jetson. |
| **4. SVD and Tensor Train Matrix** | [Rank and direct-contraction results](PHASE4_TENSOR_COMPRESSION_REPORT.md) · [Rank-quality plot](figures/phase4-rank-quality.svg) · [TT and timing probes](data/phase9/so100-probes.json) | `phase4/{comparison.json,factor-audit.json,tensor-train.json,micro.json}` and all `benchmark.json` outcomes. Recomputed the policy table, bracketing controls and reload pairing. The TT numerical and timing probe is a separate single-layer experiment. |
| **4.5. Activation-aware SVD** | [Calibration, sensitivity and held-out results](PHASE4_5_ACTIVATION_AWARE_REPORT.md) · [Pareto graph](figures/phase45-pareto.svg) · [SO-100 run receipts](data/phase9/so100.json) | `phase45/{freeze.json,plans.json,sensitivity.json,hardware.json}` and `phase45/{validation,heldout}/comparison.json`. Recomputed both comparisons and checked the frozen selection hash, same-rank control and held-out membership. |
| **5. First LIBERO deployment** | [Closed-loop episode and transport tables](PHASE5_LIBERO_REPORT.md) · [Run receipts](data/phase9/libero.json) · [Recorded pilot](media/phase5-libero-jetson.gif) | `phase5/comparison-both.json` and four `episode.json` and `steps.jsonl` pairs. Recomputed paired outcome counts and the inference times from all executed-step traces. The Windows-clock network check used separate probe files. |
| **6. TensorRT and native W8A8** | [Matched engine results, precision coverage and action-horizon pilot](PHASE6_TENSORRT_REPORT.md) · [Run and profiler receipts](data/phase9/libero.json) | `phase6/jetson-evidence/bench-*/benchmark.json`, `audit.json`, engine inspectors, CUDA traces, and `closed-comparison.json` for simulator cases. Recomputed serialized model timing and board energy using matching input and noise hashes. Native kernel claims use inspector types/tactics and trace launches. |
| **6.5. Pareto selection** | [Measured rows and profile outputs](data/phase65-final.json) · [Method and startup memory](PHASE6_5_PARETO_REPORT.md) · [Plot](media/phase65-pareto.svg) | `phase65/{timing,memory,closed}/`, `final.json`, `w4-probe-opt3/`. Rebuilt the public rows from timing CSV/JSON, CUDA allocation summaries and episode traces. The result matched at published precision. A few floating-point reduction results differed below the displayed precision. |
| **7. Triton gRPC** | [Replays and transport](data/phase7-edge.json) · [PyTorch versus Nsight memory](data/phase7-memory-audit.json) · [Worker and Docker hardening](data/phase7-hardening.json) | `phase7/triton-loopback-verified/`, `phase7/{triton-closed,triton-network}/` and `phase7-hardening/`. Recomputed the Triton replay, episode and network claims. The memory audit replays native CUDA allocation traces. The separate hardening receipt binds switching and unload behavior to the follow-up Docker and native runs. |
| **8. Private live monitor** | [Rollout, overhead, controls and traces](data/phase8/) · [Technical report](PHASE8_MONITORING_REPORT.md) · [Browser time-lapse](media/phase8-demo.mp4) · [Simulator recording](media/phase8-libero.mp4) | Public step/telemetry CSV and ABBA replay archive. Recomputed aggregate RTT and p95, matched result counts and the recorded board energy. The final snapshot and browser capture show real successful completion. The tests used the original validated native and Compose processes. |
| **9. Frozen service regression** | [Final on-device replay](data/phase9/final-service-replay.json) | `phase9/final-service-replay/{session,speed,memory}.json`. Replayed the 12 matched observations per profile over Jetson loopback. Both returned the archived Phase 6.5 action arrays byte for byte, and the gateway finished unloaded. |

The two model families have different checkpoints, actions and experimental splits. Matching latency applies within the indicated experiment. The figure of 825 ms for staged SO-100 W8 belongs with the Phase 3.5 FP16 control at 818 ms. The historical Phase 3 packed runtime illustrates the previous implementation cost. The Phase 6 single-run table and the Phase 6.5 median-of-round-means table describe separate captures. [Phase 3.5 matched table](PHASE3_5_HARDWARE_REPORT.md#full-policy-results) · [Phase 6.5 historical reference](PHASE6_5_PARETO_REPORT.md#historical-reference)

## Public and retained replay

From a fresh checkout, the first command uses Python's standard library to verify the public evidence. The second runs the software tests and reports skips for unavailable platform dependencies.

```bash
python -m scripts.audit_portfolio
python -m unittest discover -s tests -v
```

With the retained board archives, verify the original measurements and rebuild the final LIBERO table. The Phase 1 original diagnostic, native command output and test log live under `artifacts/phase9/original-phase1/` in this audit layout. The remote originals are the `phase1-jetson.*` and `phase1-jetson-*` files at the top of the Jetson's ignored `artifacts/` directory. The output paths below keep the existing evidence intact.

```bash
python -m scripts.audit_portfolio --archive artifacts
python -m scripts.analyze_phase65 --matrix artifacts/phase65 --closed artifacts/phase65/closed \
    --output artifacts/phase9/rechecked-phase65.json
python -m scripts.audit_edge_profiles --archive artifacts/phase65 \
    --output artifacts/phase9/rechecked-memory.json
python -m scripts.summarize_edge --benchmark artifacts/phase7/triton-loopback-verified \
    --episodes artifacts/phase7/triton-closed --cases 1 --probes artifacts/phase7/triton-network \
    --output artifacts/phase9/rechecked-triton.json
```

Original measurements can also be regenerated on suitable hardware with the commands linked under each phase. Expect timing, energy and temperature to vary with clocks, thermal state, carrier and power mode. Establish a local matched control, retain sample-level data and distinguish a reproduced numerical result from a newly measured performance point. [Per-phase setup commands](REMOTE_WORKFLOW.md)

## Public release and checks

| Area | Audit result and boundary |
| --- | --- |
| Source and tests | Reviewed source paths from asset staging and evaluation through export, native serving and browser controls. The final phase changes audit tooling, evidence and docs while keeping the application and deployed configuration frozen. All 74 tests passed on the Jetson. WSL skipped two optional tests after discovering the same 74. |
| Dependency management | Separate Jetson and WSL package locks, pinned CUDA-wheel checksums, model revision and hashes, a Triton archive receipt and a digest-pinned L4T image are retained. `pip check` passed in both existing environments. Most Python distributions are version-pinned without hashes. `pip check` covers dependency consistency. |
| Secrets and private data | Tracked content, Git history and the decompressed replay archive were checked against known private connection values and common key/token patterns. Credentials and most originals remain under ignored paths. This is a scoped repository scan. |
| Service security | The model and monitor interfaces were checked for loopback configuration, authentication at the dashboard, same-origin management and lease enforcement. Existing Compose evidence records anonymous HTTP `401` and foreign `Host` or origin `403`. The setup is intended for private SSH-forwarded access. |
| Licensing | The repository has no project-level `LICENSE` file. The portfolio keeps the upstream attribution and explicit downloads for model, dataset and vendor packages. Upstream terms apply individually. The public videos capture local simulation and dashboard output. [GitHub licensing reference](https://docs.github.com/en/repositories/managing-your-repositorys-settings-and-features/customizing-your-repository/licensing-a-repository) · [Pinned LIBERO model card](https://huggingface.co/HuggingFaceVLA/smolvla_libero/tree/6721902bc4d61e50a3bfdb11dfb4cb626f05d102) |

Nsight Compute hardware counters were unavailable under the board's existing permissions. Verification covers computation from the retained runs, public artifacts and the final tests in the existing environments. [Negative results and measurement limitations](PHASE9_TECHNICAL_REPORT.md)
