# Roadmap

Target hardware is the NVIDIA Jetson Orin NX 16GB. Each phase ends with a result that can be inspected and repeated. Phases 1, 2, 2.5, 3, and 3.5 were validated on the physical Jetson. [System validation](docs/PHASE1_JETSON_REPORT.md), [SmolVLA baseline](docs/PHASE2_SMOLVLA_REPORT.md), [Floating-point comparison](docs/PHASE2_5_BENCHMARK_REPORT.md), [PTQ report](docs/PHASE3_PTQ_REPORT.md), [Hardware-aware inference](docs/PHASE3_5_HARDWARE_REPORT.md)

| Phase | Engineering objective | Evidence to proceed |
| --- | --- | --- |
| **1. Environment and diagnostics** | Establish the repository, Python setup, system inventory, and testing and logging conventions. | Desktop tests pass. On the Jetson, capture a report, verify the board and stack, and record the results in the learning log. |
| **2. SmolVLA baseline** | Run a fixed SmolVLA checkpoint on recorded observations and instructions. Record action agreement, latency, and system resource use. | Complete on the Jetson. Thirty measured chunks and native telemetry are recorded with pinned inputs, alongside an action-scale check using separate reference episodes. |
| **2.5. Baseline refinement** | Validate action alignment and normalization, compare FP32 and mixed lower-precision modes, and profile model components. | Complete on the Jetson. Two matched sweeps use a fresh evaluation set, record per-joint errors against a hold-state baseline, and include telemetry, dtype audits, and stage profiles. |
| **3. INT8 and INT4 quantization** | Compare packed W8A16 and W4A16, component sensitivity, selective precision, and a separate W8A8 Q/DQ calibration. | Complete on the Jetson. Ten paired conditions, verified archives, per-layer reconstruction, and isolated backend probes document storage and compute separately. |
| **3.5. Hardware-aware quantized inference** | Diagnose the packed-weight latency regression, verify native CUDA and TensorRT tactics on observed shapes, and benchmark selective integration and startup staging. | Validated on the Jetson. W8 staging recovered near-FP16 latency. Native plans reduced live CUDA allocation and ran slower end to end. CUDA hardware counters were unavailable under the existing profiling permissions. |
| 4. SVD and tensor-network compression | Evaluate each factorization independently on selected layers and record ranks, reconstruction error, and resulting parameter counts. | Measure action quality and on-device speed with controlled inputs for each method. |
| 5. Hybrid compression | Combine selected low-rank and quantization configurations. | Compare against each standalone method under matched conditions and identify the configurations worth carrying forward. |
| 6. TensorRT optimization | Establish which model components can be exported and run through TensorRT. Record precision, shape profiles, and engine build settings. | Verify output parity and measure latency and memory using the same inputs and measurement boundaries as the baseline. |
| 7. Triton Inference Server and gRPC | Serve the validated inference path through Triton and exercise it with a gRPC client. | Reproduce startup and request behavior, and measure local inference and end-to-end client latency separately. |
| 8. Reproducible benchmarking | Package the measurement procedure and publish comparisons across the retained configurations. | Rerun from pinned inputs, versions, and device settings. Preserve raw measurements and document how the summaries were computed. |

## Benchmark protocol to establish in Phase 2

Record the model checkpoint, input revision, precision, device software inventory, power mode, clock and thermal conditions, warm-up policy, repetition count, and latency measurement boundaries. Use a fixed input set and action-quality metric across variants. Preserve per-run measurements so summaries such as median and p95 latency can be recomputed.
