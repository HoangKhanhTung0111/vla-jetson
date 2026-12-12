# Résumé bullets · Jetson SmolVLA portfolio project

Choose the set closest to the role. The links are evidence for interview preparation. Keep the project attribution as AI-assisted and use these bullets to describe work you can explain and reproduce.

## Edge AI / Model Optimization Engineer

- Benchmarked a pretrained SmolVLA policy on Jetson Orin NX 16GB using paired observations and fixed denoising noise. Packed INT4 cut the SO-100 model archive by **56.2%**, while CUDA profiling traced its latency regression to dense reconstruction and extra kernel launches. [Packed measurements and execution trace](../PHASE3_5_HARDWARE_REPORT.md#diagnosing-the-regression) · [Archive measurements](../PHASE3_PTQ_REPORT.md#runtime-and-model-storage)
- Evaluated post-training quantization, direct SVD factors and activation-aware rank selection. A held-out weighted SVD plan reduced archive size by **2.10%** within the frozen action-quality limits, with latency inside the matched FP16 bracket. Documented the rejected larger compression budgets. [Held-out results](../PHASE4_5_ACTIVATION_AWARE_REPORT.md#held-out-results)
- Compared **11** repeated LIBERO runtime configurations across latency, traced CUDA allocations, sampled board RAM, deployment size, energy and task outcome. Selected speed-first and memory-first profiles using a quality-filtered Pareto analysis. [Repeated measurements and selection](../PHASE6_5_PARETO_REPORT.md)

## NVIDIA AI/ML Engineering Intern

- Exported SmolVLA's vision, language-prefix and flow-matching expert graphs to TensorRT on Jetson Orin NX. Matched FP16 inference fell from **1,492.88 to 226.17 ms per chunk**, a **6.60×** speedup on the measured LIBERO inputs. [Matched FP16 result](../PHASE6_TENSORRT_REPORT.md#matched-jetson-validation)
- Verified native INT8 execution with explicit Q/DQ graphs, TensorRT inspector data and Nsight traces. Screened selective and maximum coverage using matched action drift and preserved the failed maximum-coverage result. [Precision audit and drift gate](../PHASE6_TENSORRT_REPORT.md#native-int8-coverage)
- Compared CUDA Graph capture and shorter denoising schedules under matched conditions. The fastest combined profile measured **146.66 ms per chunk** and matched the FP16 baseline's **2/4** outcome on the four held-out simulator cases. [Pareto timing and paired rollouts](../PHASE6_5_PARETO_REPORT.md#additional-matched-libero-episodes)

## Jetson Edge AI & Backend Engineer

- Deployed a versioned SmolVLA Triton repository behind a gRPC gateway with explicit profile selection, health endpoints and episode leases. Validated **48** bitwise-matched action chunks in Docker Compose across opposite switching orders. [Compose validation](../PHASE7_EDGE_REPORT.md#unload-fix-and-docker-validation)
- Integrated WSL LIBERO simulation with Jetson inference and a private browser dashboard for native telemetry and profile management. Recorded the Speed-first Object trial completing in **151 steps**, with all **38** predicted chunks matching the corresponding prior case. [Rollout receipt](../data/phase8/rollout-summary.json) · [Architecture and recording](../PHASE8_MONITORING_REPORT.md)
- Measured dashboard overhead with four matched replay blocks. Mean loopback RTT increased **0.11%** for Speed-first and **1.19%** for Memory-first, while **96** measured chunks remained bitwise identical to the reference actions. [Overhead evidence](../PHASE8_MONITORING_REPORT.md#monitoring-overhead)
