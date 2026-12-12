# Phase 8 · Live monitoring and model management

The monitoring stack runs alongside the existing LIBERO inference service on the physical Orin NX 16GB. Phase 8 reuses the pinned Panda checkpoint and the Phase 6.5 deployment profiles. The earlier SO-100 experiments use a separate benchmark track. [Profile selection](PHASE6_5_PARETO_REPORT.md) · [Serving and lifecycle validation](PHASE7_EDGE_REPORT.md)

## System and data flow

The Python gateway adds an optional `/telemetry` endpoint to its existing loopback HTTP monitor. The dashboard samples that endpoint, Triton Prometheus metrics and native board measurements. A single thread saves a time-stamped snapshot to SQLite every two seconds and prunes readings older than one day. The browser uses plain HTML, CSS and JavaScript, and redraws charts from downloaded snapshots. Model selection calls the existing `SelectProfile` gRPC method and honors its exclusive slot and active episode lease. [Architecture and beginner walkthrough](learning/PHASE8_MONITORING_WALKTHROUGH.md)

The installed stack used L4T 36.4.7, CUDA 12.6, TensorRT 10.3.0.30, Triton 2.49, Python 3.10.12, PyTorch 2.8.0 and LeRobot 0.4.4. Power mode was MAXN 0. The service uses the existing isolated dependencies and the previously pinned Docker image. Python's HTTP, SQLite and threading modules handle monitoring, and the existing gRPC wheels handle profile management. The GPU watcher calls the installed driver through `ctypes`. [Reproduction commands](REMOTE_WORKFLOW.md#phase-8-jetson-dashboard)

| Metric | Collection and boundary |
| --- | --- |
| CPU and GPU utilization, board power and temperature | `tegrastats` at 1 Hz. CPU is the arithmetic mean of online cores. Power is the instantaneous VDD_IN input rail. GPU clock comes from `GR3D_FREQ` or the GPU devfreq node. |
| RAM and CUDA free/total | `tegrastats` and Linux `MemAvailable` for system memory. Optional CUDA driver memory query every eight seconds. Shared physical RAM and logical CUDA memory are separate views of overlapping memory on Jetson. |
| Latency, throughput and error rate | Mean, p50, p95 and p99 from gateway observations in a rolling 60-second window with a 1,024-sample cap. Latency and chunks/s use the active profile. The error rate uses attempts reaching the gateway handler. |
| Queue and health | Gateway admission uses one slot with immediate rejection on contention. Triton pending queue depth uses the available reported metric. Health tests inspect gateway liveness and Triton HTTP liveness separately. |
| Profile, load and unload time | Gateway profile and lifecycle timings. The browser disables switching during a leased episode, and the gateway enforces the lease. |
| Network and end-to-end latency | Client RPC RTT and the transport residual, RTT minus gateway service time. The residual includes network, SSH, and RPC serialization or scheduling. It measures neither one-way network delay nor simulator time. |
| LIBERO task progress | Asynchronous simulator events report task text, step, limit and actual termination status. Raw rollout data includes physics and rendering time. |

Native tegrastats, driver memory and service samples run at different rates. Short GPU activity and memory peaks can fall between samples. Triton counts include Python backend lifecycle requests and can reset or disappear at unload. Missing readings are shown as a dash. The gateway and Triton keep exposing Prometheus format for a future external scraper. This single-board deployment uses SQLite for local history and does not run separate Prometheus or Grafana processes. [Tegrastats field reference](https://docs.nvidia.com/jetson/archives/r36.4/DeveloperGuide/AT/JetsonLinuxDevelopmentTools/TegrastatsUtility.html) · [Triton 2.49 metric definitions](https://docs.nvidia.com/deeplearning/triton-inference-server/archives/triton-inference-server-2490/user-guide/docs/user_guide/metrics.html)

## Real closed-loop demonstration

Starting from the Speed-first pilot, the browser switched to Memory-first in **36.77 s**, back to Speed-first in **38.28 s**, and unloaded the model in **3.23 s** after LIBERO finished. The simulator ran in WSL and sent real observations and initial action noise to Triton through the Jetson gateway. The demo compresses about 147 seconds of real browser frames into a 26-second time-lapse and includes the time spent loading both profiles. [Dashboard recording](media/phase8-demo.mp4) · [Successful end state](media/phase8-dashboard-success.png) · [Browser frame timestamps](data/phase8/browser-frames.jsonl) · [Stored switch timings and final snapshot](data/phase8/native-dashboard.json)

![Live monitor showing the Speed-first LIBERO rollout in progress](media/phase8-dashboard.png)

The recorded Speed-first run completed LIBERO Object task 0 with seed 6501 and initial state 2. With a synchronous four-action horizon, a 280-step limit and two warm-ups, it finished in **151 steps** and **27.40 s** of WSL wall time, or **7.55 s** of simulated time. The observation hash and all 38 noise hashes matched Phase 7. All 38 predicted action chunks and 151 executed actions were bitwise identical after encoding as FP32. This is a regression check of the same case. [Rollout video](media/phase8-libero.mp4) · [Episode and model metadata](data/phase8/rollout-summary.json) · [Per-step CSV](data/phase8/rollout-steps.csv)

| Recorded prediction path | Mean (ms) | p50 (ms) | p95 (ms) | p99 (ms) |
| --- | ---: | ---: | ---: | ---: |
| Model | 147.77 | 147.43 | 149.73 | 150.55 |
| Gateway service | 158.70 | 158.09 | 161.88 | 162.32 |
| WSL RPC round trip | 468.45 | 454.80 | 553.10 | 735.27 |
| Transport residual | 309.75 | 295.69 | 395.30 | 577.29 |

The episode's board trace peaked at 7,360 MiB RAM and 55.78 °C GPU temperature across 240 samples. Integrating VDD_IN over the gateway telemetry interval estimates **285.26 J** at the board, or **7.51 J per predicted chunk**. That interval includes time between predictions. The live gateway window can include warm-up predictions. The final simulator snapshot contained all 38 RTT samples despite a transient HTTP timeout during the recording. The default Windows route was unavailable, so WSL Tailscale carried the private SSH connection. [Raw episode power and thermal trace](data/phase8/rollout-tegrastats.csv)

## Monitoring overhead

The replay benchmark uses the same Jetson Triton instance in four sequential blocks ordered off, on, on, off. Both profiles replay 12 hashed Phase 6.5 observations per block with identical initial action noise, two warm-ups and fixed MAXN 0 mode. Each on block enables gateway telemetry, the dashboard collector, SQLite, CUDA free-memory sampling and an authenticated HTTP polling client at a two-second interval. Loopback keeps the WSL network route out of this measurement. The dashboard RSS and CPU counters measure the Python collector process. They exclude its tegrastats child, so the timing comparison is the check that includes the whole monitored stack. The workload covers serialized inference, and the single-case browser demonstration includes the remote simulator publisher.

| Profile | Monitor | Measured chunks | Mean model (ms) | Mean RTT (ms) | RTT p95 (ms) | Peak board RAM (MiB) | Peak GPU (°C) | Est. board J/chunk |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Speed-first | Off | 24 | 147.63 | 161.32 | 162.04 | 7,170 | 58.00 | 2.97 |
| Speed-first | On | 24 | 148.01 | 161.50 | 163.94 | 7,191 | 58.03 | 2.97 |
| Memory-first | Off | 24 | 1,563.20 | 1,575.15 | 1,596.69 | 5,990 | 57.44 | 17.85 |
| Memory-first | On | 24 | 1,581.88 | 1,593.85 | 1,607.73 | 6,096 | 56.97 | 18.06 |

Enabling monitoring changed mean loopback latency by **+0.11%** on Speed-first and **+1.19%** on Memory-first. The collector process used 111.9–113.8 MiB RSS and 0.28–0.29% of one CPU core over the on blocks. All 102 authenticated sample polls succeeded. All 96 measured action chunks were bitwise identical to the corresponding archived Phase 6.5 actions. Each condition has two blocks on one board, so the observed differences describe this workload and give limited evidence for production concurrency, long-tail latency or statistical significance. The board energy column averages the two per-block estimates. [Per-prediction CSV](data/phase8/overhead-predictions.csv) · [Combined and per-block results](data/phase8/overhead-summary.json) · [Raw replay data and configuration](data/phase8/overhead-raw.tar.gz)

## Private access

All dashboard routes, including static files and metrics history, require a private randomly generated token. The loopback-only listener is reached through authenticated SSH forwarding. The server also checks the `Host` header and requires same-origin JSON management requests with a custom header. Token files and connection settings stay outside version control. The complete deployment uses one resident model and preserves the Phase 7 control plane.

## Docker and regression validation

On the Jetson, Compose 2.40.3 brought the three services up healthy from the Phase 7 image digest already on disk. An authenticated dashboard request loaded Speed-first. The gateway then returned 12 bitwise-identical action chunks for the matched replay, and dashboard history recorded actual predictions alongside live Triton, board and CUDA metrics. The replay unloaded the profile. Anonymous reads and switch attempts returned HTTP `401`. An authenticated foreign origin and a foreign `Host` each returned HTTP `403`. All 74 Python tests passed on the Jetson, and the browser JavaScript passed `node --check`. [Docker responses and matched replay evidence](data/phase8/compose-validation.json)
