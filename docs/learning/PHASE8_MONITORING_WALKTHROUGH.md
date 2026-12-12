# Phase 8 walkthrough · Monitoring the Jetson

The Windows browser displays a dashboard running on the Jetson through an SSH tunnel. The WSL simulator uses a separate forwarded gRPC connection for action prediction. The simulator sends progress to the dashboard in the background. It still takes each predicted action from the same Phase 7 gRPC response.

```mermaid
flowchart LR
    subgraph PC[Local PC]
        browser[Browser]
        sim[LIBERO and MuJoCo in WSL]
    end
    subgraph Jetson[Jetson loopback]
        dash[Python dashboard]
        db[(SQLite history)]
        edge[Phase 7 gRPC gateway]
        triton[Triton 2.49 and one active profile]
        board[tegrastats, Linux, and CUDA driver]
    end
    browser <-->|SSH-forwarded HTTP and authentication| dash
    sim <-->|SSH-forwarded gRPC and action chunks| edge
    sim -->|Background rollout events| dash
    dash <-->|Phase 7 profile control and telemetry| edge
    edge <-->|Predictions and lifecycle| triton
    triton -->|Prometheus counters and health| dash
    board -->|Sampled hardware readings| dash
    dash --> db
```

## Read the hardware cards

`tegrastats` provides CPU utilization per online core, GPU utilization (`GR3D_FREQ`), RAM, GPU temperature and input power (`VDD_IN`). The dashboard averages the online cores and uses the first power value in the `instantaneous/average` pair. A one-second sample can miss a 150 ms inference burst. `GR3D_FREQ` may omit the clock on this Jetson, so the collector also checks the GPU devfreq clock in `/sys/class/devfreq/`. `nvpmodel -q` reports the active power mode without changing it. [NVIDIA tegrastats field reference](https://docs.nvidia.com/jetson/archives/r36.4/DeveloperGuide/AT/JetsonLinuxDevelopmentTools/TegrastatsUtility.html)

The RAM used figure comes from `tegrastats`. The available figure comes from Linux `MemAvailable` and includes reclaimable memory. The two values follow different accounting rules. `--cuda-memory` opens a small independent driver context for `cuMemGetInfo`. This measures device-wide free and total memory from CUDA's perspective. An allocation can still fail due to allocator or system constraints, and the watcher itself has a memory cost. RAM and CUDA refer to shared physical memory on Orin. Keep both readings separate. Use the Phase 6.5 allocation traces to examine TensorRT's own buffers. [CUDA driver memory API](https://docs.nvidia.com/cuda/archive/12.6.0/cuda-driver-api/group__CUDA__MEM.html) · [Phase 6.5 methodology](../PHASE6_5_PARETO_REPORT.md)

## Follow one prediction

1. LIBERO sends two camera observations, the instruction, the robot state and initial action noise through the existing gRPC service.
2. The gateway validates the request and admits it to its single inference slot. An occupied slot leads to an explicit reject. `Gateway waiting` is zero because this admission policy keeps no application-side queue. Triton's pending requests are a separate sampled gauge and include lifecycle calls. gRPC scheduling before the handler is outside that gauge.
3. The gateway returns the action chunk plus measured model and gateway durations. The dashboard calculates the mean and p50, p95 and p99 from successful predictions on the active profile during the last 60 seconds. p95 is an interpolation at the 95th percentile. A high p99 with a small sample count can reflect a single slow call. Warm-ups appear in live metrics if sent as predictions. The controlled benchmark records warm-ups separately.
4. The WSL client measures the whole prediction RPC round trip (RTT). Subtracting the gateway duration leaves a transport residual with serialization, SSH, network and RPC overhead. This uses two elapsed durations, so clock synchronization is unnecessary. It cannot isolate one-way network latency. Simulator physics and rendering are measured separately in the rollout trace.
5. The simulator executes four actions, reads a fresh observation and requests the next chunk. A background publisher sends the latest task progress and available RTT samples once a second. Slow telemetry requests can lose samples. The simulator's step trace retains its own timing and is the source of truth for success.

The attempt count is cumulative since gateway start. The rolling error rate covers failed predictions that reach the handler. Transport failures before the handler can appear in client logs. Throughput is successful chunks for the active profile divided by the elapsed portion of the 60-second window. Briefly compare model latency to this rate during a rollout. The simulator has to step and render between RPCs, so attainable closed-loop throughput is lower than the reciprocal of model latency. [Triton metric definitions](https://docs.nvidia.com/deeplearning/triton-inference-server/archives/triton-inference-server-2490/user-guide/docs/user_guide/metrics.html) · [Phase 7 scheduling results](../PHASE7_EDGE_REPORT.md)

## Open the dashboard and switch profiles

1. Start the Phase 7 stack with gateway `--telemetry`, then start the dashboard with a private token file. The Docker overlay makes both changes for container deployments. Generate your own token and set its file permission to `0600`. [Commands and Compose prerequisites](../REMOTE_WORKFLOW.md#phase-8-jetson-dashboard)
2. Forward the dashboard through SSH and open the forwarded localhost address. In the browser prompt use `operator` and the private token. The browser polls the latest snapshot and periodically queries SQLite for the selected history window.
3. Click **Memory-first** or **Speed-first** and wait for **Ready**. The dashboard calls the existing gRPC `SelectProfile` method. The gateway unloads the prior model and loads the requested model. **Unload model** releases the resident model. During a simulator episode, the gateway lease prevents a model switch. The interface shows the state and the last completed load and unload durations in milliseconds.
4. Run the WSL demo with `--dashboard-port` and `--dashboard-token`. These options send progress and measured client timing to the dashboard through a forwarded localhost port. Leave the options out to run the earlier simulator workflow.

The service binds to IPv4 loopback and requires HTTP Basic authentication for pages, history and control. SSH encrypts forwarding. The token is read from a file and never included in rollout artifacts. Management accepts a same-origin JSON POST with `X-Edge-Request: 1`, and a foreign `Host` is rejected. Keep the gRPC gateway and Triton management ports private as in Phase 7. A user who already has direct access to those loopback APIs can use them independently of the dashboard.

## Reproduce and debug

| Symptom | Check |
| --- | --- |
| Browser returns `401` | Use `operator` and the current token. Restart the dashboard after changing the token file. |
| Browser returns `403` | Use the forwarded localhost address. Check that the management request keeps its same-origin header and JSON content type. |
| Gateway live with blank latency | Confirm the gateway started with `--telemetry`, select a profile, then send a prediction. The most recent window can be empty during idle periods. |
| Load request rejected | Wait for the current switch or finish the active simulator episode. Gateway permissions and lease checks apply to every client. |
| Power, clock or CUDA display a dash | Compare native `tegrastats`, the GPU devfreq path and `nvpmodel -q`. Check container mounts and the NVIDIA runtime. CUDA is optional in native mode. |
| Progress stops updating | Compare the final `episode.json` with the browser, and check WSL forwarding for the dashboard port separately from gRPC. The dashboard uses received events and a stale timer to identify an interrupted feed. |
| Charts lack earlier readings | Check the SQLite directory and retention. Use its original file when restarting the service. The dashboard retains roughly 24 hours and downsamples points for rendering. |

`unittest` checks telemetry windows, board and Triton parsing, history and rejected management traffic. `scripts.benchmark_phase8` uses matched offline action replay and an off–on–on–off schedule to make thermal drift easier to spot. It enables the CUDA watcher and a polling viewer in the on blocks. Inspect the raw inference durations, full action-match checks and per-block temperatures before interpreting the difference. [Technical report and published data](../PHASE8_MONITORING_REPORT.md)
