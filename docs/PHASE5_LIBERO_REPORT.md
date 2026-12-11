# Phase 5 LIBERO closed-loop inference

## Checkpoint and simulator contract

The exact requested checkpoint is `HuggingFaceVLA/smolvla_libero`, revision `6721902bc4d61e50a3bfdb11dfb4cb626f05d102`, with weight SHA-256 `71d9563c8295284acba8fc2d5c19de000d6fe9ba58a406832af7ef3d221ed52f`. The 1,218,047,032-byte archive contains 746 BF16 and 42 FP32 tensors, and the policy loads 604,934,176 parameters. Both backends store runtime parameters as FP16 and use CUDA autocast. Dtype hooks on Jetson recorded FP16 output from the vision patch, state and action projections and the sampled queries in the backbone and action expert. Initial noise, the final policy chunk and denormalized actions remained FP32. The independent `lerobot/smolvla_libero` repository has different checkpoint bytes and action execution settings. [Requested checkpoint](https://huggingface.co/HuggingFaceVLA/smolvla_libero/tree/6721902bc4d61e50a3bfdb11dfb4cb626f05d102), [Other LIBERO checkpoint](https://huggingface.co/lerobot/smolvla_libero/tree/1611e7bf8e0769ca05e39c7604fdee32a96dd82d)

LeRobot 0.4.4 wraps LIBERO with a relative OSC pose controller and official task-success predicate. The simulator ships the packaged initial states and BDDL tasks from `hf-libero` 0.1.3, and uses the `lerobot/libero-assets` mesh revision `0b3ea86be5fe169d0fd036ae63d1070ec09e90f6`. Both request camera images at 256 × 256. The agent-view and wrist images map to `observation.images.image` and `observation.images.image2`. The official LIBERO processor rotates them 180°. It creates the eight-value state from end-effector position, rotation in axis-angle coordinates, and two gripper positions. Seven normalized controller channels carry three translations, three rotations and a gripper command. [LeRobot LIBERO guide](https://huggingface.co/docs/lerobot/v0.4.4/libero), [Processor implementation](https://github.com/huggingface/lerobot/blob/v0.4.4/src/lerobot/processor/env_processor.py), [LIBERO mesh assets](https://huggingface.co/datasets/lerobot/libero-assets/tree/0b3ea86be5fe169d0fd036ae63d1070ec09e90f6)

The installed OSC pose configuration scales normalized translation and rotation inputs to limits of ±0.05 m and ±0.5 rad per axis for a control step. The gripper command's sign selects open (`-1`) or close (`+1`). The simulator applied controller steps at 20 Hz of simulated time. The caller clamps each executed command to the declared `[-1, 1]` action bounds and logs the original and executed values.

Saved MEAN_STD tensors have seven action and eight state channels. The backend uses those values exactly. The visual processor converts RGB bytes to float CHW and resizes to the model's 512 × 512 internal image size. The pinned SmolVLM tokenizer and configuration are staged separately, and strict loading confirms that the policy archive contains the backbone weights. The flow model emits 50 seven-channel actions after 10 updates. The loop observes again after executing one action, matching the checkpoint configuration. [Checkpoint config](https://huggingface.co/HuggingFaceVLA/smolvla_libero/blob/6721902bc4d61e50a3bfdb11dfb4cb626f05d102/config.json), [SmolVLM configuration revision](https://huggingface.co/HuggingFaceTB/SmolVLM2-500M-Instruct/tree/4cde9d208e19519c36917aa170fffc7e381aa0ad)

## Architecture

```mermaid
flowchart LR
    subgraph PC["Local PC • WSL2"]
        Sim["LIBERO / MuJoCo<br/>Panda arm and task predicate"]
        Adapter["LeRobot observation adapter<br/>2 RGB views + 8-value state"]
        Client["Rollout loop<br/>instruction + explicit flow noise"]
        Local["Local FP16 reference<br/>RTX 4050"]
        Logs["MP4, action trace, episode metrics"]
        Sim -->|fresh camera frames and state| Adapter --> Client
        Client <-->|matched local reference| Local
        Client -->|execute first of 50 actions| Sim
        Sim --> Logs
    end
    subgraph Orin["Physical Jetson • Orin NX"]
        Server["HTTP v1 on loopback"]
        Policy["Pinned FP16 SmolVLA"]
        Rail["tegrastats and CUDA peaks"]
        Server <--> Policy
        Policy --> Rail
    end
    Client <-->|OpenSSH tunnel · lossless observation / 50 × 7 action chunk| Server
    Rail -->|episode telemetry response| Logs
```

The rollout depends on a small backend interface with health, episode start, predict and episode stop operations. Both local and remote inference call the same model adapter. HTTP is confined to Jetson loopback. WSL launches the existing Windows OpenSSH client to bridge its NAT and reuse the configured Windows authentication. Requests carry fixed RGB and noise bytes with bounded JSON metadata, and the client uses lossless deflate when it shrinks the body. The same validated observations and actions can be mapped to a future gRPC or Triton adapter.

## Validation protocol and compatibility

The first pilot uses `libero_spatial` task 0, packaged initial-state index 0 and reset seed 42. The object trial uses `libero_object` task 0, the same initial-state index and seed 43. Each run settles the simulator for ten control steps, warms the policy with two calls on the initial observation and measures up to 280 control steps. The reference runs in WSL with local CUDA before the remote loop. Paired runs use the same first observation and the same noise-byte generation rule. Completion is strictly the official simulator task predicate. The trace stores both the termination reason and success flag.

The initial environment with MuJoCo 3.17.0 failed in robosuite 1.4.0 joint-address setup. Pinning MuJoCo 3.3.2 restored that compatibility. The WSLg GLFW rendering route uses the existing host graphics libraries. The spatial suite exposes `MountedPanda` and the object suite exposes `OnTheGroundPanda`. The single-environment adapter adds a batch dimension before calling the official state processor, which expects quaternions with shape `[B, 4]`. The simulator runs in an isolated WSL environment. The service reuses the existing Phase 2 Jetson environment.

Both inference backends used Python 3.10.12, CUDA 12.6, LeRobot 0.4.4 and safetensors 0.8.0. WSL used PyTorch 2.8.0+cu126 and Transformers 4.57.6. Jetson used its aarch64 PyTorch 2.8.0 wheel and Transformers 4.57.1, with power mode MAXN (index 0). This software difference is part of the paired cross-device comparison. The simulator also pinned Gymnasium 1.4.0. [WSL lock](../requirements/wsl-phase5.lock.txt), [Jetson environment](REMOTE_WORKFLOW.md#phase-2-smolvla)

The Jetson wheel warned at import about the NumPy C ABI. Simulator-side NumPy remains in WSL, and the Jetson policy uses `torch.frombuffer` for incoming camera and noise bytes, so serving did not depend on Torch's NumPy conversion bridge.

The SFTP checkpoint transfer resumed after an interruption and passed SHA-256 verification. A requested pause ended the first spatial run after 91 executed steps. A tool-session restart interrupted another attempt after 150 steps. Both partial traces and their available telemetry are kept in separate directories and excluded from the paired comparison. The final spatial trial uses the original scene and seed. The client can open a fresh connection to end telemetry collection when an interrupt leaves an HTTP request in flight.

## Local reference

The three-step smoke test verified rendering, normalization, FP16 execution, denormalization and feedback on the RTX 4050 Laptop GPU. The full spatial trial reached its 280-step limit. The follow-up used `libero_object` task 0 with init index 0 and seed 43. It stopped when the official success predicate fired after placing the alphabet soup in the basket. This task and seed were added after the initial spatial attempt. The two episodes are a small functional pilot.

| Suite and instructions | Seed | Outcome | Steps | Simulated time | WSL clock elapsed | Mean model call on WSL clock |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| Spatial 0, move the black bowl to the plate | 42 | Step limit | 280 | 14.00 s | 157.46 s | 460.68 ms |
| Object 0, move the alphabet soup to the basket | 43 | Success | 158 | 7.90 s | 83.48 s | 465.12 ms |

Both local episodes peaked at 1.18 GiB of CUDA allocation and 1.56 GiB of CUDA reservation. The spatial mean closed-loop step took 559.85 ms, and the object mean took 527.40 ms. These figures include the live simulator and video submission in WSL.

## Physical Jetson results

| Suite | Outcome | Steps | Simulated time | WSL clock elapsed | Jetson service window | Steps/s in service window |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Spatial 0 | Step limit | 280 | 14.00 s | 505.46 s | 471.84 s | 0.59 |
| Object 0 | Success | 158 | 7.90 s | 275.70 s | 257.85 s | 0.61 |

Both backends succeeded on Object 0 and reached the step limit on Spatial 0. That is one success in two trials for each backend. The object task completed in 7.90 simulated seconds on both paths. The Jetson service window includes all synchronous requests and the simulation gaps between them, and measures the remote episode end to end on the board's clock. This two-task pilot establishes live closed-loop operation. Suite-wide success rates would require a larger task and seed sweep.

| Latency in ms, mean / p50 / p95 | Spatial 0 | Object 0 |
| --- | ---: | ---: |
| Local CUDA-synchronized policy, WSL clock | 460.68 / 455.92 / 497.96 | 465.12 / 459.59 / 512.70 |
| Jetson CUDA-synchronized policy | 1,506.73 / 1,501.55 / 1,543.95 | 1,505.66 / 1,503.00 / 1,540.78 |
| Remote inference request RTT, WSL clock | 1,647.37 / 1,648.34 / 1,694.77 | 1,651.13 / 1,657.09 / 1,692.60 |
| Local closed-loop step, WSL clock | 559.85 / 554.69 / 600.42 | 527.40 / 503.28 / 567.42 |
| Remote closed-loop step, WSL clock | 1,804.31 / 1,780.28 / 2,038.41 | 1,743.88 / 1,730.19 / 1,804.36 |
| Mean remote step from Jetson service window | 1,685.13 | 1,631.94 |

| Jetson telemetry | Spatial 0 | Object 0 |
| --- | ---: | ---: |
| Peak CUDA allocated / reserved | 1.18 / 1.56 GiB | 1.18 / 1.56 GiB |
| Peak sampled system RAM | 5,578 MiB | 5,575 MiB |
| Mean board input power | 11.35 W | 11.39 W |
| Peak sampled GPU temperature | 61.28 °C | 59.63 °C |
| Input-rail energy estimate | 5,354.29 J | 2,936.96 J |
| Input-rail energy per predicted chunk | 19.12 J | 18.59 J |
| Samples in Jetson telemetry window | 4,474 | 2,445 |

`VDD_IN` is the Jetson's board input rail. Its 100 ms nominal samples were integrated on the Jetson clock over the interval from service start to stop. The energy covers the entire board during the loop, including idle time and delays between calls.

The WSL monotonic clock reported roughly 7% more elapsed time than the Jetson service clock in both remote episodes. The timestamped Jetson service logs corroborated its elapsed windows to one-second resolution. In a follow-up clock check the WSL monotonic clock advanced 19.28 s over approximately 16.07 s of WSL realtime. The raw WSL timings are retained with their clock labels. Use the Jetson-clock episode windows and the independent Windows probes for timing conclusions on this setup.

### Windows-clock transport check

Windows OpenSSH forwarded a local TCP port to the same Jetson service. For each case the probe sent 12 health requests on the warmed tunnel and 12 timed predictions after two warm-up calls on that case's exact initial observation. This replay measures transport and inference on a fixed observation. The closed-loop trials above measure the live simulator.

| Probe latency in ms, mean / p50 / p95 | Spatial 0 input | Object 0 input |
| --- | ---: | ---: |
| Lightweight health RTT | 8.10 / 8.00 / 10.87 | 16.01 / 6.05 / 59.23 |
| Prediction request RTT | 1,487.98 / 1,488.61 / 1,493.73 | 1,491.05 / 1,487.91 / 1,514.82 |
| RTT minus backend processing | 18.22 / 16.66 / 25.25 | 21.12 / 20.11 / 25.98 |

The last row includes HTTP and serialization and excludes the client's compression step, which averaged 7.76–8.76 ms. The probe uses a Windows TCP forward, whereas the rollout uses WSL pipes to Windows OpenSSH. The live WSL transport overhead still combines clock error and that transport difference.

In live closed-loop requests, lossless deflate reduced the body from 390.53 to 163.80 KiB on average for Spatial 0 and from 390.51 to 197.36 KiB for Object 0. Responses averaged 7.26 and 7.34 KiB respectively.

The paired starts had byte-identical camera frames, robot state and initial noise. Cross-device first-chunk MAE and RMSE in controller coordinates were 0.000238 and 0.000366 on Spatial 0 and 0.000384 and 0.000689 on Object 0. After the first action each loop runs on its own simulator observations, so subsequent prediction differences can include trajectory divergence. [Recorded Jetson rollout](media/phase5-libero-jetson.gif)

## Retained evidence

The raw runs live under `artifacts/phase5`. Each completed run contains `episode.json`, `initial-observation.bin`, `steps.jsonl`, `policy-telemetry.json` and `rollout.mp4`. Jetson runs include `tegrastats.csv`. The paired checker regenerates the timing distributions, verifies the initial observation and per-step noise, checks the action shape and clipping, and recomputes board energy from the recorded rail samples. `comparison-both.json` is the audited summary. `network.json` holds the original WSL probe samples, `windows-probe-*.json` contains the independent health and inference samples, and `SHA256SUMS` verifies the retained files. [Reproduction commands](REMOTE_WORKFLOW.md#phase-5-libero-closed-loop)

All 48 tests passed on the Jetson. WSL passed 47 and skipped the Orin-specific test. The isolated environments passed `pip check`. The Phase 3.5, 4 and 4.5 archive manifests were independently rechecked against their 107, 95 and 75 retained files.
