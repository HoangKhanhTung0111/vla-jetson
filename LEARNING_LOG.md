# Learning log

Add an entry for each verification session with the date, machine, question, command, observation, and what the result lets you conclude. Keep raw diagnostic output in `artifacts/` and write the facts you want to reproduce here.

## Phase 1 foundation

**Question** — How can I establish what is installed on the Jetson before choosing a model runtime?

**Decision** — Read package versions, compiler metadata, device enumeration, and Python imports from their respective sources. A JetPack metapackage version does not establish the active CUDA compiler or the visibility of Python bindings.

**Observation** — All eight tests passed on Windows with Python 3.10 and 3.13 and on Ubuntu 22.04 under WSL with Python 3.10. The live WSL report identified its virtual environment, enumerated the GPU exposed to Linux, and returned RAM and storage readings. The simulated Jetson report preserved both an installed TensorRT library and an interpreter that could not see its Python binding.

## Phase 1 physical Orin NX validation

**Session** — The device clock reported December 8, 2026 UTC. The target was the physical Jetson Orin NX 16GB with Ubuntu 22.04.5 LTS, L4T 36.4.7, and Python 3.10.12.

**Result** — SSH key authentication worked. The target directory was absent, so the sync created it and verified the project files by SHA-256. The diagnostic exited successfully from `.venv`, all eight tests passed, and the native commands confirmed the board, compiler, GPU, RAM, and storage observations. See the [physical validation report](docs/PHASE1_JETSON_REPORT.md).

**Compiler lookup** — `nvcc` was missing from `PATH` in the SSH command environment. `/usr/local/cuda/bin/nvcc --version` worked and confirmed CUDA 12.6, so the CLI's absolute-path fallback was exercised on real hardware.

**JetPack version evidence** — The JetPack metapackages were absent. The L4T package and release file both identified `36.4.7`, while the CUDA and TensorRT package records identified their respective versions.

**TensorRT import visibility** — The isolated `.venv` reported `not_found` for TensorRT, and a direct import raised `ModuleNotFoundError`. System Python imported version `10.3.0`. The isolated environment excludes system site-packages, which explains why the installed bindings are visible to only one interpreter.

**Resource snapshots** — RAM total and filesystem capacity matched their native commands exactly. Available memory and free storage changed between the CLI and native reads. Raw evidence is in the ignored `artifacts/` directory, and the [remote workflow](docs/REMOTE_WORKFLOW.md) records the commands for another run.

## Jetson verification checklist

- [x] Run the test suite on the board and record the OS, architecture, Python version, and result.
- [x] Save a diagnostic JSON report as shown in the [diagnostic guide](docs/DIAGNOSTICS.md#logging-and-tests).
- [x] Check the board model and L4T release, and record whether JetPack metapackages are installed.
- [x] Record the CUDA compiler and toolkit metadata separately from installed runtime packages.
- [x] Record the TensorRT Debian package versions and compare imports from the project interpreter and system Python.
- [x] Check the detected GPU name, usable and available RAM, and free space on the project storage mount.

## Phase 2 SmolVLA baseline

**Session** — The Jetson clock recorded December 9, 2026 UTC. The physical Orin NX used its existing L4T 36.4.7 and CUDA 12.6.11 stack. The isolated Phase 2 environment used the Jetson CUDA builds of PyTorch 2.8.0 and torchvision 0.23.0 with LeRobot 0.4.4.

**Environment** — The existing shared PyTorch exposed CUDA but the standalone torchvision import failed with a missing `torchvision::nms` operator. I used a hash-verified cached Jetson wheel in the new environment. Ubuntu's bundled `pip` lacked `--report`, so I installed pip 25.3 inside that environment. `pip check` passed with the final dependency set. The cached model checkpoint matched the published SHA-256, and the workflow downloaded its small processor assets and selected dataset episodes.

**NumPy ABI** — The Jetson PyTorch wheel emitted a NumPy 1.x C-API warning under NumPy 2. Downgrading NumPy made the resolved Rerun dependency inconsistent. I restored NumPy 2 and avoided the affected bridge by passing RGB bytes to Torch and supplying the released statistics as Python lists to LeRobot's processor overrides. A CUDA tensor smoke test and the real SmolVLA run verified both paths.

**Physical result** — The checkpoint-default run produced 30 finite `[1, 50, 6]` chunks after 4 warm-ups. All 15 tests passed on the board. The first measured run averaged 1,067.07 ms per policy chunk at MAXN. The [Phase 2 report](docs/PHASE2_SMOLVLA_REPORT.md) includes measurements, input revisions, resource usage, and quality evidence.

**Action scales** — The processor file contained robot-specific action statistics but lacked matching generic `observation.state` and `action` entries. The default policy's full-chunk MAE was 76.51 in dataset units, compared with 8.97 for holding the current state. This led to a separate check using mean and standard deviation from episodes 3–9 while scoring the same windows from episodes 0–2. The report keeps this condition distinct from the checkpoint-default baseline.

**Normalization check** — Using 2,635 separate reference frames brought full-chunk MAE to 9.05 and RMSE to 13.14. Holding state scored 8.97 and 14.45 respectively. Holding state also had lower first-action errors, so the practical conclusion is limited to the measured offline metrics.

## Phase 2.5 floating-point baseline

**Evaluation design** — Kept episodes 3–9 as the only source of normalization statistics. Episodes 10, 20, 30, and 40 provide a fresh comparison set outside the earlier exploratory windows. The loader verifies the episode content hashes and reconstructs the exact reference statistics offline. The audit checks recorded target alignment and reports errors by joint.

**Storage and execution** — Found 474 BF16 tensors and 26 FP32 tensors in the checkpoint header. All three CUDA smoke runs produced correctly shaped, finite actions. Hooks recorded FP16 and BF16 tensors in the requested lower-precision modes and FP32 final action tensors. The dtype audit and stage profile run after the timed loop.

**Energy** — Integrated the timestamped `VDD_IN` samples and divided board energy by completed chunks. The estimate includes the observed benchmark window and its host work. Both coverage and maximum sample gaps are in the raw files.

**On-device verification** — Two precision sweeps produced 192 finite chunks. All 20 tests passed. The independent audit reproduced all 32 Parquet joins and confirmed the default processors passed generic fields through unchanged. The reference affine transforms matched the expected values. The first five state and action dimensions followed the legacy angle grid, and the gripper retained its native scale.

**Unsupported path** — Casting the weights with autocast disabled caused a dtype mismatch at the first state projection in both lower-precision probes. CUDA autocast produced valid mixed-precision runs. The separately instrumented profile showed that vision became much faster while denoising dominated the remaining time. The [comparative report](docs/PHASE2_5_BENCHMARK_REPORT.md) records per-joint errors, paired drift, energy, and profile measurements.

## Phase 3 post-training quantization

**Numerical representation** — Implemented symmetric and affine code ranges, scales, zero points, per-tensor and per-channel layouts, and 64-value weight groups. The signed INT4 layout uses low nibble first. Tests compare affine rounding with PyTorch and check packed model archive reloads.

**Paired comparison** — The Phase 2.5 FP16 predictions replayed exactly with explicit FP32 noise. All quantization conditions use the same observations and noise digests. The W8A8 range collector uses separate episodes 11, 21, 31, and 41 and leaves unobserved layers unchanged.

**Storage cost** — The full packed W4A16 archive used 394,155,219 bytes, and its fake-quantized counterpart used 900,373,085 bytes. They gave identical predictions. The packed form spent extra time reconstructing weights for both normal linear calls and LeRobot's `.weight` reads, then executed floating-point GEMM.

**Sensitivity** — Full packed INT8 drifted 0.18 MAE from FP16, while full INT4 drifted 3.02. INT4 projections alone moved the prediction by 1.16 MAE despite covering 0.36% of model parameters. Reconstructing the expert caused the largest latency rise among the component runs. Activation Q/DQ observed all 302 eligible linears and produced 2.90 MAE of drift with the separate eight-window calibration.

**Backend evidence** — QNNPACK ran on ARM CPU. CUDA `_int_mm` matched CPU integer results for M=32 and rejected M=16. The ATen INT4 known-answer case ran with BF16 activations. TensorRT 10.3 executed both tiny Q/DQ graphs, choosing a native INT8 GEMM in one and INT4 storage followed by conversion and FP16 GEMM in the other. These probes apply to their isolated inputs and graph shapes.

**Verification** — All 27 tests passed on the Jetson and locally. Ten measured conditions completed against the same 32 inputs, and the packed INT4 archive reproduced its original four smoke predictions on reload. Copied and checked 72 evidence files locally, including archive size and hash receipts. [Phase 3 report](docs/PHASE3_PTQ_REPORT.md)

## Phase 3.5 hardware-aware quantized inference

**Regression** — A warmed packed W4A16 policy chunk launched 17,379 reconstruction kernels and wrote at least 3.23 GB of logical dense weight data. The GEMMs still ran in FP16. Some of the reconstruction came from LeRobot reading the dtype of a weight. Nsight Systems captured CUDA and NVTX activity, while Nsight Compute reported insufficient privileges and returned empty counter files. The measured tensor sizes do not establish DRAM bandwidth.

**Kernel choice** — Shapes extracted from the policy explained why the same format behaves differently in the camera encoder and the 50-token denoising expert. The installed TensorRT 10.3 fused INT4 and used native INT8 on specific observed shapes. A full-policy CUDA trace also confirmed fused INT4 and INT8 dispatch in the integrated ATen paths. Isolated kernel gains did not carry over to end-to-end speed against FP16.

**TensorRT pilot** — Replacing 16 expert gate projections dispatched 160 native INT8 GEMMs per chunk. The pilot ran at 889 ms and drifted 0.038 MAE from FP16. Its Torch peak missed TensorRT-owned memory, so the board RAM and Torch allocator figures are reported separately.

**Trade-off** — Restoring the 573 MB W8 archive at startup cut mean latency from 1,231 ms to 825 ms and exactly reproduced the original packed predictions. Dense FP16 measured 818 ms. The language-only native W8A8 plan reached 873 ms with 17% less peak live CUDA allocation than FP16. Peak allocator reservation increased in that run.

**Evaluation** — The same 32 windows and initial-noise hashes pair every result. SO-100 demonstration error and drift from FP16 answer different questions. The LIBERO checkpoint declares different state and action dimensions, and closed-loop evaluation would need a separate simulator and transport check. [Hardware report](docs/PHASE3_5_HARDWARE_REPORT.md), [walkthrough](docs/learning/PHASE3_5_WALKTHROUGH.md)

## Phase 4 low-rank and tensor-network compression

**Spectra** — The Jetson computed 302 reduced SVDs in 85.6 seconds using four CPU threads. The expert MLPs needed a median 82.6% of full rank to keep 95% of weight energy. The three linears that met the 95% threshold while staying under the rank budget were early vision MLPs.

**Implementation** — The SVD adapter stores two FP16 factors and applies them with two separate linear operations. The TT-Matrix prototype groups the input and output modes and contracts one pair at a time. The small Jacobi implementation shows how a singular basis can be obtained by orthogonalizing columns with rotations. The full checkpoint preparation uses the installed PyTorch decomposition.

**Evaluation** — Kept the previous episodes, frame windows, normalization and explicit initial action noise. Recorded both agreement with demonstrations and drift from the original FP16 predictions. Counted linear FLOPs from the actual call shapes, with separate event timings and board telemetry for measured runtime. [Technical report](docs/PHASE4_TENSOR_COMPRESSION_REPORT.md), [walkthrough](docs/learning/PHASE4_TENSOR_COMPRESSION_WALKTHROUGH.md)

**Hardware** — Cutting counted linear FLOPs by 50.9% reduced storage by 41.3% in the broadest-saving plan. Latency was slightly slower than either FP16 control and demonstration RMSE rose from 14.78 to 25.70. The expert gate trace showed two launches per factorized call. The largest vision projection did run faster at lower ranks in isolation.

**Selective check** — A one-layer follow-up on the most compressible vision MLP input was the only compressed plan within both offline error limits. It saved 0.053% of total archive size and ran at 852 ms. The two FP16 controls ran at 849 and 831 ms.

**Tensor Train** — The small known-answer case passed. On the real expert gate, direct TT-Matrix contractions were slower and had at least 92.3% relative weight error across the tested layouts and rank caps. Tensor Train remained a standalone prototype for this phase.

## Phase 4.5 activation-aware low rank

**Activation weighting** — Full Cholesky weighting preserved correlations in the average input outer product. The 40-layer target plan reduced the median regularized calibration residual from 0.425 with vanilla SVD to 0.054 at the same ranks. These are local reconstruction errors. Paired action drift is measured separately.

**Profiling** — Factorization helped several vision GEMMs in isolation. Every tested rank was slower for the sampled language and expert GEMMs. The CUDA trace recorded two launches per factorized call and the intermediate activation incurs a write and read. The rank search used those actual shape measurements.

**Split control** — Kept normalization on episodes 3–9, reused the four calibration episodes, and selected the configuration from separate validation episodes. The final held-out split is downloaded only after the selection receipt is written. [Technical report](docs/PHASE4_5_ACTIVATION_AWARE_REPORT.md), [walkthrough](docs/learning/PHASE4_5_WALKTHROUGH.md)

**Outcome** — The 10.41% plans exceeded the validation drift limit after both independent weighting and sequential refitting. The frozen 2.10% vision plan stayed within both quality limits on held-out episodes. It ran at 815.92 ms inside the FP16 timing range and drifted 1.21 MAE. Vanilla SVD at the same ranks drifted 7.05 MAE.

## Phase 5 closed-loop LIBERO simulation

**Separate checkpoint** — The requested HuggingFaceVLA policy uses a Panda state with eight values, two cameras and seven action outputs. It predicts 50 actions, executes one and observes again. The model supplies its own normalization statistics.

**Compatibility** — MuJoCo 3.17.0 failed to initialize the robosuite 1.4.0 joint table. MuJoCo 3.3.2 worked under WSLg with GLFW. The LeRobot state processor expects a batched quaternion. The simulator adapter adds that batch and verifies each camera's wire orientation against the official preprocessing.

**Local reference** — The spatial episode stopped at its 280-step limit. In the second task the local FP16 policy placed the alphabet soup in the basket after 158 simulated control steps. These are actual MuJoCo trajectories on the pinned LIBERO assets. [Technical report](docs/PHASE5_LIBERO_REPORT.md)

**Physical Jetson** — The online FP16 policy repeated both outcomes, including one simulator-reported success over two trials. The action chunks came from physical Jetson CUDA calls averaging about 1.51 s. The end-to-end mean from the Jetson service window was 1.63–1.69 s per step. The object clip records the run that succeeded after 158 steps. The two interrupted spatial traces are archived separately. [Technical report](docs/PHASE5_LIBERO_REPORT.md), [walkthrough](docs/learning/PHASE5_SIMULATION_WALKTHROUGH.md)

**Timing and feedback** — The first observations and noise were byte-identical across each pair. From the next step onward, small action differences could change the input through simulator feedback. WSL reported longer durations than the Jetson service logs, so I retained the raw values and used the board clock for remote episode timing. A separate Windows-clock replay measured about 18–21 ms of overhead after subtracting backend time, with protocol and serialization included. Energy uses the Jetson's input-rail measurement window and includes the wait between predictions.

## Phase 6 TensorRT deployment

**Export boundaries** — TensorRT 10.3 rejected FP16 `Range` from the vision positional-ID code. The 512 × 512 profile always has an all-valid patch grid, so the exporter captures the original position IDs and checks exact output parity before substituting constants. The prefix builds the cache once. A separate expert engine takes that cache and the current latent at each Euler update.

**Matched FP16** — Twelve held-out LIBERO observations averaged 1,492.88 ms on eager PyTorch and 226.17 ms on TensorRT. The normalized command MAE was 0.00066. Timing the TensorRT FP16 control first isolates the compiler and runtime benefit from any INT8 changes.

**Explicit Q/DQ** — The selective engine uses per-channel weight scales and input activation scales from separate simulator episodes. Its 96 expert MLP GEMMs have signed INT8 inputs and integer accumulation tactics in the engine inspector. The full action chunks stayed within the validation drift limit and averaged 221.18 ms.

**Coverage and quality** — Nsight recorded 960 native INT8 GEMMs per selective chunk. The maximum plan covered 80.50% of parameters and averaged 188.83 ms, but exceeded both action-drift limits. This left selective W8A8 as the native plan tested in full episodes.

**Closed-loop effects** — TensorRT FP16 and PyTorch FP16 each solved two of the three fixed episodes, with aggregate throughput of 6.17 versus 2.15 steps/s. Expert-only CUDA Graph capture preserved the TensorRT step counts and increased throughput to 6.97 steps/s. Selective INT8 and five denoising steps both solved the seed-44 case in this small pilot. The 80-step horizon test reduced requests from 80 to 8 when the horizon increased from one to ten. [Technical report](docs/PHASE6_TENSORRT_REPORT.md), [walkthrough](docs/learning/PHASE6_TENSORRT_WALKTHROUGH.md)

## Phase 6.5 multi-objective optimization

**Measurement split** — The timing and memory passes now run independently. CUDA allocation lifetimes can account for TensorRT buffers while sampled board RAM includes the shared CPU and GPU footprint. Keeping the two values separate avoids counting GPU-backed pages twice. The full matrix keeps the Phase 6 quality limits and uses four new held-out LIBERO cases for finalists.

**Physical validation** — After SSH recovered, the Jetson completed 33 timing sessions, 22 CUDA memory traces, and 16 matched rollouts. Selective W8A8 with expert graph replay and five updates averaged 146.66 ms per chunk on the median round and delivered 4.22 simulator steps/s. All four evaluated configurations solved the same two of four scenes.

**Memory and W4A16** — Graph capture cleared PyTorch's unused allocator cache. In the fastest configuration, traced CUDA fell from 2.604 GiB at startup to 2.240 GiB at steady state. Board RAM was measured separately. TensorRT optimization level 3 fused the W4A16 gate and reduced its plan size, but the isolated GEMM still took 33.14 µs versus 28.67 µs for padded FP16. [Phase 6.5 report](docs/PHASE6_5_PARETO_REPORT.md)

## Phase 7 gRPC edge backend

**Replay and memory audit** — Replayed 22 archived CUDA traces and reproduced all three deployment choices. Both live gRPC profiles returned exactly their archived actions across 24 calls each. The worker's PyTorch reserve measures the framework allocator. On the speed profile it remains below the earlier Nsight trace because the trace also sees TensorRT allocations. The RAM values describe the shared board footprint.

**Serving and compatibility** — The AArch64 Triton 2.49 executable needed one missing library. Extracting the 9 kB Ubuntu package into the project let the loader find it without a system install. The embedded Python stub also exposed global SciPy to the policy's NumPy 2. Filtering system package paths and applying the virtual environment's `.pth` entries kept the imports isolated. A NumPy 1.26.4 overlay scoped to Triton resolved the tensor-response failure. Both models then served actions identical to their Phase 6.5 references. The Compose manifest passed validation and the JetPack image remains untested. [Phase 7 report](docs/PHASE7_EDGE_REPORT.md)

**Scheduler outcome** — In the Triton pilot both synchronous profiles reproduced the Phase 6.5 Object trajectory and completed the task. Prefetch used a one-step older observation and skipped the stale action in the resulting chunk. It increased steps per second on this seed and both prefetched rollouts reached the episode limit. This is an example of why task outcomes belong alongside latency measurements.

**Unload recheck** — Speed-first still emitted a native invalid-pointer warning after an explicit CUDA Graph reset and ordered TensorRT cleanup. The 12 replay calls remained exact, the Triton server stayed live, and the repository reported the instance unloaded.

**Shutdown fix** — A minimal Torch-only Triton stub exited normally under GDB. With the TensorRT import added, the stub aborted in pybind11 finalization before any weights or plans were loaded. Moving the speed policy into a worker launched by the original virtual environment gave TensorRT its own interpreter. GDB then observed a normal stub exit after all 12 reference predictions matched exactly. Repeated native and Docker switches preserved the same outputs.

**Docker verification** — The pinned JetPack image needed isolated linker libraries and read-only mounts for the Jetson telemetry tools. The same board reported MAXN 0 in the container. The two Compose switching runs returned 48 bitwise-matched predictions. The speed-first Docker rollout then completed the same Object task in 151 steps with every executed action identical to the native reference.

## Phase 8 live monitoring and model management

**Shared memory and latency boundaries.** The board RAM and CUDA driver values overlap on Orin. I kept them as separate readings. Triton pending requests describe its own scheduler, while the gateway rejects requests immediately when its slot is occupied. The browser reports client RTT and the residual after subtracting gateway time. The residual includes more than network transit.

**Live validation.** The browser loaded Memory-first, switched to Speed-first and unloaded the model after LIBERO completed. At seed 6501, the Object task succeeded in 151 steps, with all 38 full predicted chunks identical to the previous phase. The dashboard showed actual samples, including 99% GPU utilization during a sampled burst. [Dashboard demo](docs/media/phase8-demo.mp4) · [Simulator video](docs/media/phase8-libero.mp4)

**Private forwarding.** The initial Windows route timed out. I used the existing WSL Tailscale connection through the same SSH authentication. Reusing the simulator's HTTP connection reduced relay churn. A transient timeout remained, and the final stored browser state showed success and contained all 38 RTT samples. [Technical report](docs/PHASE8_MONITORING_REPORT.md) · [Walkthrough](docs/learning/PHASE8_MONITORING_WALKTHROUGH.md)

**Overhead.** The off–on–on–off replay held the request inputs, action noise and board power mode fixed. All 96 action chunks matched their references byte for byte. Mean loopback latency increased by 0.11% on Speed-first and 1.19% on Memory-first. The collector used about 112–114 MiB resident memory and less than 0.3% of one CPU core during the two on blocks. [Per-block and combined results](docs/data/phase8/overhead-summary.json)

**Compose and access.** The container reused the approved image with the NVIDIA runtime and read-only board utility mounts. The authenticated dashboard loaded Speed-first and recorded a 12-chunk replay with bitwise-matched output. Anonymous and cross-origin switch attempts were rejected. All 74 Python tests passed on the Jetson. [Compose evidence](docs/data/phase8/compose-validation.json)

## Phase 9 audit and portfolio

**Cross-phase comparisons.** Rebuilt the Phase 6.5 outputs from the original timing, memory and rollout files. Small floating-point summation differences have no effect on the published rows or selected frontier. The Phase 6 FP16-to-FP16 backend comparison supports the 6.60× headline. The Phase 6.5 graph-plus-five rows isolate the smaller selective INT8 contribution on the repeated workload. The SO-100 track has a separate model, control convention and offline quality metric.

**Public evidence.** Published sanitized receipts from 50 SO-100 runs and 11 LIBERO runs that previously required access to the retained archives. The audit checks the README table calculations, profile selection, repeated Phase 8 actions and recorded energy. The retained evidence checks also verify paired inputs, timing windows, error calculations and source hashes. [Evidence index](docs/PHASE9_EVIDENCE_INDEX.md)

**Final checks.** Reviewed license status, pinned dependencies, the private-network trust boundary, documentation links and the tracked files. All 74 tests passed on the Jetson. The WSL run skipped the two hardware and isolated-ONNX cases. Both live profiles repeated their Phase 6.5 actions bit for bit across all 24 measured chunks. The portfolio discloses AI assistance and retains the negative experiments. [Technical report](docs/PHASE9_TECHNICAL_REPORT.md) · [Final service replay](docs/data/phase9/final-service-replay.json) · [Interview preparation](docs/learning/INTERVIEW_PREPARATION.md)

## Entry template

- **Date and machine**
- **Question**
- **Command and relevant output**
- **What I can conclude**
- **Remaining question**
