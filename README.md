# Hardware-Aware VLA Model Compression & Edge Deployment on NVIDIA Jetson Orin NX 16GB

A vision-language-action (VLA) model uses visual observations and language instructions to predict actions. This project will measure how changes to a VLA model and its inference stack affect action quality, latency, memory use, and artifact size on an NVIDIA Jetson Orin NX 16GB.

Phase 1 inventories the target system and establishes the Python, testing, and logging workflow. The [roadmap](ROADMAP.md) describes the later work. Use the [learning log](LEARNING_LOG.md) to record what you verify on the board.

Phase 1 passed on the physical Orin NX. The repository includes the [validation report](docs/PHASE1_JETSON_REPORT.md) and [remote sync and verification workflow](docs/REMOTE_WORKFLOW.md).

Phase 2 runs the pretrained SmolVLA policy against recorded SO-100 demonstrations on the Jetson. It measures action chunk latency, model size, resource use, and offline action agreement with the demonstrations. See the [benchmark report](docs/PHASE2_SMOLVLA_REPORT.md), [walkthrough](docs/learning/PHASE2_WALKTHROUGH.md), and [reproduction workflow](docs/REMOTE_WORKFLOW.md#phase-2-smolvla).

Phase 2.5 uses a separate evaluation split to compare FP32, mixed FP16, and mixed BF16. It adds per-joint error, board energy estimates, runtime dtype checks, and component profiling. See the [comparative report](docs/PHASE2_5_BENCHMARK_REPORT.md), [walkthrough](docs/learning/PHASE2_5_WALKTHROUGH.md), and [reproduction workflow](docs/REMOTE_WORKFLOW.md#phase-25-floating-point-baseline).

Phase 3 studies INT8 and packed INT4 weights, component sensitivity, and an INT8 activation Q/DQ experiment. It pairs every result with the floating-point controls using identical evaluation windows and initial action noise. See the [PTQ report](docs/PHASE3_PTQ_REPORT.md), [quantization walkthrough](docs/learning/PHASE3_QUANTIZATION_WALKTHROUGH.md), and [reproduction workflow](docs/REMOTE_WORKFLOW.md#phase-3-post-training-quantization).

Phase 3.5 traces the packed-weight latency regression on the Orin NX, tests native INT4 and INT8 kernels on observed model shapes, and benchmarks six matched policy configurations plus a TensorRT gate pilot. Restoring the W8 archive once at startup reduced its mean latency from 1,231 ms to 825 ms, close to the 818 ms FP16 control, while keeping the smaller file on disk. See the [hardware report](docs/PHASE3_5_HARDWARE_REPORT.md), [walkthrough](docs/learning/PHASE3_5_WALKTHROUGH.md), and [reproduction workflow](docs/REMOTE_WORKFLOW.md#phase-35-hardware-aware-inference).

Phase 4 measures singular spectra across SmolVLA, executes rank-truncated FP16 factors directly, and compares storage, action quality and latency on matched Jetson runs. It also verifies a direct Tensor Train Matrix prototype on a toy case and on a real expert gate. See the [technical report and Pareto plots](docs/PHASE4_TENSOR_COMPRESSION_REPORT.md), [walkthrough](docs/learning/PHASE4_TENSOR_COMPRESSION_WALKTHROUGH.md), and [reproduction workflow](docs/REMOTE_WORKFLOW.md#phase-4-low-rank-and-tensor-network-compression).

Phase 4.5 compares activation-weighted and vanilla SVD at identical ranks, using Jetson GEMM timing and validation sensitivity to choose which MLP layers to compress. A frozen decision is evaluated on a separate SO-100 split. [Technical report](docs/PHASE4_5_ACTIVATION_AWARE_REPORT.md), [walkthrough](docs/learning/PHASE4_5_WALKTHROUGH.md), [reproduction workflow](docs/REMOTE_WORKFLOW.md#phase-45-activation-aware-rank-selection)

Phase 5 runs LIBERO/MuJoCo under WSL and compares local FP16 with remote FP16 inference on the Jetson. The separate Panda checkpoint receives fresh camera views and robot state after each executed action. [Closed-loop report and architecture](docs/PHASE5_LIBERO_REPORT.md), [walkthrough](docs/learning/PHASE5_SIMULATION_WALKTHROUGH.md), [reproduction workflow](docs/REMOTE_WORKFLOW.md#phase-5-libero-closed-loop)

![Live LIBERO rollout driven by Jetson FP16 inference, showing agent and wrist cameras](docs/media/phase5-libero-jetson.gif)

The Jetson policy placed the alphabet soup in the basket after 158 simulator steps. The clip plays at simulated speed and shows both camera views.

Phase 6 exports the LIBERO policy as vision, language-prefix and action-expert TensorRT engines on the Orin NX. TensorRT FP16 reduced matched model latency from 1,493 to 226 ms per chunk. Expert-only CUDA Graph capture raised closed-loop throughput to 6.97 simulator steps/s versus 2.15 for PyTorch FP16 at the same action horizon. The report also verifies selective and maximum-coverage native W8A8 and records their different action-drift outcomes. [Report](docs/PHASE6_TENSORRT_REPORT.md), [walkthrough](docs/learning/PHASE6_TENSORRT_WALKTHROUGH.md), [reproduction workflow](docs/REMOTE_WORKFLOW.md#phase-6-tensorrt-libero)

## LIBERO deployment trade-offs

Phase 6.5 compares 11 configurations on the physical Jetson. The timing and energy columns use 36 matched chunks per configuration. Four configurations also ran the same four held-out LIBERO episodes. Shared board RAM includes GPU use. The CUDA column reports the separate Nsight allocation trace, and deployable storage includes the checkpoint and engine files.

| Phase 6.5 configuration | Model ms/chunk | Peak board RAM (MiB) | Steady CUDA (GiB) | Storage (GB) | Board J/chunk | Chunk MAE | Held-out success |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| PyTorch FP16 | 1,492.96 | 6,149 | 1.569 | 1.22 | 17.23 | 0.00000 | 2/4 |
| PyTorch static FP16 | 1,476.63 | 6,275 | 1.569 | 1.22 | 17.20 | 0.00016 | — |
| TensorRT FP16 | 226.89 | 7,253 | 2.656 | 2.23 | 4.19 | 0.00066 | 2/4 |
| Selective W8A8 | 220.56 | 7,278 | 2.602 | 2.19 | 4.07 | 0.00139 | — |
| Maximum W8A8 | 188.16 | 7,117 | 2.179 | 1.79 | 3.26 | 0.08054 | Drift gate failed |
| FP16 + expert graph | 181.70 | 7,345 | 2.295 | 2.23 | 3.60 | 0.00066 | — |
| FP16 + five updates | 169.93 | 7,198 | 2.656 | 2.23 | 3.19 | 0.00633 | — |
| FP16 + expert graph + five updates | 148.87 | 7,158 | 2.295 | 2.23 | 2.95 | 0.00633 | 2/4 |
| Selective W8A8 + expert graph | 178.98 | 7,442 | 2.240 | 2.19 | 3.47 | 0.00139 | — |
| Selective W8A8 + five updates | 167.83 | 7,316 | 2.602 | 2.19 | 3.18 | 0.00622 | — |
| Selective W8A8 + expert graph + five updates | 146.66 | 7,251 | 2.240 | 2.19 | 2.85 | 0.00622 | 2/4 |

![Phase 6.5 Jetson Pareto plots for latency, memory, action drift, success and energy](docs/media/phase65-pareto.svg)

**Speed-first** selects selective W8A8 with expert CUDA Graph and five updates. **Memory-first** selects eager PyTorch FP16. The **balanced** rule also selects eager PyTorch because the four matched cases tie on success and PyTorch leads on all three footprint objectives. FP16 with expert CUDA Graph and five updates is the third nondominated configuration with matched task results. [Pareto report and startup memory](docs/PHASE6_5_PARETO_REPORT.md), [walkthrough](docs/learning/PHASE6_5_PARETO_WALKTHROUGH.md), [reproduction workflow](docs/REMOTE_WORKFLOW.md#phase-65-libero-pareto-analysis)

## LIBERO gRPC edge service

Phase 7 runs the speed-first and memory-first profiles on the Jetson from a local LIBERO simulator. Triton Inference Server 2.49 serves one versioned model at a time behind a gRPC gateway with explicit switching, health checks and metrics. The original 48 matched Triton replay calls returned exactly their archived actions. Mean model latency was 149.69 ms for speed-first and 1,562.26 ms for memory-first. The follow-up verified both profiles under native Triton and Docker Compose. Speed-first now runs in a separate policy process to avoid the original stub shutdown abort. [Technical report](docs/PHASE7_EDGE_REPORT.md), [beginner walkthrough](docs/learning/PHASE7_EDGE_WALKTHROUGH.md), [reproduction workflow](docs/REMOTE_WORKFLOW.md#phase-7-grpc-edge-backend)

Both synchronous profiles completed the matched Object task through Triton. Both one-step prefetch runs hit the 280-step limit, so synchronous execution remains the default. [Measured scheduler results](docs/data/phase7-edge.json)

## Live Jetson dashboard

Phase 8 combines native device readings, Triton metrics, rolling gateway timings and live LIBERO progress in a browser. The dashboard stores a day of readings in SQLite and can load Speed-first, load Memory-first or unload the active model through the Phase 7 gateway. Browser access uses authenticated SSH forwarding and a private operator token. [Technical report](docs/PHASE8_MONITORING_REPORT.md) · [Beginner walkthrough](docs/learning/PHASE8_MONITORING_WALKTHROUGH.md) · [Native and Compose setup](docs/REMOTE_WORKFLOW.md#phase-8-jetson-dashboard)

![Live Jetson dashboard during the recorded Speed-first LIBERO rollout](docs/media/phase8-dashboard.png)

The recorded Object task completed in 151 steps and 27.40 seconds of wall time. All 38 predicted action chunks matched the prior Phase 7 run bit for bit. [Dashboard demo](docs/media/phase8-demo.mp4) · [Actual simulator recording](docs/media/phase8-libero.mp4) · [Raw rollout and overhead evidence](docs/data/phase8/)

In four matched Jetson replay blocks, enabling monitoring changed mean loopback latency by +0.11% for Speed-first and +1.19% for Memory-first. All 96 measured action chunks matched their references bit for bit. [Overhead method and results](docs/PHASE8_MONITORING_REPORT.md#monitoring-overhead)

## Repository layout

| Path | Responsibility and rationale |
| --- | --- |
| `vla_jetson/diagnostics.py` | Parses CLI arguments, configures logging, and writes JSON. Keeping CLI behavior here lets tests call the collection code directly. |
| `vla_jetson/system_info.py` | Collects OS, Python, NVIDIA package versions, CUDA compiler metadata, TensorRT import status, RAM, and storage. The collector returns data so tests can inspect the report without parsing terminal output. |
| `vla_jetson/gpu.py` | Uses the Linux CUDA Driver API to enumerate devices and query their names. This keeps the native calls in one place and works with the integrated GPU without a Python CUDA package. |
| `vla_jetson/smolvla_*.py` | Stage pinned assets, load aligned offline observations, and run the SmolVLA benchmark. |
| `vla_jetson/benchmark_metrics.py`, `vla_jetson/tegrastats.py` | Calculate summaries and collect sampled Jetson telemetry outside the model implementation. |
| `vla_jetson/smolvla_runtime.py`, `scripts/` | Inspect checkpoint and runtime dtypes, profile the policy, and audit matched evaluation runs. |
| `vla_jetson/quantization.py`, `vla_jetson/smolvla_ptq.py` | Implement affine quantization, nibble packing, packed linear wrappers, and activation range collection. |
| `vla_jetson/native_ptq.py` | Adapts packed weights to verified CUDA operators and restores the original packed archive once for the dense FP16 path. |
| `vla_jetson/low_rank.py`, `vla_jetson/smolvla_low_rank.py`, `vla_jetson/tensor_train.py` | Construct SVD factors, install checkpoint-bound plans, and execute a standalone TT-Matrix contraction. |
| `vla_jetson/activation_svd.py`, `vla_jetson/phase45_data.py` | Collect activation moments, fit rank-truncated FP16 factors, and verify the disjoint episode splits. |
| `vla_jetson/libero_*.py` | Stage the separate LIBERO checkpoint, adapt simulator observations, run the local policy or remote service, and measure closed-loop rollouts. |
| `vla_jetson/edge*.py`, `vla_jetson/edge.proto`, `deploy/phase7/` | Define the gRPC protocol, profile lifecycle, serving backends, metrics and versioned Triton repository. |
| `vla_jetson/dashboard*.py`, `vla_jetson/monitor_metrics.py`, `vla_jetson/dashboard_web/`, `deploy/phase8/` | Collect board and inference measurements, serve the dashboard, and forward simulator progress and model controls. |
| `requirements/jetson-phase2.lock.txt` | Records the isolated Jetson aarch64 environment for the benchmark. |
| `vla_jetson/__init__.py` | Makes `vla_jetson` an explicit Python package. Running a module from the repository root makes local imports work without an editable install or `PYTHONPATH` setup. |
| `tests/` | Exercises diagnostic output and exit codes, and checks benchmark window selection, metric calculations, and telemetry parsing. |
| `README.md`, `ROADMAP.md`, `LEARNING_LOG.md` | Hold setup and reference material, phase goals and acceptance criteria, and dated learning notes respectively. |
| `docs/` | Records measured results from the physical Jetson and the reusable SSH workflow. |
| `.gitignore` | Excludes the per-checkout `.venv/`, Python bytecode, and local reports saved under `artifacts/`. |

## Set up on the Jetson

Start with an existing Jetson Linux installation for your Orin NX module and carrier board. Phase 1 requires **Python 3.10 or newer**. JetPack 6.2.2 is a documented reference for the Orin NX and bundles a Jetson Linux 36.5 Ubuntu 22.04-based image, CUDA 12.6, and TensorRT 10.3. The diagnostic reads the installed stack, so these versions serve as comparison values for that specific release. [NVIDIA JetPack 6.2.2](https://developer.nvidia.com/embedded/jetpack-sdk-622)

Open a terminal on the Jetson in the repository root and run the following commands.

```bash
python3 --version
python3 -m venv .venv
.venv/bin/python -m vla_jetson.diagnostics
.venv/bin/python -m unittest discover -s tests -v
```

| Command | What it does |
| --- | --- |
| `python3 --version` | Checks the system Python version before creating the environment. |
| `python3 -m venv .venv` | Uses Python's `venv` module to create a project-local interpreter environment with isolated Python package visibility. |
| `.venv/bin/python -m vla_jetson.diagnostics` | Runs the diagnostic module with that interpreter. Calling it by path also works without shell activation. |
| `.venv/bin/python -m unittest discover -s tests -v` | Uses Python's test runner to discover `test*.py` files starting in `tests/` (`-s`) and list each case (`-v`). |

If Ubuntu reports that `ensurepip` is unavailable during environment creation, run `sudo apt update` to refresh package indexes and `sudo apt install python3-venv` to install Ubuntu's virtual environment support for its default Python. Then rerun the environment creation command. `sudo` grants administrator privileges for these package operations. The diagnostic and tests run as a regular user. [Python virtual environments](https://docs.python.org/3.10/library/venv.html)

On Windows, an installed Python 3.10 or newer can run `python -m unittest discover -s tests -v` and `python -m vla_jetson.diagnostics` from the checkout. The Windows report includes Python, storage, and any CUDA compiler or TensorRT binding visible to that interpreter. The Linux-specific Jetson, GPU, and RAM sections are `null` there.

## Read and verify the diagnostic

| Report section | Source, meaning, and cross-check |
| --- | --- |
| `system`, `python` | `platform` and `sys` report the OS, kernel, architecture, Python version and executable, and whether that interpreter came from a virtual environment. `.venv/bin/python --version` prints the version of the selected interpreter. |
| `jetson` | The kernel device tree provides the board model. `/etc/nv_tegra_release` and the `nvidia-l4t-core` Debian package identify the L4T board support release. The installed `nvidia-jetpack`, `nvidia-jetpack-runtime`, or `nvidia-jetpack-dev` metapackages supply JetPack version evidence. `cat /etc/nv_tegra_release` displays the release file. `dpkg-query -W nvidia-l4t-core nvidia-jetpack nvidia-jetpack-runtime nvidia-jetpack-dev` shows package versions and can report missing entries on a component-only installation. Use the [JetPack archive](https://developer.nvidia.com/embedded/jetpack-archive) to look up the L4T release when no metapackage is installed. [NVIDIA package setup](https://docs.nvidia.com/jetson/jetpack/6.2/install-setup/index.html) |
| `cuda` | `nvcc --version` prints the toolkit compiler release when the compiler is on `PATH`. The collector also tries `/usr/local/cuda/bin/nvcc` and reads the default toolkit's `version.json` when present. It lists installed CUDA toolkit and runtime packages independently because installations can contain multiple versions or only runtime libraries. [NVIDIA CUDA version checks](https://docs.nvidia.com/deeplearning/tensorrt/latest/installing-tensorrt/prerequisites.html) |
| `tensorrt` | Debian package versions describe the installed libraries and bindings. `python_import_status` records whether the selected interpreter actually imported `tensorrt`. A regular virtual environment can hide system-wide Python bindings. `.venv/bin/python -c 'import tensorrt'` tries the same import directly (`-c` runs the quoted Python code). A child interpreter isolates a failed native import and uses a five-second timeout. |
| `gpu` | The Linux CUDA driver returns visible device ordinals and names through `cuInit`, `cuDeviceGetCount`, `cuDeviceGet`, and `cuDeviceGetName`. Device enumeration avoids creating a CUDA context or running a kernel. When installed, `tegrastats --interval 1000` independently displays GPU activity under `GR3D_FREQ` at one-second intervals. Press `Ctrl+C` to stop it. [CUDA initialization](https://docs.nvidia.com/cuda/archive/12.6.3/cuda-driver-api/group__CUDA__INITIALIZE.html), [CUDA device queries](https://docs.nvidia.com/cuda/archive/12.6.0/cuda-driver-api/group__CUDA__DEVICE.html), [Tegrastats reference](https://docs.nvidia.com/jetson/archives/r36.5/DeveloperGuide/AT/JetsonLinuxDevelopmentTools/TegrastatsUtility.html) |
| `ram` | Linux exposes usable system RAM (`MemTotal`) and estimates how much memory new applications can use without swapping (`MemAvailable`). `cat /proc/meminfo` displays both fields. The diagnostic multiplies the kernel's `kB` values by 1,024 to report bytes. The Jetson iGPU and CPU share physical RAM, so available system RAM is a snapshot and gives no guaranteed model allocation size. [Linux memory fields](https://man7.org/linux/man-pages/man5/proc_meminfo.5.html), [CUDA for Tegra memory](https://docs.nvidia.com/cuda/cuda-for-tegra-appnote/) |
| `storage` | `shutil.disk_usage` returns total and free bytes for the filesystem containing the selected directory. `df -h .` prints rounded, human-readable values for the current directory. Use `--storage-path` with the directory where model artifacts will live if that directory is on a different mount. |

Individual readings may be `null`, and package maps may be empty when their sources are unavailable. GPU status is `detected`, `no_devices`, `unavailable`, or `driver_error`. TensorRT reports `importable`, `not_found` when the module is invisible to the interpreter, `import_failed` when the attempted import fails, or `probe_failed` when the child process cannot start or times out. Exit code `0` means a report was produced. Invalid arguments or an inaccessible storage directory exit with code `2`.

## Dependencies

| Dependency | Why Phase 1 uses it |
| --- | --- |
| Python standard library | `argparse`, `json`, and `logging` handle the CLI, report, and messages. `pathlib`, `platform`, `sys`, `re`, and `shutil` read files and system metadata, parse versions, locate `nvcc`, and measure disk space. `subprocess` runs optional commands with a timeout and no shell. The TensorRT child uses `importlib.util` to check module visibility before importing. |
| `ctypes` and `libcuda.so.1` | `ctypes` calls the C API in the existing NVIDIA driver, passing typed output pointers for device IDs and counts and a buffer for names. If the driver is unavailable, the diagnostic still produces the report and records the GPU probe status. |
| Jetson Linux files and optional system commands | `dpkg-query` reads the local Debian package database once, using a tab-delimited format and keeping rows in the `installed` state. `nvcc` reports the installed compiler release when the development toolkit is available. The NVIDIA release file, device tree, and `/proc/meminfo` expose the remaining Linux metadata. |
| `unittest`, `unittest.mock`, and `tempfile` | These standard-library modules run tests, supply controlled probe inputs, and create temporary directories for storage checks. |

Phase 1 diagnostics and the original tests use the standard library. Benchmarks and PTQ tests use the pinned Phase 2 environment in `requirements/jetson-phase2.lock.txt`. The PTQ tests are skipped when PyTorch is absent. JetPack, CUDA, and TensorRT are inspected as part of the machine's existing environment.

## Logging and tests

Log from each module with `logging.getLogger(__name__)` and configure logging at the CLI boundary. Use `INFO` for normal progress, `DEBUG` for probe details and expected missing sources, `WARNING` for timeouts or failed live checks, and `ERROR` for any future operation that cannot complete. JSON goes to standard output and logs go to standard error.

```bash
mkdir -p artifacts
.venv/bin/python -m vla_jetson.diagnostics --storage-path . --log-level DEBUG > artifacts/jetson-diagnostics.json
```

`mkdir -p` creates `artifacts/` if needed. `--storage-path .` selects the current directory's filesystem and `--log-level DEBUG` shows details for attempted probes. The shell's `>` writes standard output to the JSON file and replaces any previous contents of that file. Logs stay visible in the terminal.

Add tests under `tests/` with filenames beginning in `test_` and test methods beginning in `test_`. Supply deterministic inputs at file, command, or driver boundaries for unit tests. CLI smoke tests should assert platform-independent behavior. Run the same test command before and after each change, then use the Jetson checklist in the [learning log](LEARNING_LOG.md) to validate that the board reports the expected data.
