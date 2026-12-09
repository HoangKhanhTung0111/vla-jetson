# Phase 1 physical Jetson validation

**Result** — The diagnostic CLI exited successfully and all eight tests passed on the physical NVIDIA Jetson Orin NX 16GB. The board clock reported `2026-12-08T16:33:16Z` during the native cross-check. The tests ran in 0.224 seconds.

## Hardware and operating system

| Item | Observed value | Cross-check |
| --- | --- | --- |
| Module | NVIDIA Jetson Orin NX 16GB (`P3767-0000`) | The device tree reported `NVIDIA Jetson Orin NX Engineering Reference Developer Kit` and `nvidia,p3767-0000`. NVIDIA identifies that module as the 16GB SKU. [NVIDIA hardware configurations](https://docs.nvidia.com/jetson/archives/r35.6.1/DeveloperGuide/IN/QuickStart.html) |
| OS and architecture | Ubuntu 22.04.5 LTS, `aarch64`, Linux `5.15.148-tegra` | `/etc/os-release` identified Ubuntu. The CLI and `uname -srm` agreed on the kernel and architecture. |
| GPU | One CUDA-visible GPU, ordinal `0`, `Orin` | `nvidia-smi -L` reported `Orin (nvgpu)`. `tegrastats --interval 1000` also reported GPU activity under `GR3D_FREQ`, which was 0% during the idle sample. |
| RAM | 16,416,145,408 bytes usable (15.289 GiB). 14,098,309,120 bytes available (13.130 GiB) at CLI sampling time. | `/proc/meminfo` reported `MemTotal` of 16,031,392 kB, an exact match after conversion to bytes. A separate read reported `MemAvailable` of 13,778,256 kB (13.140 GiB). Available memory changes between reads. |
| Project storage | NVMe, ext4, 981,814,759,424 bytes total (914.386 GiB) and 656,435,023,872 bytes available (611.353 GiB). | `df -B1 --output=source,fstype,size,used,avail,target .` matched total capacity and reported 656,435,011,584 available bytes a moment later. The free-space readings differed by 12,288 bytes. |

## Installed software and runtime visibility

| Item | Observed value | Cross-check |
| --- | --- | --- |
| Jetson Linux (L4T) | `36.4.7` | `/etc/nv_tegra_release` recorded `R36` and revision `4.7`. The installed `nvidia-l4t-core` was `36.4.7-20250918154033`. |
| JetPack metapackages | None of the three queried metapackages installed | `dpkg-query` confirmed that `nvidia-jetpack`, `nvidia-jetpack-runtime`, and `nvidia-jetpack-dev` were absent. Record the L4T release and individual software versions for this installation. |
| CUDA toolkit and compiler | Toolkit `12.6.11`, `nvcc` release `12.6`, build `V12.6.85` | `/usr/local/cuda/version.json` showed `12.6.11`. The absolute compiler path worked. `nvcc` was absent from the non-interactive SSH `PATH`, so the CLI used `/usr/local/cuda/bin/nvcc`. |
| CUDA packages | `cuda-toolkit-12-6` and `cuda-runtime-12-6` at `12.6.11-1`, `cuda-cudart-12-6` at `12.6.77-1`, `cuda-nvcc-12-6` at `12.6.85-1` | `dpkg-query` confirmed the package versions. The compiler package was verified separately from the CLI toolkit and runtime inventory. |
| TensorRT | System import `10.3.0`. Packages `tensorrt`, `libnvinfer10`, and `python3-libnvinfer` at `10.3.0.30-1+cuda12.5`. | System `python3` imported TensorRT successfully. The CLI reported `not_found` for the project interpreter and a direct import there raised `ModuleNotFoundError`. `.venv/pyvenv.cfg` confirmed `include-system-site-packages = false`. |
| Python | `3.10.12` for both system Python and `.venv/bin/python` | `--version` agreed with the CLI. The CLI reported `virtual_environment: true`. |

## Reproducing the run

The remote project directory was created for the validation. The uploaded project files were checked against local SHA-256 hashes. The isolated Python environment was created with `python3 -m venv --without-pip .venv` because Phase 1 uses the standard library. Run the following from the remote project root. The diagnostic command writes JSON to a file while leaving logs visible on the terminal. The test command discovers the existing tests and lists each case.

```bash
mkdir -p artifacts
.venv/bin/python -m vla_jetson.diagnostics --storage-path . > artifacts/phase1-jetson.json
.venv/bin/python -m unittest discover -s tests -v
```

The raw diagnostic, diagnostic log, native cross-check output, and test log from the validation were saved under `artifacts/` on both machines. The [remote workflow](REMOTE_WORKFLOW.md) describes how to repeat the sync and checks.
