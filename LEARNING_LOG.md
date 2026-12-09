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
- [x] Save a diagnostic JSON report as shown in the [README](README.md#logging-and-tests).
- [x] Check the board model and L4T release, and record whether JetPack metapackages are installed.
- [x] Record the CUDA compiler and toolkit metadata separately from installed runtime packages.
- [x] Record the TensorRT Debian package versions and compare imports from the project interpreter and system Python.
- [x] Check the detected GPU name, usable and available RAM, and free space on the project storage mount.

## Entry template

- **Date and machine**
- **Question**
- **Command and relevant output**
- **What I can conclude**
- **Remaining question**
