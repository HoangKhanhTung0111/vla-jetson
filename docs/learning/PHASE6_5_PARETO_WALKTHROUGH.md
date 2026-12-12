# Phase 6.5 multi-objective optimization walkthrough

## Disk, CUDA allocations and board RAM

The checkpoint and serialized engine plans are files. Loading can hold the checkpoint, serialized bytes, TensorRT weights and execution buffers at the same time. During serving, graph capture can keep static inputs and memory pools resident. These lifetimes explain why a small plan on disk can have a large runtime footprint.

The Jetson CPU and GPU use the same physical DRAM. A `tegrastats` sample describes total board usage. An Nsight allocation event describes when a CUDA allocation enters or leaves the process. A TensorRT allocation can contribute to the CUDA trace and board usage while the PyTorch allocator stays flat. Report the board measurement beside the CUDA subtotal. Adding the two would count physical GPU-backed pages twice. [CUDA for Tegra](https://docs.nvidia.com/cuda/archive/11.4.4/pdf/CUDA-for-Tegra-AppNote.pdf), [Nsight CUDA memory tracking](https://docs.nvidia.com/nsight-systems/UserGuide/index.html)

`benchmark_phase65.py` runs one pass for synchronized model timing and energy and another under Nsight. The trace starts before CUDA initialization. `audit_phase65_memory.py` starts with no live addresses, applies allocations and frees, and carries remaining addresses into the next stage. An early allocation contributes to steady-state memory until it is freed. An incomplete trace stays unavailable in the ranking.

A capture can hold new graph buffers and still lower the steady footprint. Here PyTorch's graph entry clears its unused cache. The traced graph variants recover that reserved space after the higher engine-load and warm-up peak. The startup number still determines whether all allocations fit while the service launches.

## Test combinations before ranking them

Graph replay reduces launch overhead. Reducing the number of denoising updates changes the numerical integration. Selective W8A8 changes expert matrix products. Their interactions can change actions and timings together. The combinations use the same input bytes and noise as the matched control. The audit checks both the mean full-chunk drift and the worst first action before shortlisting configurations.

LIBERO determines task success after MuJoCo executes commands. Two feedback loops can visit different states after the first action. The additional cases pair the initial state, seed, horizon and instruction, and let each policy run its own trajectory. The Wilson interval quantifies sample uncertainty for four episodes, and small differences in success counts still need careful interpretation.

## Read the four plots

The bottom left of latency versus energy favors fast, low-energy predictions. The top left of memory versus success favors higher success with less memory. A point can appear on a pairwise frontier and become dominated once storage or task outcomes are included. Final profile selection starts with qualifying configurations that have complete matched measurements, then applies explicit deployment priorities.

The physical runs give a concrete trade-off. Selective W8A8 with the expert graph and five updates ran at 146.66 ms per chunk, while eager PyTorch kept the smallest runtime footprint and the same outcomes on the four new scenes. The balanced rule's normalized tie-break favors eager PyTorch here because it gives every objective equal weight. The Wilson intervals in the task plot show the uncertainty from four cases. [Measurements and selected profiles](../PHASE6_5_PARETO_REPORT.md#deployment-frontier-and-profiles)

## Reproduce and inspect

Run the timing and independent CUDA-memory passes before selecting new episodes. Check receipts for errors. The bounded W4A16 probe checks for packed INT4 weights with half activations in a single inspected tactic. If Nsight has no allocation table, verify capture started before Python and used `--cuda-memory-usage=true`. If the shortlist is empty, inspect missing objectives and failed drift checks. [Command workflow](../REMOTE_WORKFLOW.md#phase-65-libero-pareto-analysis), [reference analysis and validation status](../PHASE6_5_PARETO_REPORT.md)
