# Phase 3.5 hardware-aware inference walkthrough

## Why a smaller file can run slower

A low-bit archive stores more weights per byte. During inference, a linear layer still has to multiply an activation matrix by its weights. In the Phase 3 implementation, unpacking, scaling, and dtype conversion dispatch separate CUDA work. An FP16 weight matrix is written before the next FP16 GEMM reads it. LeRobot also asks for `linear.weight.dtype` in attention. The original wrapper reconstructs a real tensor for that request, so some of the reconstruction work serves a metadata read.

Think of a linear call as `[M, K] × [K, N] → [M, N]`. A batch of camera patches can have a large `M` and amortize one weight load across many tokens. The language backbone builds its prefix and KV cache. The flow-matching expert updates a whole 50-action chunk in ten denoising steps. Its GEMMs frequently see `M = 50` and repeat across those steps. An autoregressive token-decode benchmark has a different shape and call schedule.

## What the profiler measures

Warm the model, then capture a separate matched chunk in Nsight Systems. The trace marks the CUDA launches that occurred inside each linear and dequantization range. The SQLite analysis uses the CUDA correlation ID and launch thread to attribute each kernel. This yields real kernel counts and summed GPU execution time. A second set of CUDA event spans measures stage elapsed time and includes launch gaps. The policy timing runs separately, without the instrumented ranges and event recording.

The trace accounts for explicit CUDA copy bytes. For dequantization it also totals the actual packed payload, scale and reconstructed tensor sizes at each invocation. That total is a lower bound on logical tensor traffic. Extra unpacking intermediates and the subsequent GEMM reads add work. Cache reuse controls how much reaches DRAM. The Jetson's current unprivileged Nsight Compute runs emitted a privileges warning and returned empty counter files, and Nsight Systems GPU metrics could not access a supported GPU. The report therefore gives kernel time, observed launches, explicit copies and logical byte counts, with clear limits on the attribution of DRAM traffic. [Nsight Systems on Jetson](https://docs.nvidia.com/jetson/jetpack/6.2/introduction/index.html)

Arithmetic intensity estimates useful operations per minimum byte of input, weight and output traffic. To put it in context, measure a large streamed CUDA copy and a dense FP16 GEMM on this board. Comparing those reference ceilings with the actual operation rates and matrix shapes helps distinguish compute pressure, memory pressure and dispatch overhead. It gives a diagnosis at the measured configuration. Per-kernel saturation requires counters and is a separate claim.

## Hardware paths

- **Fused INT4 with BF16 activations.** Recode the educational low-nibble-first signed weights into ATen's offset-eight, high-nibble-first input. Tile them with the installed converter. The fused GEMM consumes the packed representation and its BF16 group scales. A BF16 input cast and FP16 output cast adapt it to the surrounding policy. An independent dense BF16 oracle checks nonzero weights and activations.
- **Native W8A8.** Quantize weights symmetrically per output row. Use the existing disjoint activation calibration to round and clip each input to signed INT8. `_int_mm` accumulates in INT32. Apply the weight and activation scales, add bias, and return FP16. The adapter pads small or awkward shapes to the installed operator's requirements. The earlier Phase 3 activation Q/DQ case instead restored floating-point activations before the GEMM and used per-group weight scales.
- **Startup staging.** Reload a verified packed Phase 3 archive, restore each weight once, replace its wrapper with a dense FP16 linear, and release the packed device buffers. This avoids weight materialization in the timed path and retains the small disk file. VRAM then tracks the dense model. Startup still uses the reference checkpoint to rebuild the topology and load the packed state.

The native policy variants keep vision and the sensitive state/action projections in FP16. The measured shape tests informed which kernel to use for the language backbone and expert. The project's metadata shim exposes only the original weight shape and dtype for LeRobot's audited attention reads. The wrapper owns the actual packed CUDA buffers. Check the full-policy CUDA trace for kernel dispatch and the paired predictions for numerical effects.

TensorRT can fuse INT4 weight reconstruction into the multiplication for specific shapes. Its inspector showed a fused tactic for the sampled language and expert shapes and a conversion followed by GEMM for the vision shape. The INT8 expert gate GEMM was faster than its FP16 TensorRT counterpart in isolation. Inside SmolVLA the pilot enqueues a separate engine for each gate call on the current Torch CUDA stream, prepares FP32 buffers and converts each result back to FP16. Across 160 calls per chunk, those costs and the unchanged part of the model matter. The full pilot averaged 889 ms versus 818 ms for FP16.

If the goal is a smaller file and near-FP16 latency, the measured W8 startup-staged path used a 573 MB archive and ran at 825 ms with essentially dense CUDA allocation. If the weights must stay packed in CUDA, the measured language-only W8A8 path used 17% less peak live CUDA allocation and ran at 873 ms. PyTorch separately reports memory it has reserved. TensorRT's own allocations require system telemetry or a TensorRT-specific measurement.

## Reading the quality results

Every full run sees the same four episodes, 32 evaluation windows and explicit FP32 noise hashes. **Ground-truth error** compares a denormalized prediction to the recorded action. **Quantization drift** compares predictions from two implementations with identical inputs and initial noise. A model can drift from FP16 and land closer to a particular recorded action. This small offline set measures agreement, and a separately designed closed-loop experiment would measure task completion.

The evaluation dataset is `lerobot/svla_so100_pickplace` on SO-100. The state/action schema has six dimensions. The first five follow the dataset's legacy degree grid, and the gripper uses its recorded scale. The evaluation uses same-row actions and 49 following targets. Norm statistics come from separate episodes. A future LIBERO setup uses a Panda simulator and a compatible checkpoint, plus its own state/action processors. Test the observation contract on a simulator host and the inference contract on the Jetson before joining them. [Evaluation and LIBERO feasibility](../PHASE3_5_HARDWARE_REPORT.md#evaluation-audit-and-libero-feasibility)

## Reproduce

Use the [remote workflow](../REMOTE_WORKFLOW.md#phase-35-hardware-aware-inference). Inspect the Nsight files and the per-range kernel summaries first. Compare isolated timings on the same observed `(M,K,N)` dimensions. Then inspect `variants.csv` and each run's `benchmark.json` for warm-up configuration, energy, action errors, and archive versus CUDA residency. The [technical report](../PHASE3_5_HARDWARE_REPORT.md) describes the measured trade-offs and backend status.
