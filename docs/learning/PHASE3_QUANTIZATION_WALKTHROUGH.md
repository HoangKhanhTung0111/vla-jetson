# Phase 3 quantization walkthrough

## From floating point to integer codes

Post-training quantization changes the numerical representation of a trained model. For a real value `x`, choose a positive scale `s` and integer zero point `z`. Store `q = clamp(round(x / s) + z, qmin, qmax)`. Reconstruct `x_hat = (q - z) * s`. Rounding and clipping determine the reconstruction error. PyTorch's `round` uses ties-to-even.

- **Symmetric.** Center the code range at zero and set `z = 0`. The project uses `[-127, 127]` for INT8 and `[-7, 7]` for INT4. With `[-7.0, -2.4, 0, 7]`, INT4 uses `s = 1` and stores `[-7, -2, 0, 7]`. The recovered `-2.0` differs from `-2.4` by `0.4`.
- **Asymmetric.** Include zero in the interval and use an unsigned grid. For `[-2, 3]` with INT8, `s = 5 / 255` and `z = 102`. Code 102 reconstructs zero. The test compares this code path with PyTorch's `quantize_per_tensor` on a known input.

Per-tensor quantization shares one scale across a tensor. Per-channel quantization gives each selected axis slice its own scale. In the model's group-wise scheme, a weight matrix `[out_features, in_features]` gets one scale for every group of up to 64 input positions in each output row. For a matrix `[32, 130]`, the grouped workspace has shape `[32, 3, 64]` and the FP32 scale shape is `[32, 3, 1]`. The final group is zero-padded during quantization and trimmed after reconstruction. Padding and metadata count toward storage.

INT8 uses one byte per code. INT4 stores two codes per byte. Signed codes use two's-complement nibbles, with the first code in bits 0–3 and the second in bits 4–7. Packing `[-8, 7, -1]` produces bytes `0x78, 0x0f`. The decoded logical length discards the spare nibble. The signed packer can represent `-8`; the symmetric quantizer uses the narrower balanced range. Tests cover signed and unsigned round trips, grouping along a non-leading axis, scale reconstruction, invalid inputs, and archive round trips.

## Storage and computation in this project

| Path | Resident weights | What performs the linear operation |
| --- | --- | --- |
| FP16 control | Dense FP16 | PyTorch linear under CUDA autocast |
| Fake W4A16 | Dense FP16 values after one INT4 round trip | Same floating-point linear |
| Packed W8A16 | Signed INT8 buffers plus FP32 scales | Materialize FP16 weights, then run the same floating-point linear |
| Packed W4A16 | Two INT4 nibbles per byte plus FP32 scales | Unpack, materialize FP16 weights, then run the same floating-point linear |
| W8A8 Q/DQ | Packed INT8 buffers with calibrated activation scales | Quantize activations to INT8 and restore them to floating point before multiplication |
| Native low-bit kernel | A backend-specific packed or integer representation | Dispatch an integer or fused weight-only operator supported by that backend |

The last row is an independently probed possibility. The policy benchmark's packed wrappers all use floating-point GEMM. The fake case gives a control for the same weight rounding with the persistent dense representation and without repeated weight materialization. Their output parity and timing difference help interpret the cost of the educational implementation.

The wrappers replace eligible linear modules in the vision encoder and connector, language backbone, action expert, and policy projections. Biases, embeddings, normalization parameters, and convolution weights remain floating point. Coverage divides the number of replaced weight elements by the total logical parameter count. A tied weight is skipped to preserve shared storage. The archive contains packed buffers, scales, and remaining FP16 tensors, and records the per-layer plan for a checked reload.

LeRobot inspects `linear.weight.dtype` in its attention code. The wrapper exposes a genuine reconstructed weight for those accesses, so a dtype read can also materialize the weight. A separate matched probe records CUDA event spans for explicit linear calls and weight attribute reads. Spans observed in that probe include launch gaps and instrumentation overhead. Primary latency measurements run without those hooks.

## How the evaluation controls randomness

Use Phase 2.5's 32 windows from episodes 10, 20, 30, and 40, with the same dataset hashes, normalization receipt, and timing boundaries. The runner passes a FP32 initial action-noise tensor of shape `[1, 50, 32]` directly to the policy. Each trial stores its SHA-256. Comparing these digests catches accidental changes in seed, noise generation, or trial order. The FP16 control is also checked against the historical Phase 2.5 predictions.

Report denormalized output against the demonstrations and against both floating-point references. The FP16 pairing isolates weight rounding and activation Q/DQ from the earlier FP32-to-FP16 change. The first predicted action aligns with the current recorded frame and the other 49 actions remain within the same episode. The two errors answer different questions. A small drift can still change the demonstration error, and a lower offline error on four episodes does not establish a better control policy.

For W8A8, collect input maxima from eight FP16 chunks on episodes 11, 21, 31, and 41. These episodes are distinct from evaluation and from the normalization reference episodes 3–9. Each observed linear uses a fixed activation scale `max(abs(x)) / 127`. A value outside the calibration range saturates at runtime. Layer input ranges are collected from forward calls without fitting to action labels. Unobserved layers stay floating point. The actual activation GEMM in this path remains floating point after Q/DQ.

For a genuine integer linear, each group's integer dot product would be scaled by `s_activation * s_weight[row, group]` before summing across the groups and adding the bias. One integer GEMM followed by a single scale per output channel only supports simpler weight scaling. This distinction is one reason a successful isolated INT8 GEMM does not establish support for the full group-wise model.

## Reproduce and inspect

The [remote workflow](../REMOTE_WORKFLOW.md#phase-3-post-training-quantization) stages calibration assets, runs the matched precision and sensitivity conditions, and gathers the backend probes. Begin with a short smoke run when changing the packing or runtime. Compare `variants.csv` for resource and drift metrics, `per_dimension.csv` for action errors, and `benchmark.json` inside a run for noise hashes, layer layouts, or materialization counts. The [Phase 3 report](../PHASE3_PTQ_REPORT.md) records hardware results and supported paths.

## What the Jetson measurements show

Full INT4 shrank the archive from 900 MB to 394 MB. Peak allocated CUDA memory fell from 0.898 GiB to 0.523 GiB. The same INT4-rounded values took about 812 ms when stored densely and 1,803 ms with packed weights materialized during inference. The matching predictions demonstrate that the archive format and the rounding are separate decisions. The runtime comparison shows the cost of this eager reconstruction path.

The input and output projections contributed 1.16 MAE of output drift even though their weights are only 0.36% of the model. The action expert was the most expensive component to reconstruct because it runs repeatedly during denoising. The packed weight audit measures matrix reconstruction directly. Use the paired action errors to judge how those perturbations propagate through the policy.

TensorRT executed a native INT8 GEMM in the small test graph. Its INT4 graph retained packed weights and converted them separately for FP16 GEMM. PyTorch also accepted one private INT4 operator shape and one native INT8 matrix shape. An isolated backend result does not determine what the full policy can dispatch. [Backend results](../PHASE3_PTQ_REPORT.md#installed-backend-compatibility)
