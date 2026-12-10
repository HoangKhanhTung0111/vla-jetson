# Phase 3 post-training quantization on Jetson Orin NX 16GB

## Experimental setup

The study reuses the pinned SmolVLA base checkpoint, the Jetson Linux 36.4.7 and CUDA 12.6.11 system, and the aarch64 Python 3.10 environment with PyTorch 2.8.0 and LeRobot 0.4.4. MAXN mode 0, batch size 1, TF32 disabled, four warm-ups and 32 measured windows apply to each benchmark. The policy uses 50 actions and ten flow steps per chunk. The group size is 64 input positions per output row, with FP32 scales. [Phase 2.5 controls](PHASE2_5_BENCHMARK_REPORT.md)

The evaluation uses episodes 10, 20, 30, and 40 from the same dataset revision as Phase 2.5. State and action normalization statistics come from episodes 3–9. The W8A8 experiment observes eight FP16 action chunks in episodes 11, 21, 31, and 41. Only its activation scales depend on those windows. The evaluation identity includes each recorded state, action target, seed, and SHA-256 of the explicit initial FP32 action noise. The FP16 control reproduces the historical predictions exactly, allowing comparison with both the prior FP32 reference and the paired FP16 control. [Pinned dataset](https://huggingface.co/datasets/lerobot/svla_so100_pickplace/tree/87169e502b742f989b96c952bff7af55e248d467)

The weight-only variants cover selected `Linear` weights. Embeddings, convolution weights, normalization parameters, biases, and tied weights remain floating point. The separate component runs change one of vision and its connector, the language backbone, the action expert, or the policy projections. The predefined selective plan uses INT4 vision weights and INT8 language weights with a FP16 expert and FP16 policy projections. Its assignment was fixed before scoring evaluation data.

Every packed model runs floating-point dense GEMM after unpacking and dequantization. The fake W4A16 control stores the already rounded values as dense FP16 tensors. W8A8 adds static activation quantize-dequantize before FP16 multiplication. A separate probe measures weight reconstruction with CUDA events, and the main timing loop runs without those events. Storage is the byte size of the actual PyTorch archive, including unquantized tensors and metadata. Board energy is an estimate from the timestamped `VDD_IN` series over the complete measured loop. [Quantization walkthrough](learning/PHASE3_QUANTIZATION_WALKTHROUGH.md)

## Packed storage and dequantization cost

The full W8A16 and W4A16 plans each replaced 353,871,616 of 450,046,176 logical parameters (78.63%). The packed files measured 573,187,155 bytes and 394,155,219 bytes respectively, against 900,316,509 bytes for dense FP16. The fake W4A16 archive measured 900,373,085 bytes. All 32 fake W4A16 predictions matched their packed W4A16 counterparts exactly.

The separate materialization probe observed 1,419 reconstructions from linear calls and 512 from `.weight` reads in each full packed model. The summed CUDA event spans for W8A16 were about 522 ms from calls and 133 ms from attribute reads. W4A16 measured 905 ms and 282 ms, respectively. These event spans include instrumentation and scheduling gaps. The uninstrumented model timings provide the end-to-end comparison.

## Runtime and model storage

File sizes use decimal MB. Latency columns measure the synchronized policy call, and throughput divides completed chunks by that duration. Pipeline samples and both timing boundaries are in each run's JSON. RAM is the sampled board-wide peak. CUDA peaks come from the PyTorch allocator.

The historical Phase 2.5 FP32 run provides a separate hardware reference. Its two sweeps averaged 1,084 ms per chunk, peaked at 1.753 GiB allocated on CUDA, and used an estimated 19.32 J per chunk. The current FP16 replay is the timing control for the PTQ variants. [Phase 2.5 comparison](PHASE2_5_BENCHMARK_REPORT.md#measured-runtime-and-estimated-board-energy)

| Variant | Archive (MB) | Policy mean / p50 / p95 (ms) | Chunks/s | Peak RAM (MiB) | CUDA allocated / reserved (GiB) |
| --- | ---: | ---: | ---: | ---: | ---: |
| FP16 control | 900.32 | 849 / 847 / 860 | 1.178 | 5561 | 0.898 / 0.936 |
| W8A16 packed | 573.19 | 1231 / 1230 / 1245 | 0.812 | 5749 | 0.678 / 0.805 |
| W4A16 packed | 394.16 | 1803 / 1796 / 1841 | 0.555 | 5741 | 0.523 / 0.662 |
| W4A16 fake | 900.37 | 812 / 812 / 822 | 1.231 | 5454 | 0.898 / 0.936 |
| Vision W4A16 | 761.31 | 907 / 907 / 919 | 1.103 | 5263 | 0.873 / 1.062 |
| Language W4A16 | 674.28 | 892 / 893 / 903 | 1.121 | 5250 | 0.691 / 0.893 |
| Expert W4A16 | 761.51 | 1606 / 1605 / 1616 | 0.623 | 5288 | 0.764 / 0.818 |
| Projections W4A16 | 898.01 | 840 / 837 / 853 | 1.191 | 5316 | 0.895 / 0.934 |
| Selective | 613.92 | 935 / 933 / 954 | 1.069 | 5343 | 0.730 / 0.908 |
| W8A8 Q/DQ | 573.33 | 1742 / 1740 / 1753 | 0.574 | 5488 | 0.684 / 0.807 |

| Variant | Estimated mean / sampled peak input power (W) | Peak GPU temperature (°C) | Estimated energy (J/chunk) |
| --- | ---: | ---: | ---: |
| FP16 control | 13.16 / 15.17 | 63.56 | 11.27 |
| W8A16 packed | 16.27 / 17.83 | 66.75 | 20.16 |
| W4A16 packed | 15.71 / 17.83 | 67.72 | 28.45 |
| W4A16 fake | 13.47 / 14.85 | 66.41 | 11.04 |
| Vision W4A16 | 14.13 / 16.59 | 65.94 | 12.92 |
| Language W4A16 | 14.06 / 15.98 | 65.53 | 12.65 |
| Expert W4A16 | 15.10 / 16.43 | 67.25 | 24.37 |
| Projections W4A16 | 13.36 / 14.93 | 65.38 | 11.32 |
| Selective | 14.58 / 16.78 | 65.72 | 13.75 |
| W8A8 Q/DQ | 15.33 / 17.79 | 67.53 | 26.82 |

Full packed INT4 cut the archive by 56.2% and peak allocated CUDA memory by about 42% relative to FP16. Its mean latency more than doubled and estimated energy rose from 11.27 J to 28.45 J per chunk. Both full packed paths had higher sampled board-wide RAM than FP16 in these runs. The fake path uses the same FP16 kernels as the control. Small timing differences between dense or lightly modified runs are descriptive because each variant has one timed sweep.

## Sensitivity and paired output drift

Each cell reports MAE / RMSE in recorded action units. Demonstration error measures agreement with recorded actions. Drift compares the same 50 predicted actions to a model reference. The hold-state first-action score is 1.93 / 2.97, and its full-chunk score is 10.04 / 16.17. See `per_dimension.csv` for the six joints at both horizons and `weight_reconstruction.csv` for errors in each packed layer.

| Variant | Quantized weights | First action vs demonstration | Full chunk vs demonstration | Full drift vs FP16 | Full drift vs FP32 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Historical FP32 | 0 | 3.63 / 5.31 | 10.59 / 15.52 | 2.73 / 5.14 | 0.00 / 0.00 |
| FP16 control | 0 | 3.48 / 4.98 | 9.93 / 14.78 | 0.00 / 0.00 | 2.73 / 5.14 |
| W8A16 packed | 353,871,616 | 3.50 / 5.00 | 9.99 / 14.87 | 0.18 / 0.34 | 2.69 / 5.15 |
| W4A16 packed | 353,871,616 | 3.73 / 5.66 | 10.47 / 15.38 | 3.02 / 4.69 | 4.70 / 7.14 |
| W4A16 fake | 353,871,616 | 3.73 / 5.66 | 10.47 / 15.38 | 3.02 / 4.69 | 4.70 / 7.14 |
| Vision W4A16 | 96,731,136 | 3.68 / 5.36 | 10.29 / 15.11 | 1.79 / 3.62 | 2.69 / 4.33 |
| Language W4A16 | 157,286,400 | 3.55 / 5.06 | 9.80 / 14.64 | 1.75 / 2.70 | 3.70 / 6.28 |
| Expert W4A16 | 98,222,080 | 3.54 / 5.17 | 10.22 / 15.06 | 1.26 / 1.88 | 3.44 / 6.00 |
| Projections W4A16 | 1,632,000 | 3.63 / 5.14 | 10.07 / 15.05 | 1.16 / 1.80 | 3.40 / 6.10 |
| Selective | 254,017,536 | 3.68 / 5.35 | 10.31 / 15.11 | 1.79 / 3.67 | 2.69 / 4.34 |
| W8A8 Q/DQ | 353,871,616 | 3.66 / 5.33 | 10.02 / 14.58 | 2.90 / 5.14 | 3.27 / 5.38 |

Component sensitivity did not scale with the number of affected parameters. Projection-only INT4 touched 0.36% of weights and produced 1.16 MAE drift. Expert-only INT4 caused the largest latency increase of any isolated component, consistent with repeated weight reconstruction during denoising. The selective plan reduced weight size and drift relative to full INT4, while full INT8 stayed closest to the FP16 outputs. Demonstration errors come from four episodes of one task, with overlapping windows and unknown overlap with model pretraining.

The W8A8 experiment observed all 302 eligible linears on eight calibration chunks. Adding activation Q/DQ raised full-chunk drift from FP16 from 0.18 MAE for W8A16 to 2.90 for W8A8 Q/DQ. The extra launch and conversion work coincided with a rise from 1,231 to 1,742 ms per chunk. These results describe static max-abs calibration on one small reference set. Saturation rates and clipping thresholds remain open questions.

### Full-chunk error by dimension

The first five dimensions use the dataset's legacy angle grid. Gripper errors remain in its recorded scale. The CSV includes every variant and the first-action horizon as well.

| Joint | FP16 | W8A16 | W4A16 | Selective | W8A8 Q/DQ | Hold state |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Shoulder pan | 13.60 / 21.43 | 13.82 / 21.66 | 12.93 / 19.00 | 14.32 / 20.93 | 13.00 / 19.53 | 12.73 / 22.04 |
| Shoulder lift | 14.54 / 19.01 | 14.59 / 19.09 | 16.57 / 22.57 | 15.46 / 20.66 | 15.74 / 20.45 | 15.84 / 23.17 |
| Elbow flex | 8.11 / 11.56 | 8.15 / 11.62 | 9.10 / 13.41 | 8.61 / 12.47 | 8.61 / 12.28 | 9.30 / 13.63 |
| Wrist flex | 10.15 / 14.02 | 10.20 / 14.07 | 9.69 / 13.49 | 9.97 / 13.60 | 9.44 / 12.72 | 9.56 / 14.00 |
| Wrist roll | 5.73 / 7.90 | 5.75 / 7.92 | 6.43 / 8.62 | 5.97 / 8.16 | 5.84 / 7.84 | 5.64 / 8.57 |
| Gripper | 7.45 / 9.88 | 7.45 / 9.87 | 8.09 / 10.65 | 7.52 / 9.88 | 7.52 / 10.11 | 7.15 / 9.59 |

### Layer reconstruction from saved files

The CPU audit loaded the saved INT8 and INT4 archives and checked that each packed layer had the expected payload size and no dense duplicate. Relative L2 divides the norm of the reconstructed weight error by the norm of the FP16 weights. These values compare weight reconstruction within components. They do not measure the policy's response to a changed layer by themselves.

| Component | W8A16 relative L2 | W4A16 relative L2 |
| --- | ---: | ---: |
| Vision | 0.63% | 11.43% |
| Language | 0.62% | 11.21% |
| Expert | 0.57% | 10.23% |
| Projections | 0.44% | 7.95% |

## Installed backend compatibility

These tests ran on the same aarch64 Orin, compute capability 8.7, with CUDA 12.6 and the JetPack-provided TensorRT 10.3.0. The engine probes use an independent `32 × 128` input and a `64 × 128` weight matrix. Their kernel evidence applies to those graphs.

| Backend | Physical result | Scope |
| --- | --- | --- |
| PyTorch ARM QNNPACK | Dynamic INT8 linear executed. Its MAE vs FP32 was 0.00382, and the educational weight-only operation scored 0.00180 on the same small linear. | QNNPACK quantizes activations dynamically and uses a different weight scheme. This checks compatibility and numerical behavior on ARM CPU. |
| PyTorch CUDA `_int_mm` | M=32 produced INT32 accumulators exactly matching CPU integer multiplication. M=16 was rejected because the entry point requires M greater than 16. | Isolated native INT8 matrix multiply. The model has several different shapes and group-specific scales. |
| PyTorch CUDA `_weight_int4pack_mm` | Backend-specific INT4 packing and BF16 matmul ran and returned the expected zeros for a zero-weight case. | One private ATen entry point, one known-answer input. Its packing is separate from the educational representation. |
| TensorRT 10.3 INT8 | The engine built and executed through `trtexec`. The inspector lists INT8 activation and weight inputs to a GEMM tactic with integer accumulation. | Native INT8 for the isolated Q/DQ graph. |
| TensorRT 10.3 INT4 | The engine built and executed. The inspector lists an INT4 weight constant, a separate conversion operation, and an FP16 GEMM. | Packed low-bit storage with explicit conversion in this graph. |
| TorchAO and bitsandbytes | Both packages were absent from the installed Python environment. | Jetson ABI and model execution with these libraries remain unverified. |

The isolated probes establish available operations and shape limits. They do not establish full-policy native execution or acceleration. The measured W8A8 model uses FP16 GEMM with Q/DQ, and the W4A16 model uses its own byte layout and eager dequantization. [PyTorch dynamic quantization](https://docs.pytorch.org/docs/main/generated/torch.ao.quantization.quantize_dynamic.html), [TensorRT 10.3 developer guide](https://docs.nvidia.com/deeplearning/tensorrt/archives/tensorrt-1030/pdf/TensorRT-Developer-Guide.pdf)

## Verification and reproducibility

All ten measured conditions finished their 32 windows on the physical Jetson. The archived W4A16 smoke model reloaded and reproduced its four noise-matched outputs exactly. All 27 tests passed locally and on the Jetson. The checksummed evidence under `artifacts/phase3/` includes per-run `benchmark.json`, `trials.csv`, and `tegrastats.csv`, aggregate and per-dimension CSVs, per-layer reconstruction errors, and backend logs and layer inspection. The full `policy.pt` files remain on the Jetson. `MODEL_SHA256SUMS` and `MODEL_SIZES` identify those archives.

The benchmark uses one timed pass per variant. Temperature, clocks, sampling, and background activity can affect small differences. CUDA allocator peaks and board-wide RAM measure different scopes. The known NumPy ABI import warning persists in the existing PyTorch wheel, and the project uses the validated buffer path for image inputs. [Reproduction workflow](REMOTE_WORKFLOW.md#phase-3-post-training-quantization)
