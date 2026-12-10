# Phase 4.5 activation-aware low rank on Jetson Orin NX

## Design

We compared weight-only SVD with a regularized full-covariance method inspired by SVD-LLM on the same checkpoint and matched ranks. ASVD's diagonal channel scaling and per-layer sensitivity search give a lower-cost way to use activations. Full second moments also account for correlations between input channels. They fit on the existing Orin for the 120 eligible MLP layers, so the experiment used full covariance and borrowed the idea of sensitivity-guided ranks from ASVD. The adaptation uses SmolVLA's joint-space evaluation and closed-form component refits. [ASVD](https://arxiv.org/html/2312.05821), [SVD-LLM](https://arxiv.org/html/2403.07378)

Four rank budgets were 25%, 50%, 75% and 90% of the parameter break-even rank, rounded down to a multiple of eight for the tested model. The weighted SVD minimizes the error of the product with the regularized Cholesky factor. Both methods store two FP16 factors per replaced layer. The experiment kept attention, embeddings, normalization, the vision connector, and state and action projections dense. This restricted scope reduces changes to shapes and leaves the direct policy projections unchanged.

The calibration fit collected eight input windows on episodes 11, 21, 31 and 41. It sampled at most 128 token rows per call and used deterministic noise across repeated comparisons. The vanilla and weighted residuals are measured in the same regularized activation norm before FP16 casting. The model-level quality check runs the actual FP16 cast factors. The sequential variant used the same target ranks, fit vision first and recalibrated language through compressed vision. The selected ranks kept the expert dense. This was a component-level recalibration with closed-form SVD.

## Split and promotion rule

The pinned references are the base checkpoint `d9f33c94a60fb382c90dea2164c96845bd955e28` and the SO-100 dataset revision `87169e502b742f989b96c952bff7af55e248d467`. Normalization still uses episodes 3–9. The validation episodes are 12, 22, 32 and 42. The held-out episodes are 18, 28, 38 and 48. The loader checks each episode's Parquet and both video hashes. All reference, calibration, validation, held-out and earlier evaluation episode IDs are disjoint. [Pinned checkpoint](https://huggingface.co/lerobot/smolvla_base/tree/d9f33c94a60fb382c90dea2164c96845bd955e28), [SO-100 protocol and physical units](PHASE3_5_HARDWARE_REPORT.md#evaluation-audit-and-libero-feasibility)

Full runs on each split use the same 32 windows, four warm-ups, FP16 autocast, batch size one, ten denoising steps and 100 ms telemetry. For every comparison the checker matches episode, row, state, target and initial-noise hash. CUDA-synchronized policy latency and end-to-end preprocessing/model/postprocessing latency are recorded separately. Energy is the integral of the sampled board input rail per completed chunk. The FLOP count covers audited linears in the first calibration chunk. The profiler's intermediate byte count is a logical lower bound for an FP16 write and read, with no estimate of physical memory bus traffic.

The candidate set was fixed at two independently fitted plans with matched vanilla controls and one sequential refit. The archive target is at least 10% smaller, demonstration RMSE at most 105% of FP16, paired drift MAE at most 2.73, and mean policy latency at most the average of the bracketing FP16 runs. Existing quality ceilings were retained. If no weighted candidate meets all targets, the promotion rule considers quality-passing candidates by archive reduction, then latency. If none pass quality, it freezes the closest weighted result for negative confirmation. The final evaluation runs only the frozen candidate, its equal-rank vanilla control, and the two FP16 controls. There is no search after opening the held-out split.

## Rank allocation and kernel profiling

The two-phase search first measured one mid-depth sentinel per projection class at the 75%-of-break-even rank on four validation windows. Its paired drift MAE ranged from 0.050–0.079 for the sampled expert layers, 0.298–0.305 for vision, and 0.331–0.430 for language. Each class's relative sensitivity weight was clipped to [0.25, 4]. These are single-layer effects. The joint plan scored each rank by the weighted squared local residual plus a penalty for measured slowdown. The estimated latency penalty uses first-chunk layer call counts. The hardware-only plan excluded every local option whose CUDA-event median was slower than dense.

| Plan | Replaced linears | Parameters removed | Median local residual, vanilla / weighted | Estimated time in affected linears, dense / factored |
| --- | ---: | ---: | ---: | ---: |
| 10% target | 40 (11 vision, 29 language) | 46.85M | 0.425 / 0.054 | 18.87 / 12.82 ms |
| Hardware-only | 11 (vision) | 9.46M | 0.210 / 0.051 | 15.19 / 7.70 ms |

Both plans held the inner denoising expert dense. The isolated language and expert probes ran slower at all four ranks. Several ranks won on the two larger vision MLP operations. The 10% plan accepted slower language linears to increase savings while selecting faster vision linears. These sums are a ranking feature, based on isolated CUDA-event medians and actual layer calls. Full-policy latency was measured separately.

| Representative GEMM (M, K, N) | Example rank | Dense / factorized event median (µs) | Minimum intermediate write + read |
| --- | ---: | ---: | ---: |
| Vision up 1024, 768, 3072 | 152 | 772.3 / 218.7 | 622,592 B |
| Vision down 1024, 3072, 768 | 304 | 546.6 / 269.1 | 1,245,184 B |
| Language up 177, 960, 2560 | 344 | 127.3 / 177.2 | 243,552 B |
| Expert gate 50, 720, 2048 | 264 | 99.9 / 173.2 | 52,800 B |

Nsight Systems captured four calls per NVTX range after separate eight-warm-up, 30-sample timings. For the language up projection at rank 344, the raw trace shows four dense and eight factor kernels. Summed GPU kernel time fell from 428 to 321 µs. Summed host launch API time rose from 76 to 146 µs and between-kernel stream gaps grew from 5 to 364 µs. For the larger vision up projection at rank 152, the factor path still reduced summed GPU kernel time from 2,570 to 1,603 µs despite doubling the launches. The trace establishes that smaller GEMMs can trade compute for launch and intermediate-handling costs. Per-operator attribution of the gaps remains unresolved.

## Sequential approximation

On the calibration windows, cumulative paired drift MAE reached 1.03 after the 11 vision replacements and 1.33 after the 29 language replacements. The second stage changed the previous stage's output by 1.56 MAE. The cumulative 1.33 is smaller than the sum of the stepwise magnitudes because error across the stages can cancel.

On validation at fixed layers and ranks, sequential refitting reduced drift MAE from 3.80 to 3.35 and reduced demonstration RMSE from 17.83 to 17.72. It remained above the 2.73 drift limit, and mean latency rose from 827.93 to 832.78 ms. The sequential variant was excluded from final evaluation under the frozen rule.

## Validation results

The observed FP16 demonstration RMSE was 17.14, so the 5% RMSE ceiling was 18.00. Holding the current state scored 17.82 RMSE. The bracketing FP16 means were 813.08 and 827.06 ms. Parameter and FLOP totals, allocator reservations, board telemetry, and per-dimension errors are in the raw comparison files.

| Plan | Archive (MB) | Policy mean / p95 (ms) | Peak CUDA allocated (GiB) | Demo MAE / RMSE | FP16 drift MAE / RMSE | Meets both quality limits |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| FP16 start | 900.32 | 813.08 / 821.64 | 0.90 | 11.13 / 17.14 | 0 / 0 | Yes |
| Vanilla, 10% plan | 806.64 | 826.28 / 831.87 | 0.81 | 14.07 / 20.69 | 10.50 / 16.91 | No |
| Weighted, 10% plan | 806.64 | 827.93 / 835.16 | 0.81 | 12.36 / 17.83 | 3.80 / 6.13 | No |
| Sequential, 10% plan | 806.64 | 832.78 / 840.75 | 0.81 | 12.11 / 17.72 | 3.35 / 5.71 | No |
| Vanilla, hardware-only | 881.41 | 807.27 / 814.65 | 0.88 | 11.46 / 18.28 | 7.62 / 13.61 | No |
| Weighted, hardware-only | 881.41 | 813.48 / 832.64 | 0.88 | 11.29 / 17.35 | 1.42 / 2.73 | Yes |
| FP16 end | 900.32 | 827.06 / 836.48 | 0.90 | 11.13 / 17.14 | 0 / 0 | Yes |

The target plan removed 10.41% of the archive and reduced estimated linear FLOPs from 510.58 to 458.61 GFLOPs. Activation weighting reduced drift at equal parameter count and similar mean latency, and it still exceeded the fixed drift limit. The 11-layer weighted plan cut archive size by 2.10% and reached both validation quality limits. Its latency sat inside the FP16 control range. The frozen selection therefore recorded a quality-only outcome and carried that plan and its equal-rank vanilla control forward.

## Held-out results

The 11-layer weighted plan kept both quality limits on held-out episodes. It reduced the archive by **2.10%** and used **0.883 GiB** of peak live CUDA allocation versus **0.898 GiB** for FP16. Its **815.92 ms** mean was within the **813.28–817.26 ms** control range and 0.65 ms above the bracket midpoint. This measurement supports near-FP16 latency at about 2% savings. The 10% goal remained unmet under the fixed quality limits.

| Plan | Archive (MB) | Policy mean / p95 (ms) | CUDA allocated / reserved (GiB) | Demo MAE / RMSE | FP16 drift MAE / RMSE |
| --- | ---: | ---: | ---: | ---: | ---: |
| FP16 start | 900.32 | 813.28 / 820.58 | 0.898 / 0.936 | 11.66 / 17.69 | 0 / 0 |
| Weighted, hardware-only | 881.41 | 815.92 / 822.43 | 0.883 / 0.922 | 11.50 / 17.44 | 1.21 / 2.04 |
| Vanilla, hardware-only | 881.41 | 818.77 / 826.92 | 0.883 / 0.922 | 10.73 / 16.42 | 7.05 / 12.76 |
| FP16 end | 900.32 | 817.26 / 829.53 | 0.898 / 0.936 | 11.66 / 17.69 | 0 / 0 |

The held-out RMSE ceiling was 18.58, and the drift ceiling remained 2.73 MAE. Holding position scored 17.50 RMSE. Vanilla produced lower demonstration error on these windows and failed the paired drift gate. Demonstration error measures agreement with the recorded trajectory, while drift measures how much the approximation moves the dense policy under identical observations and noise.

The weighted run reached **1.226 chunks/s**. Sampled RAM peaked at 5,056 MiB. Mean board input was 13.09 W, peak GPU temperature was 60.56°C, and energy was estimated at 10.78 J/chunk. The FP16 controls estimated 10.76–10.82 J/chunk. Both methods at the 11-layer budget had 440.59M model parameters and 471.85 estimated linear GFLOPs on the calibration anchor, compared with 450.05M and 510.58 GFLOPs for FP16.

The quality-filtered frontier on both splits contains FP16 and the 11-layer weighted candidate. The full frontier treats archive bytes, mean policy latency, peak allocated CUDA memory, demonstration RMSE and paired drift as separate minimization objectives. The plot uses split-specific scales and the mean of the two FP16 latency controls. [Measured Pareto frontiers](figures/phase45-pareto.svg)

## Project direction

Prioritize closed-loop FP16 robotics evaluation first, followed by targeted TensorRT measurements of the full vision and denoising execution graphs. Closed-loop evaluation can establish whether the measured action agreement predicts task completion. Whole-graph timing can show whether a backend reduces launch and intermediate overhead in context. The 10% low-rank plans exceeded the fixed drift limit before quantization, and the quality-preserving candidate saves only about 2% on disk. Keep hybrid compression deferred.

Four recorded episodes per split and a single timing sweep bound the conclusions. The row samples and regularization were chosen once. Each projection class has one end-to-end sensitivity sentinel, so the rank allocation estimates how losses combine. The study measures open-loop action agreement and board performance for this workload.

## Verification and artifacts

The 120 pairs of CPU decompositions took 121.8 seconds after activation collection. The fit log retained the Jetson Torch wheel's NumPy ABI warning and NvMap allocation notices. All intended configurations returned finite predictions and completed their recorded measurements. The existing environment passed `pip check` and all **43 tests** on the Jetson. Windows passed the 42 portable tests and skipped the Orin-specific CUDA test.

The ignored `artifacts/phase45/` directory holds the split/hash receipts, factor and rank manifests, frozen decision, benchmark and per-joint CSVs, telemetry, Nsight capture and logs. Local verification checked **75 evidence files**, **11 archive receipts**, and **352 matched finite action chunks**. It independently replayed the rank allocation, freeze decision, trace analysis and board-energy integration. The Jetson timestamps confirmed all final runs started after the receipt was written. The 95 Phase 4 and 107 Phase 3.5 evidence hashes still matched. [Reproduction workflow](REMOTE_WORKFLOW.md#phase-45-activation-aware-rank-selection)
