# Phase 4 low-rank and tensor-network compression on Jetson Orin NX

## Checkpoint spectra and model changes

The board used the existing aarch64 Jetson Linux 36.4.7 environment with Python 3.10, Torch 2.8.0, CUDA 12.6 and MAXN mode 0. The CPU preparation computed 302 full reduced spectra in **85.6 seconds** with four Torch threads. It cast the pinned checkpoint weights to the FP16 runtime dtype before promoting to FP32 for SVD. The cache holds nested factors for 120 MLP linears. Runtime inference consumes two FP16 linear operations and the smaller activation between them. Only offline tests and numerical checks reconstruct weights.

| Component | Linear spectra | MLP spectra | Median rank for 95% energy, all / MLP (% of full rank) | MLP retained energy at 25 / 50 / 75 / 90% of break-even budget |
| --- | ---: | ---: | ---: | ---: |
| Vision | 73 | 24 | 57.7 / 81.5% | 44.4 / 68.1 / 83.9 / 90.9% |
| Language | 112 | 48 | 76.8 / 79.2% | 40.4 / 65.1 / 81.7 / 88.5% |
| Action expert | 112 | 48 | 79.4 / 82.6% | 35.7 / 61.5 / 78.6 / 86.4% |

The remaining five spectra are policy projections. The broad vision population includes 49 non-MLP linears and has a lower median normalized rank than vision MLPs alone. Within the latter, energy decays unevenly. The three layers that retain at least 95% energy within the 90% budget are the first vision block's two MLP linears and the second block's input linear. The eight lowest-residual layers all come from five vision blocks. Their retained energy at that budget ranges from 92.0% to 98.3%. The median expert MLP retains just 86.4% even at the 90% budget. This high residual motivates separate component sweeps and limits what a weight-only rank rule can guarantee about action quality.

The four broad plans apply the same budget fraction to every MLP in vision, language and expert. The three component plans use the 75% budget for one component at a time. The `energy-95` plan uses the smallest rank that retains at least 95% energy under the 90%-of-break-even ceiling. The `selective-8` plan uses the eight lowest checkpoint weight residuals at that ceiling. These layer and rank choices use no activation fitting or demonstration labels. Attention, embeddings, the multimodal connector, and state and action projections remain dense. [Walkthrough](learning/PHASE4_TENSOR_COMPRESSION_WALKTHROUGH.md)

## Matched evaluation and accounting

The experiment reuses SmolVLA base and the pinned SO-100 pick/place recording and normalization receipt from Phase 3.5. Each case uses batch size one, 10 flow steps, four warm-ups and the same 32 action chunks from episodes 10, 20, 30 and 40. The comparison checks the exact targets, states, frames, and initial-noise hashes. It also checks the software versions, power mode and matching checkpoint and dataset revisions. The FP16 controls bracket the sweep. [Exact dataset and action contract](PHASE3_5_HARDWARE_REPORT.md#evaluation-audit-and-libero-feasibility)

The FLOP count includes the multiply-adds from audited linear modules that execute on the first matched chunk, episode 10 frame 34. Each multiply-add counts as two operations. Attention matmuls, normalization, bias, convolutions, data handling and other work are outside this count. Parameters include model biases and all layers that remain dense. Archive size is measured from the full serialized state. Policy latency covers the CUDA-synchronized model call. Pipeline latency additionally covers preprocessing and postprocessing through the CPU action array. Dataset decoding and initial-noise creation are outside those per-chunk timers. CUDA allocation and reservation come from the Torch allocator, while system RAM and temperature come from `tegrastats` at 100 ms. Input power is the mean sampled `VDD_IN`. Joules per chunk integrate that rail over the measured window and include the board's host work.

The offline error compares denormalized actions with demonstrations. The paired drift compares predictions with the Phase 3.5 FP16 replay. Holding the current state yields 10.04 MAE and 16.17 RMSE on these same targets. Aggregates combine the five motor degree channels and the gripper's native scale. Per-dimension results are in the raw CSV. We use the prior phase's thresholds of drift MAE at most 2.73 and demonstration RMSE within 5% of FP16 for the quality-filtered Pareto comparison. These are offline guardrails over four recordings.

One FP16 control started before the standalone `tensor_train.py` prototype was copied to the board. The comparison verifies the hashes of every other policy package file across the whole sweep. SVD inference does not import the TT prototype.

## Measured SVD policy results

Both FP16 controls exactly reproduced the Phase 3.5 action predictions. Their means were 849.17 and 831.38 ms. Both anchor the latency comparison because the board ran the variants once each. The eight-layer archive reload also exactly reproduced all 32 original predictions.

| Plan | Params (M) | Archive (MB) | Eligible linear GFLOPs | Policy mean / p95 (ms) | Chunks/s | Demo MAE / RMSE | FP16 drift MAE / RMSE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| FP16 start | 450.05 | 900.32 | 510.58 | 849.17 / 856.99 | 1.18 | 9.93 / 14.78 | 0 / 0 |
| Rank 25% | 264.08 | 528.44 | 250.54 | 850.79 / 854.43 | 1.18 | 18.93 / 25.70 | 15.59 / 21.75 |
| Rank 50% | 325.89 | 652.07 | 336.52 | 845.07 / 863.58 | 1.18 | 18.87 / 26.34 | 15.47 / 21.98 |
| Rank 75% | 386.65 | 773.58 | 421.43 | 865.56 / 880.78 | 1.16 | 14.61 / 21.97 | 10.98 / 16.05 |
| Rank 90% | 423.69 | 847.67 | 474.52 | 860.03 / 886.54 | 1.16 | 12.00 / 18.91 | 7.97 / 12.03 |
| Vision 75% | 435.45 | 871.13 | 450.78 | 822.74 / 840.09 | 1.22 | 11.18 / 17.31 | 7.68 / 13.36 |
| Language 75% | 419.94 | 840.13 | 499.92 | 824.21 / 831.08 | 1.21 | 11.18 / 16.87 | 4.64 / 7.40 |
| Expert 75% | 431.35 | 862.95 | 491.88 | 854.90 / 871.05 | 1.17 | 13.69 / 20.23 | 6.93 / 10.58 |
| Energy 95%, three layers | 448.44 | 897.11 | 504.01 | 816.55 / 829.59 | 1.22 | 10.28 / 15.65 | 1.09 / 2.30 |
| Lowest residuals, eight layers | 448.13 | 896.49 | 502.72 | 821.50 / 831.28 | 1.22 | 10.34 / 15.85 | 2.80 / 4.75 |
| FP16 end | 450.05 | 900.32 | 510.58 | 831.38 / 838.71 | 1.20 | 9.93 / 14.78 | 0 / 0 |
| Eight layers, reload | 448.13 | 896.49 | 502.72 | 817.03 / 824.85 | 1.22 | 10.34 / 15.85 | 2.80 / 4.75 |
| Lowest residual, one layer | 449.81 | 899.84 | 509.60 | 852.31 / 864.05 | 1.17 | 9.96 / 14.74 | 0.36 / 0.68 |

| Plan | CUDA peak allocated / reserved (GiB) | Sampled RAM peak (MiB) | Mean board power (W) | Peak GPU temp (°C) | Estimated J/chunk |
| --- | ---: | ---: | ---: | ---: | ---: |
| FP16 start | 0.90 / 0.94 | 5423 | 12.96 | 60.25 | 11.10 |
| Rank 25% | 0.55 / 1.01 | 5313 | 11.98 | 59.69 | 10.28 |
| Rank 50% | 0.67 / 1.16 | 5222 | 12.55 | 60.22 | 10.70 |
| Rank 75% | 0.78 / 1.37 | 5308 | 12.84 | 60.31 | 11.21 |
| Rank 90% | 0.85 / 1.33 | 5233 | 12.97 | 60.50 | 11.25 |
| Vision 75% | 0.87 / 0.97 | 5228 | 13.03 | 60.41 | 10.82 |
| Language 75% | 0.84 / 1.06 | 5253 | 13.08 | 60.97 | 10.88 |
| Expert 75% | 0.86 / 0.98 | 5178 | 12.95 | 60.38 | 11.16 |
| Energy 95%, three layers | 0.89 / 0.94 | 5191 | 13.16 | 60.88 | 10.85 |
| Lowest residuals, eight layers | 0.89 / 0.94 | 5189 | 13.13 | 60.59 | 10.89 |
| FP16 end | 0.90 / 0.94 | 5186 | 13.07 | 60.59 | 10.97 |
| Eight layers, reload | 0.89 / 0.94 | 5185 | 13.15 | 60.91 | 10.85 |
| Lowest residual, one layer | 0.90 / 0.93 | 5020 | 12.93 | 60.03 | 11.12 |

The lowest-rank plan reduced the archive by 41.3%, counted linear FLOPs by 50.9%, and peak live CUDA allocation by about 39%. It ran 1.6 ms slower than the first FP16 control and 19.4 ms slower than the last. Its ground-truth RMSE rose from 14.78 to 25.70. Larger budgets improved the observed drift, but even the 90% budget across all MLPs fell outside both quality limits. Every isolated 75% component plan also exceeded the limits. The three-layer energy rule had modest drift and exceeded the demonstration RMSE ceiling of 15.52. The eight-layer rule exceeded both ceilings.

The three-layer plan's drift was concentrated in shoulder pan and lift, at 2.04° and 2.09° MAE, while wrist roll drifted 0.28°. The broad 25% plan moved shoulder pan by 34.26° MAE. These per-axis results help explain why a small checkpoint residual is insufficient for choosing a policy variant.

After the main sweep, the one-layer follow-up used rank 552 on the first vision MLP's input linear. That layer retained 98.34% of its weight energy. The run passed both error ceilings, reduced total archive size by **0.053%** and ran **20.9 ms slower** than the final FP16 control. The Pareto chart uses the mean of the two bracketing FP16 runs as its reference point. The one-layer result was collected separately using the same windows and settings. It is exploratory evidence from the reused offline set. No tested configuration combined material archive compression, lower end-to-end latency and quality within both limits.

[Rank versus quality plot](figures/phase4-rank-quality.svg) · [Storage versus latency Pareto plot](figures/phase4-compression-latency.svg)

## Observed GEMM shapes and launch cost

The microbenchmark took the two largest shapes per component ranked by calls × M × K × N in the Phase 3.5 trace. The numbers below are CUDA-event medians in microseconds, with eight warm-ups and 30 samples per implementation. Factors have synthetic FP16 values and shape-specific ranks. The oracle compares two FP16 matmuls with a single FP32 application of the product of those factors.

| Component | M, K, N | Dense | Rank 25% | Rank 50% | Rank 75% | Rank 90% |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Vision | 1024, 768, 768 | 112.6 | 174.3 | 172.5 | 172.3 | 184.7 |
| Vision | 1024, 768, 3072 | 460.3 | 218.7 | 261.2 | 383.1 | 677.1 |
| Language | 177, 960, 2560 | 128.4 | 175.8 | 172.6 | 187.2 | 194.1 |
| Language | 177, 2560, 960 | 126.4 | 167.5 | 166.1 | 193.5 | 190.6 |
| Expert | 50, 720, 2048 | 94.3 | 165.8 | 166.6 | 170.7 | 169.6 |
| Expert | 50, 2048, 720 | 93.6 | 181.3 | 166.5 | 165.9 | 167.1 |

The larger vision MLP shape at rank 152 was 2.10× faster by CUDA events and used 75.3% fewer multiply-add FLOPs. The smaller vision shape and every observed language and expert shape ran slower at all tested ranks. Nsight Systems marked four calls in each separately captured range. The expert gate at rank 128 launched eight GEMM kernels versus four for dense. Summed GPU kernel execution fell from 116.3 to 89.2 µs, while summed host launch API time rose from 74.7 to 150.1 µs. Synchronized host time also rose, from 124 to 196 µs per call. This supports dispatch overhead and the additional activation transfer as costs to investigate. The reported timings establish the extra launches and the net cost. They do not isolate physical DRAM traffic or account for all time between launches.

## Tensor Train feasibility on the real expert gate

The toy TT-Matrix used 128 core parameters for a 64 × 64 map and matched an offline oracle within 0.0022 absolute output error at FP16. On the real 2048 × 720 gate, both three-core layouts used direct activation contractions. At rank cap 32 the smaller error was 92.3% relative weight Frobenius error and 92.3% relative output error on the fixed synthetic activations. The FP16 dense gate cost 96.1 µs. The TT variants took 568.9–956.5 µs. The rank-32 front-to-back layout kept 171,520 of 1,474,560 weight parameters, but its theoretical contraction cost grew from 147.46 MFLOPs dense to 1.67 GFLOPs and its largest contraction output had 2.46 million elements. An SVD under the same weight budget had 90.0% weight error and ran in 180.4 µs. Changing the order of the modes gave a similar trade-off.

The TT implementation passed the direct-contraction numerical checks, including the real weight. Its poor weight and output approximation and its slower measured contraction kept it at the prototype stage. The results apply to these mode layouts and this ordinary Torch contraction. [TT-SVD](https://epubs.siam.org/doi/abs/10.1137/090752286), [TT-Matrix formulation](https://arxiv.org/abs/1509.06569)

## Verification and raw artifacts

The Jetson passed all 37 unit tests, and its pinned environment passed `pip check`. Windows passed the 36 portable tests and skipped the existing Orin CUDA test. The offline factor audit checked 24 reconstructions from six layers. The largest difference between the theoretical relative Frobenius error and the error from the stored FP16 factors was **0.000110**.

The ignored `artifacts/phase4/` directory holds the original spectra and factor receipts, comparison JSON and CSV, per-action-dimension errors, all measured chunks and tegrastats samples, Nsight traces and launch summaries, the TT probe, and logs. The model archives and factor files are available on the Jetson. Verification reconciled 13 archive receipts, 416 finite `50 × 6` action arrays, independently recomputed the rail energy and Nsight launch summaries, and checked the hashes of all 95 copied evidence files. All 107 evidence hashes in the previous Phase 3.5 bundle also matched. [Reproduction workflow](REMOTE_WORKFLOW.md#phase-4-low-rank-and-tensor-network-compression)
