# Phase 4.5 activation-aware low-rank walkthrough

## Why inputs change which directions matter

Phase 4 kept the singular directions that account for the most weight energy. This minimizes the Frobenius error of the weight matrix at a fixed rank. A layer only sees the activations supplied by the preceding layers. If those inputs mostly vary along particular directions, a small weight change in those directions can move its outputs more than a larger change elsewhere.

For a layer with weight `W[out, in]` and input rows `X[tokens, in]`, write the difference between dense and compressed outputs as `X @ (W - W_hat).T`. Its mean squared Frobenius norm per input row is the squared norm of `(W - W_hat) @ L` when `L @ L.T = X.T @ X / tokens`. We use the uncentered second moment because the layer applies the weight to the full activation, including its mean. The original bias stays on the second FP16 linear.

The covariance can be rank-deficient when there are fewer sampled tokens than channels or when channels are correlated. Add `0.001 × mean(diag(C))` to the diagonal before Cholesky factorization. This gives every input direction some weight and adds a small weight-reconstruction penalty to the fitting objective. The rank-`r` fit truncates the SVD of `W @ L`, then solves a triangular system so the right factor includes `L⁻¹`. The two factors absorb all calibration transforms before FP16 casting. At inference, the layer applies the original two GEMMs from Phase 4.

ASVD rescales activation channels and uses layer sensitivity to choose ranks. SVD-LLM uses full whitening and describes a sequential parameter update. This project borrows the full second-moment objective and the idea of updating the inputs after earlier replacements. It refits factors by closed-form SVD with no gradient training. [ASVD paper](https://arxiv.org/html/2312.05821), [SVD-LLM paper](https://arxiv.org/html/2403.07378)

## Three roles for the dataset

| Role | Episodes | What the code uses |
| --- | --- | --- |
| Normalization | 3–9 | The fixed Phase 2.5 mean and standard deviation |
| Calibration | 11, 21, 31, 41 | Eight observations and matching initial action noise for input moments and sequential refits |
| Validation | 12, 22, 32, 42 | Four sentinel observations for sensitivity and 32 windows for full model selection |
| Final evaluation | 18, 28, 38, 48 | A separate set of 32 windows scored after the validation receipt is frozen |

Previous evaluation episodes 0–2, 10, 20, 30 and 40 are also excluded. The fit reads activation rows only. The validation pass compares the predicted actions with a dense FP16 replay and the recorded actions. The held-out pass uses fresh episodes with the same model, preprocessing, warm-up policy and initial-noise protocol. This split controls the selection procedure. It does not establish whether the pretrained checkpoint saw these demonstrations during pretraining.

## From error estimates to ranks

The fit gathers up to 128 evenly spaced token rows per linear call, with a deterministic offset as calls repeat. It keeps an FP32 sum of outer products and a row count. It fits four aligned ranks per layer. It estimates each rank's normalized local output error in the regularized calibration norm. The low-rank target and the hardware-screened plan give vanilla SVD and weighted SVD the identical list of layers and ranks.

One rank-75 sentinel per projection class runs alone on four validation observations. Paired action drift adjusts the weight of that class in the rank search. This estimates single-layer sensitivity for the sampled sentinel. Other layers inherit that class weight, and individual errors may interact when many layers are replaced. The sequential experiment checks interaction by recomputing the second moments after each earlier component has been compressed. It keeps the ranks and fitting data fixed.

The optimizer can leave a layer dense. A dynamic program keeps the lowest estimated error and latency cost for each 50,000-parameter savings bucket. The 10% plan allows a measured per-layer latency penalty. The hardware screen uses only shapes whose measured factorized CUDA-event median is at most the dense median. Both rules weight estimates by the first calibration chunk's actual number of linear calls.

## Reading the measurements

A matrix with rank `r` creates an `M × r` intermediate. With FP16, one write and one read account for at least `4Mr` logical bytes. Physical traffic depends on caches and kernel scheduling. Read the Nsight launch counts and launch API times alongside CUDA-event timing and the full policy measurements. The isolated probes use representative shapes and synthetic values, so summing them estimates a change in the affected linears.

The benchmark uses a maximum paired drift MAE of 2.73 and a maximum demonstration RMSE of 105% of the dense control on each split. The report's Pareto calculations minimize archive size, mean latency, peak CUDA allocation, demonstration RMSE and paired drift. Quality is checked before promoting a compressed path. [Technical report](../PHASE4_5_ACTIVATION_AWARE_REPORT.md), [remote workflow](../REMOTE_WORKFLOW.md#phase-45-activation-aware-rank-selection)

When reproducing the experiment, check `fit.json` for the calibration windows, sampled row counts and layer residuals. Use `sensitivity.json`, `hardware.json`, and `plans.json` to explain each rank decision. The three receipts bind the chosen ranks to the fit, the validation sentinel results and the on-device shape probes. `freeze.json` records which full validation result is allowed on the held-out split. Each run's `benchmark.json` preserves noise hashes, raw actions, telemetry summaries and the archive receipt.
