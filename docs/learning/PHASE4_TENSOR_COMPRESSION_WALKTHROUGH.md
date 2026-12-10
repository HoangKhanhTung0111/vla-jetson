# Phase 4 low-rank and tensor-network walkthrough

## A dense linear layer

SmolVLA's linear layers apply a learned matrix to each token. Write the weight as `W[out, in]` and the input as `X[M, in]`. The output is `X @ W.T + bias` with shape `[M, out]`. The action expert often processes 50 tokens at a time. The vision encoder reuses the same matrix across many more image tokens. That difference matters when a layer becomes two GPU operations.

## What SVD keeps

The singular value decomposition writes `W = U @ diag(s) @ Vh`. Each singular value describes the strength of one rank-one direction. Keeping the largest `r` singular values gives the best rank-`r) approximation in Frobenius norm, which is the square root of the sum of the squared entries. The squared approximation error is the sum of the squares of the discarded singular values. Retained energy divides the sum of the kept squares by the sum of all squares.

In [the educational Jacobi implementation](../../scripts/educational_jacobi_svd.py), a rotation of two columns reduces their dot product. Repeated sweeps make all columns nearly orthogonal. Their lengths are the singular values, and the accumulated rotations give the right singular vectors. This implementation uses ordinary PyTorch tensor operations for small CPU examples. The measured policy uses PyTorch's reduced SVD in CPU FP32 to compute the spectrum of the weights after conversion to the Phase 3.5 FP16 runtime dtype. [PyTorch SVD reference](https://docs.pytorch.org/docs/2.8/generated/torch.linalg.svd.html)

The [factorized layer](../../vla_jetson/low_rank.py) splits `sqrt(s[:r])` across both factors. `down[r, in]` produces an intermediate `[M, r]` and `up[out, r]` produces `[M, out]`. The two calls execute back to back under the original FP16 autocast. Only the second uses the original bias. The runtime stores the factors and never constructs an `[out, in]` weight.

Ignoring the unchanged bias, the dense weight has `out × in` parameters and uses `2 × M × out × in` FLOPs when a multiply-add counts as two operations. The factored expression has `r × (out + in)` parameters and uses `2 × M × r × (out + in)` FLOPs. Its break-even rank is `out × in / (out + in)`. Phase 4 picks 25%, 50%, 75% and 90% of that rank and rounds down for alignment. These percentages describe a weight budget. The spectrum determines how much information each budget keeps.

For an expert gate with `M=50, in=720, out=2048`, half the break-even budget gives rank 264. The intermediate has `50 × 264` elements. The weight parameters fall from 1,474,560 to 730,752 and the theoretical GEMM cost drops from 147.46 to 73.08 million FLOPs. The hardware still has to launch both GEMMs and write and read the intermediate.

## Choosing where to compress

Most of the expert MLP spectrum is spread across many directions. Its median layer needs about 83% of the smaller matrix dimension to retain 95% of its Frobenius energy. The vision MLP population also needs a high rank on average, with sharper spectral decay in a few early layers. Norm and attention layers, the vision connector and the state/action projections stay dense. The selective plans rely only on the checkpoint spectrum, and the comparison checks their action error on identical SO-100 evaluation windows with the same initial noise. Demonstration error measures distance to the recorded actions. Drift measures distance to the prediction from the paired FP16 run.

## Tensor Train and Tensor Train Matrix

A Tensor Train writes a multidimensional tensor as a chain of cores `G_i[left_rank, mode, right_rank]`. The outer ranks are one. TT-SVD unfolds the left rank and next mode into a matrix, keeps some singular directions, and passes the remaining factor to the next split. A TT Matrix first splits the input and output dimensions into modes, interleaves the corresponding input/output axes, and uses one core `[left_rank, out_mode, in_mode, right_rank]` per pair.

For example, we can split an expert gate's 720 input features into `6 × 10 × 12` and its 2,048 output features into `8 × 16 × 16`. The [direct layer](../../vla_jetson/tensor_train.py) contracts one input mode and the adjacent rank at each stage. It carries a partial activation with the output modes already computed, the input modes remaining and the current rank. The intermediate can be large because it contains both unfinished inputs and produced outputs. The contraction also reshapes and reorders activations. The offline dense reconstruction checks test the result independently of the forward method. [TT decomposition](https://epubs.siam.org/doi/abs/10.1137/090752286), [Tensor Train matrices](https://arxiv.org/abs/1509.06569)

## Reproduce and debug

Use the [remote workflow](../REMOTE_WORKFLOW.md#phase-4-low-rank-and-tensor-network-compression). The spectra file lists singular values, selected ranks, expected weight error and runtime token counts for the theoretical FLOP comparison. The factor audit multiplies stored FP16 factors in FP32 on the CPU and compares the measured residual with the singular-value tail. Verify that `fp16-start` and `fp16-end` exactly replay the previous FP16 prediction arrays before interpreting drift. Use `variants.csv` alongside `per-dimension.csv` so the mixed-unit aggregate does not hide which motor or gripper dimension changed.

The standalone GEMM benchmark records CUDA events and synchronized host timing with fixed inputs. Its separate Nsight capture shows actual launches and the time inside launch APIs. A small CUDA-event span can coexist with a larger host cost, especially when a dense GEMM is already short. Board energy integrates the sampled input rail over the whole measured window. Inspect those samples if another workload or starting temperature might have changed. The [technical report](../PHASE4_TENSOR_COMPRESSION_REPORT.md) records the measured outcomes and the decision on TT integration.

The smallest-rank SVD plan cut the shape-based linear FLOP estimate by about half. It gave no measured end-to-end speed gain and increased offline action error. The one-layer follow-up kept error within the limits and saved less than a tenth of a percent of the archive. The tested TT-Matrix layouts were slower than the dense expert gate and lost much of its weight energy. These cases show how a parameter count, real kernel overhead and action predictions answer different questions.
