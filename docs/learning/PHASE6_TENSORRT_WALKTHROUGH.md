# Phase 6 TensorRT walkthrough

## What stays matched

Phase 6 uses the LIBERO Panda checkpoint from Phase 5. Its two camera views, eight state features, seven controller outputs and 50-action chunks stay on that track. The PyTorch FP16 control runs the same checkpoint on the same Jetson as TensorRT. The short validation benchmark feeds both paths byte-identical observations and initial action noise. The closed-loop benchmark advances MuJoCo with each path's actual predictions, so subsequent observations can diverge. [Phase 5 checkpoint and simulator contract](../PHASE5_LIBERO_REPORT.md)

## Where the model splits

```mermaid
flowchart LR
    Images["Two 512 × 512 model inputs"] --> Vision["Vision engine, one view per call"]
    Vision --> Prefix["177-token prefix and attention mask"]
    Prompt["48 prompt slots + 1 state token"] --> Prefix
    Prefix --> Cache["32 layers of key/value tensors"]
    Cache --> Expert["One expert engine, reused for each Euler update"]
    Noise["Initial latent [1, 50, 32]"] --> Expert
    Expert --> Actions["Denormalized actions [1, 50, 7]"]
```

LeRobot resizes the image before engine entry. The vision engine runs the encoder and the connector that reshapes and projects patch tokens. Each image produces 64 embeddings with width 960. Two images, up to 48 language tokens and one projected robot state produce the static 177-token prefix. Padding keeps the engine shape fixed and the attention mask excludes unused prompt slots. The prefix outputs separate key and value tensors of shape `[1, 177, 5, 64]` for each layer.

The action expert receives a `[1, 50, 32]` latent, the positional embedding for the current flow time, the attention geometry and the prefix cache. It returns one velocity tensor. The host multiplies the velocity by the step size and updates the latent. Ten calls reuse the same engine and cache. This keeps the ONNX export from expanding ten copies of the expert weights and lets the five-step experiment reuse the same plan. Token lookup and the state projection stay in PyTorch. The expert graph includes action input, time MLP and output projections. [LeRobot flow implementation](https://github.com/huggingface/lerobot/blob/v0.4.4/src/lerobot/policies/smolvla/modeling_smolvla.py), [PyTorch 2.8 ONNX exporter](https://docs.pytorch.org/docs/2.8/onnx.html)

TensorRT 10.3 rejected the vision graph's FP16 `Range`. For the fixed 512 × 512 image profile all patches are valid. The exporter records the original positional IDs and uses those as constants while tracing. It checks that the specialized and original vision output agree exactly on the export observation.

## Where INT8 enters

Each chosen linear layer gets a scale per output channel for its weights and one scale for its input activations. For each output row, the weight scale is the maximum absolute weight divided by 127. For each input activation tensor, its scale is the maximum absolute calibration activation divided by 127. A value divided by its scale is rounded and clipped to the signed INT8 code range. The graph stores the weight codes as INT8. It places ONNX `QuantizeLinear` and `DequantizeLinear` around the activation and `DequantizeLinear` on the weights. The transposed ONNX MatMul weight has its output channels on axis 1. TensorRT can fuse the surrounding nodes into a native integer GEMM. [TensorRT explicit quantization](https://docs.nvidia.com/deeplearning/tensorrt/10.x.x/inference-library/work-quantized-types.html)

The selective plan offers the expert MLP linears for INT8. The maximum-coverage plan also offers supported vision, prefix and expert attention projections. Interface projections, normalization, attention score calculations and the Euler update stay floating point. Check an engine's input types and tactic name to identify a native INT8 layer, then check the actual CUDA trace. The ONNX graph by itself only shows the requested quantization.

The calibration replay uses live PyTorch FP16 trajectories from three separate tasks. Validation observations come from two other tasks. Configuration selection uses validation action drift and synchronized timing. Final episodes use task 0 in the object and spatial suites with independent initialization and seeds. An action drift metric compares predictions for identical inputs. A task-success flag comes from MuJoCo and LIBERO after executing the actions.

## Measuring the complete loop

The checkpoint's action execution horizon is one. Phase 5 therefore sends a fresh observation after every action. Phase 6 can execute four or ten actions from the latest predicted chunk and sends a new observation when that subset is exhausted. It still checks the success predicate after every physics step. A larger horizon saves inference calls and leaves the robot open-loop for longer. The benchmark records the selected row of the chunk for every executed action.

The model timer synchronizes CUDA before and after the policy call. The Jetson service timer includes network traffic, simulator gaps and the necessary model calls. Use that board clock for remote episode elapsed time. WSL timestamps stay in the raw logs with the clock caveat found in Phase 5. Jetson `VDD_IN` integration measures the whole board throughout the service window. Torch's allocator counters cover Torch buffers. The service manifest separately records engine plan and context sizes, and sampled system RAM helps capture both runtimes.

CUDA Graph capture keeps fixed CUDA buffer addresses and replays the captured model launches on new input values. Full-policy capture failed because the image and prefix code issued operations that cannot run inside capture on this stack. Keeping that work eager and copying the fresh cache, latent and masks into fixed device buffers let the ten-step expert graph replay with the same actions as eager TensorRT FP16 on all 12 validation inputs. Reducing ten denoising steps to five changes the numerical integration itself and needs its own action drift check. [TensorRT performance and CUDA graphs](https://docs.nvidia.com/deeplearning/tensorrt/10.x.x/performance/optimization.html)

## Reproduce and debug

Run the FP16 build and validation before generating the Q/DQ variants. If parsing fails, use the component and node name from the build receipt. If a requested layer stays in floating point, the operator may have fallen back or TensorRT may have fused it into a tactic without an auditable name. Use the native counts and trace report to tell what can be verified. For closed-loop debugging, inspect the initial observation digest and `chunk_start` and `chunk_action_index` fields before comparing success or wall time. [Remote workflow](../REMOTE_WORKFLOW.md#phase-6-tensorrt-libero), [Technical report](../PHASE6_TENSORRT_REPORT.md)
