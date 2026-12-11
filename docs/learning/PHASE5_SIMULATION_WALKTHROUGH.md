# Phase 5 closed-loop simulation walkthrough

## A separate Panda policy

The Phase 5 track uses `HuggingFaceVLA/smolvla_libero` at revision `6721902bc4d61e50a3bfdb11dfb4cb626f05d102`. This checkpoint declares two RGB inputs of shape `[3, 256, 256]`, an eight-feature state and a seven-feature action. LeRobot's LIBERO processor turns Panda end-effector position, orientation and gripper joint positions into that state. The policy uses its saved state and action statistics. The earlier SO-100 track uses a different checkpoint and a different state and action convention. [LIBERO checkpoint configuration](https://huggingface.co/HuggingFaceVLA/smolvla_libero/blob/6721902bc4d61e50a3bfdb11dfb4cb626f05d102/config.json), [LeRobot environment processor](https://github.com/huggingface/lerobot/blob/v0.4.4/src/lerobot/processor/env_processor.py)

Panda state contains position `xyz`, quaternion converted to a three-value axis-angle orientation, and two gripper joint positions. The controller accepts seven normalized commands. The first six represent relative Cartesian translation and rotation, and the last controls the gripper. The policy predicts a full `[1, 50, 7]` action tensor. The checkpoint calls for taking just the first action and observing again. Its ten flow-matching steps operate on a padded `[1, 50, 32]` latent action tensor before the policy trims the output to seven channels. [LeRobot LIBERO environment](https://github.com/huggingface/lerobot/blob/v0.4.4/src/lerobot/envs/libero.py), [SmolVLA policy implementation](https://github.com/huggingface/lerobot/blob/v0.4.4/src/lerobot/policies/smolvla/modeling_smolvla.py)

SmolVLM encodes the image and instruction tokens. The action expert conditions on those features and the Panda state, and iteratively refines the noisy action latent. Per-channel mean and standard deviation from the checkpoint standardize the state, approximately `(state - mean) / std`. The action postprocessor applies the stored action means and standard deviations in reverse. That returns values in the controller's command space. Clipping to the declared controller bounds happens immediately before physics and is included in the step log.

## Online observations and the next action

1. WSL starts the suite's Panda variant at a fixed packaged initialization state and settles the objects for ten steps. A Gym reset seed also controls the simulator.
2. The front and wrist views are rotated 180° according to LeRobot's processor. The first wire observation explicitly checks the byte conversion against that processor. The simulator adapter sends the physical Panda state before checkpoint normalization.
3. The client builds the explicit FP32 initial flow noise from the episode seed and current step. The CPU generates the bytes once per observation and transfers them unchanged. This makes the first policy input directly comparable across the two GPUs.
4. The FP16 backend applies the checkpoint device, tokenizer and normalization steps, runs SmolVLA, and denormalizes its seven-channel output. The simulator consumes the first action, applies controller bounds, advances physics and takes fresh camera images.
5. LIBERO checks whether its task predicate was achieved. Failure to finish within the episode horizon is recorded as a step-limit outcome. The loop retains the actual actions and camera video for inspection.

## Where the timings come from

| Measurement | Boundary |
| --- | --- |
| Model inference | CUDA-synchronized policy call, after preprocessing and explicit noise upload |
| Backend processing | Observation conversion, preprocessing, synchronized model execution and output denormalization |
| Remote round trip | Sending the HTTP request through SSH through receipt of its complete response |
| Transport estimate | Round trip minus backend processing. It includes tunnel, wire encoding on the server, HTTP framing and response serialization. |
| Closed-loop step | Policy request through actual physics advancement, observation adaptation and video submission |
| Episode wall time | First measured request through the end of the last simulator step and associated logging |
| Simulated task time | Executed control steps divided by LIBERO's measured control frequency |

The Jetson reports both Torch CUDA allocated and reserved peaks and sampled board RAM. Its `VDD_IN` samples are integrated over the measured episode. This is whole-board energy including time between calls. The WSL local reference reports GPU allocation and peak process RSS. The `/v1/health` probe on a warmed connection puts a smaller request through the same tunnel and reports its raw round trips separately.

The simulator advances at 20 control steps per second of simulated time. The policy loop waits for each action before advancing physics. Wall time includes that wait and any reset work inside LeRobot's terminal step. Video plays at the simulator's time scale.

On this machine the two WSL episode timers read about 7% longer than the Jetson service windows. The report labels the WSL durations and uses the Jetson clock, cross-checked against its service log, for remote end-to-end episode time. A Windows-clock TCP-forward replay of the saved first observations measured transport independently. It keeps model and network timing visible without requiring a third closed-loop trajectory.

## Why the environments differ

LeRobot and the two pinned model repositories provide the same policy and processing contract on each machine. WSL adds LIBERO's BDDL tasks and Panda controller through robosuite, uses MuJoCo for physics and WSLg/GLFW for rendering, and records two camera views with ImageIO and FFmpeg. The Jetson environment only runs the policy, the Python HTTP service, and the existing `tegrastats` command. OpenSSH reuses the configured Windows credentials. The simulator adapter, wire format and policy backend are independent so transport can change without altering the action loop.

## Debugging and reproduction

Start with the [remote workflow](../REMOTE_WORKFLOW.md#phase-5-libero-closed-loop). Inspect `episode.json` for the checkpoint, reset settings and measured timings. The paired checker reads `initial-observation.bin`, validates the full step history and recomputes energy. Compare the first chunk between GPUs because both paths see the same initial observation and noise. After the first action the trajectories can diverge and supply different inputs.

If physics initialization fails before the first request, verify the pinned MuJoCo, robosuite and mesh assets first. If only the network path fails, check the service's loopback health and the tunnel. A successful HTTP response proves a valid action chunk was returned. Only the simulator task predicate gives a robotics success result. [Technical report](../PHASE5_LIBERO_REPORT.md)
