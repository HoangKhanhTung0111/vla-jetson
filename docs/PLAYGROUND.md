# Private Interactive VLA Playground

Open the same authenticated dashboard address while its private services are running. Choose a LIBERO task and a profile, then click **Start simulation**. The selected model loads automatically. The preview shows the agent and wrist cameras from the active WSL simulator. The hardware card samples the Jetson, and the latency cells show the most recently delivered prediction. **Stop** finishes the in-flight step and releases the episode. **Reset simulation** reloads the selected task's initial scene at step zero without loading a model. To reset during a run, stop it first.

Complete the selected task with both profiles to populate the comparison. Each available task uses a fixed seed, initial state, four-action execution horizon and a 280-step cap. The table shows the latest completed result for each profile and verifies that both received identical initial observations. The two profiles can subsequently take different actions and visit different states. A completed episode can reach the step cap without success. A stopped episode does not fill a comparison row.

The Object group contains all ten stock tasks in LIBERO order: alphabet soup, cream cheese, salad dressing, BBQ sauce, ketchup, tomato sauce, butter, milk, chocolate pudding, and orange juice. Each choice loads its own original scene and goal. The selector shows the canonical instruction and uses it when the custom field is blank. The original Spatial preset is also available.

### Try your own instruction

Enter a short instruction in **Your instruction** to send that text to SmolVLA with each observation. For Object, try `Pick up the soup can and put it in the basket.` Leave the field blank to use the original LIBERO wording. The local tokenizer checks the stored checkpoint's 48-token limit before loading a profile. Custom runs keep their own outcome and timing and leave the matched comparison rows intact.

The selected LIBERO scene still decides success against its original goal. The instruction changes the policy's actions and may change how many steps the episode takes. Speed-first pads text to a fixed TensorRT shape. Memory-first uses a variable text length, so even per-chunk cost can change. Short instructions about objects already in the scene offer a useful starting point.

In one browser-controlled Speed-first pair on the Jetson, the original Object instruction succeeded in 151 steps. The custom instruction `Grab the soup can and set it inside the basket.` reached the 280-step limit. The images, state and initial action noise matched. The actions differed in the first prediction, while mean model time was 148.08 ms per chunk for the original and 147.81 ms for the paraphrase. [Measured prompt comparison](data/playground-prompt-validation.json)

## One-time private service setup

Reuse the native Jetson stack and isolated WSL LIBERO environment. Generate a separate runner token and put it in files readable only by their owners on Jetson and WSL. Keep both the runner token and the dashboard's operator token out of source control. [Existing dashboard and SSH setup](REMOTE_WORKFLOW.md#phase-8-jetson-dashboard)

```bash
# Jetson, repository root. Set edge ports to the ones in your running gateway.
umask 077
mkdir -p artifacts/playground
# Run once and transfer this value privately into WSL's runner-token file.
(set -o noclobber; .venv-phase2/bin/python -c 'import secrets; print(secrets.token_urlsafe(32))' > artifacts/playground/runner-token)
export PYTHONPATH="$PWD/artifacts/phase7/grpc-deps"
.venv-phase2/bin/python -m vla_jetson.dashboard --port 8750 \
    --gateway-port 18746 --gateway-metrics-port 18747 \
    --triton-http-port 18810 --triton-metrics-port 18812 \
    --token-file artifacts/phase8/token --database artifacts/phase8/metrics.sqlite \
    --cuda-memory --playground-token-file artifacts/playground/runner-token
```

Use the existing Jetson browser forward and launch the runner supervisor once in WSL. It opens both loopback bridges and runs the controller with the Phase 5 Python environment. Once connected, all demo operations run from the browser.

```bash
# WSL, repository root. JETSON_TARGET comes from private connection settings.
bash scripts/run_playground_wsl.sh "$JETSON_TARGET" "$HOME/.config/vla-playground/runner-token"
```

When Windows OpenSSH needs a relay or an SSH configuration wrapper, pass its executable path as the third argument. Use `PLAYGROUND_REMOTE_GRPC_PORT` and `PLAYGROUND_REMOTE_DASHBOARD_PORT` to match alternate private ports. Use `PLAYGROUND_OUTPUT` to choose the ignored output directory. Each operation writes its child log there, and actual runs save the existing episode JSON, step trace and video. The SQLite dashboard state retains completed comparison rows across restarts. Leave the runner and browser forward available for browser-only operation.

## Trust and timing

The browser talks to the existing loopback dashboard using operator authentication and same-origin management requests. The WSL runner initiates its own authenticated exchange through the SSH forward. It has no public listening socket and accepts fixed task and profile identifiers. The operator credential cannot act as the runner. Only the runner's separate bearer token can report a frame or a completed run. The endpoint bounds request sizes and accepts JPEG data. The browser pulls the latest frame and skips frames overwritten between polls.

The existing rollout produces the images, steps and inference timings. The optional preview writes one small JPEG at a time, and the controller sends it outside the inference call. Video delivery depends on the SSH connection and browser polling. Profile load, model timing, RPC RTT and whole-episode wall time cover different intervals. The matched comparison is a demonstration on fixed simulator cases. The public GitHub Pages build stays a separate static replay.

## Physical validation

An authenticated browser reset both the Spatial and Object scenes, viewed live camera frames and device metrics, and stopped an active Object episode. It then completed the same Object task using both deployment profiles with seed 6501, initial state 2 and horizon four. Both runs matched their respective archived Phase 6.5 executed actions bit for bit. The normal dashboard history and profile unload still worked after the comparison. [Measured episode receipt](data/playground-validation.json)

| Profile | Outcome | Steps | Simulator wall time | Mean model latency |
| --- | --- | ---: | ---: | ---: |
| Speed-first | Success | 151 | 28.82 s | 147.73 ms |
| Memory-first | Success | 137 | 84.68 s | 1,588.92 ms |

The expanded selector was checked against all ten stock simulator resets, canonical prompt strings and basket predicates. A browser-controlled Speed-first rollout of the cream cheese scene reached its goal in 126 steps. [Expansion validation](data/playground-object-expansion.json)
