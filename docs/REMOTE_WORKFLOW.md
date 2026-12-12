# Remote Jetson workflow

Use this workflow from PowerShell at the local repository root. It needs Git to enumerate project files, `tar` to retain their relative paths, and OpenSSH (`ssh` and `scp`) for the existing key-based connection. Supply the login target and remote project directory at runtime. An SSH alias from your user-level SSH configuration can stand in for `user@host`.

## Connect and sync

The first SSH command checks the connection and prints the kernel, architecture, and Python version. `BatchMode=yes` uses the configured credentials without prompting, and `ConnectTimeout=8` bounds the connection attempt. Confirm the observed machine before running the copy block.

```powershell
$jetson = Read-Host 'SSH alias or user@host'
$remoteDir = Read-Host 'Absolute remote project directory'
if ($remoteDir -notmatch '^/[A-Za-z0-9_./-]+$') { throw 'Use a simple absolute Linux path' }
ssh -o BatchMode=yes -o ConnectTimeout=8 $jetson 'uname -srm; python3 --version'
```

`git ls-files --cached --others --exclude-standard` selects tracked and unignored untracked files. Inspect the list printed by the following commands. Remove any private files from `$projectFiles` before archiving. The repository's ignore rules already cover the local virtual environment, bytecode, and raw output in `artifacts/`.

```powershell
$projectFiles = @(git ls-files --cached --others --exclude-standard | Sort-Object -Unique)
$projectFiles
```

The next block creates a temporary archive, uploads it by SCP, and extracts it into the selected directory. Extraction updates matching project paths and leaves files outside the archive in place. The temporary archive is removed after successful extraction. The local `finally` block removes the local copy even if the transfer fails. `Get-FileHash` generates the expected SHA-256 hashes and `sha256sum -c` checks the extracted bytes. The `tr` command strips carriage returns from the PowerShell hash list before the Linux check reads it.

```powershell
$remoteArchive = 'vla-sync-' + [guid]::NewGuid().ToString('N') + '.tar'
$localArchive = Join-Path ([IO.Path]::GetTempPath()) $remoteArchive
try {
    tar -cf $localArchive -- @projectFiles
    if ($LASTEXITCODE -ne 0) { throw 'Archive creation failed' }
    scp -o BatchMode=yes -o ConnectTimeout=8 $localArchive "${jetson}:$remoteArchive"
    if ($LASTEXITCODE -ne 0) { throw 'Upload failed' }
    ssh -o BatchMode=yes -o ConnectTimeout=8 $jetson "mkdir -p -- '$remoteDir' && tar -xf '$remoteArchive' -C '$remoteDir' && rm -- '$remoteArchive'"
    if ($LASTEXITCODE -ne 0) { throw 'Remote extraction failed' }
    $hashes = $projectFiles | ForEach-Object {
        (Get-FileHash -Algorithm SHA256 -LiteralPath $_).Hash.ToLowerInvariant() + "  $_"
    }
    $hashes | ssh -o BatchMode=yes -o ConnectTimeout=8 $jetson "cd '$remoteDir' && tr -d '\r' | sha256sum -c"
    if ($LASTEXITCODE -ne 0) { throw 'Remote file verification failed' }
} finally {
    if (Test-Path -LiteralPath $localArchive) { Remove-Item -LiteralPath $localArchive }
}
```

### Sync a committed revision over a relay

This variant sends a Git archive and verifies the archive on the Jetson before extraction. It works with SSH relays that do not reliably stream a separate hash list on standard input. The archive includes the selected commit's tracked files and leaves unrelated files at the destination intact. The initial connection and `$remoteDir` validation above still apply.

```powershell
$revision = (git rev-parse HEAD).Trim()
$remoteArchive = 'vla-commit-' + [guid]::NewGuid().ToString('N') + '.tar'
$localArchive = Join-Path ([IO.Path]::GetTempPath()) $remoteArchive
try {
    git archive --format=tar --output=$localArchive $revision
    if ($LASTEXITCODE -ne 0) { throw 'Git archive failed' }
    $digest = (Get-FileHash -Algorithm SHA256 -LiteralPath $localArchive).Hash.ToLowerInvariant()
    scp -o BatchMode=yes -o ConnectTimeout=8 $localArchive "${jetson}:$remoteArchive"
    if ($LASTEXITCODE -ne 0) { throw 'Upload failed' }
    ssh -o BatchMode=yes -o ConnectTimeout=8 $jetson "set -e; printf '%s  %s\n' '$digest' '$remoteArchive' | sha256sum -c; mkdir -p -- '$remoteDir'; tar -xf '$remoteArchive' -C '$remoteDir'; rm -- '$remoteArchive'"
    if ($LASTEXITCODE -ne 0) { throw 'Verification or extraction failed' }
} finally {
    if (Test-Path -LiteralPath $localArchive) { Remove-Item -LiteralPath $localArchive }
}
```

## Run on the board

Use `ssh $jetson` to open a remote shell and change to the remote project directory with `cd`. If there is no project virtual environment yet, run `python3 -m venv --without-pip .venv` to create one from the existing system Python without bootstrapping pip. Run the diagnostics and tests through that interpreter. `mkdir -p` creates the output directory if needed. `>` saves the JSON and `2>` saves the debug log. The `unittest` invocation discovers the repository's current tests and prints each result.

```bash
mkdir -p artifacts
.venv/bin/python -m vla_jetson.diagnostics --storage-path . --log-level DEBUG \
    > artifacts/phase1-jetson.json 2> artifacts/phase1-jetson-diagnostics.log
.venv/bin/python -m unittest discover -s tests -v
```

Cross-check the output with the native commands in the [diagnostic guide](DIAGNOSTICS.md#read-and-verify-the-diagnostic). On this board, the absolute compiler path worked in SSH sessions and only system Python could see the installed TensorRT bindings. The observed versions and the reasons for those differences are in the [physical validation report](PHASE1_JETSON_REPORT.md).

To retrieve the JSON after returning to the local PowerShell session, create a local output directory and copy the file from the remote project. Git ignores the `artifacts/` directory.

```powershell
New-Item -ItemType Directory -Force -Path artifacts | Out-Null
scp -o BatchMode=yes -o ConnectTimeout=8 "${jetson}:$remoteDir/artifacts/phase1-jetson.json" artifacts
```

## Phase 2 SmolVLA

Sync the repository using the same archive workflow. In the Jetson project root, use a separate `.venv-phase2` so the diagnostics environment remains small and the shared Python stays available to other workloads. The lock records the packages observed on Jetson Linux 36.4.7 with CUDA 12.6, Python 3.10, and aarch64. The Jetson CUDA wheels come from the JP6 CUDA 12.6 build series. [Jetson PyTorch wheel guidance](https://docs.pytorch.org/TensorRT/getting_started/jetpack.html)

Provide `TORCH_WHEEL` as the path to the existing `torch-2.8.0-cp310-cp310-linux_aarch64.whl`. The shell command below checks the public wheel checksum before installing it. If a copy is needed, the corresponding wheel is about 226 MB. Obtain approval before a large download or install. [PyTorch wheel source](https://pypi.jetson-ai-lab.io/jp6/cu126/+f/62a/1beee9f2f1470/torch-2.8.0-cp310-cp310-linux_aarch64.whl)

```bash
printf '%s  %s\n' 62a1beee9f2f147076a974d2942c90060c12771c94740830327cae705b2595fc "$TORCH_WHEEL" | sha256sum -c
python3 -m venv .venv-phase2
.venv-phase2/bin/python -I -m pip --isolated install --index-url https://pypi.org/simple pip==25.3
.venv-phase2/bin/python -I -m pip --isolated install --no-deps "$TORCH_WHEEL"
.venv-phase2/bin/python -I -m pip --isolated install --index-url https://pypi.org/simple -r requirements/jetson-phase2.lock.txt
.venv-phase2/bin/python -I -m pip check
.venv-phase2/bin/python -I -c 'import torch, torchvision; print(torch.__version__, torchvision.__version__, torch.version.cuda, torch.cuda.get_device_name()); print(torch.ones(2, device="cuda").sum().item())'
```

Run these commands in order and stop if a command fails. `-I` isolates the Python launcher for dependency installation. Installing the verified CUDA Torch wheel with `--no-deps` first keeps package resolution on that build. The lock includes a hashed Jetson torchvision wheel and the remaining dependencies. The last two commands check package metadata and execute a CUDA operation.

Provide `CACHED_WEIGHTS` as the path to the existing checkpoint. `smolvla_assets` verifies it against the published SHA-256. It links the checkpoint and fetches only the pinned processor configuration, tokenizer files, and three dataset episodes. The downloaded assets are about 36 MiB on disk. With the assets staged, the model run uses local paths and the Hub's offline mode. [Pinned policy](https://huggingface.co/lerobot/smolvla_base/tree/d9f33c94a60fb382c90dea2164c96845bd955e28)

```bash
.venv-phase2/bin/python -s -m vla_jetson.smolvla_assets \
    --cached-weights "$CACHED_WEIGHTS" --assets artifacts/phase2/assets
.venv-phase2/bin/python -s -m unittest discover -s tests -v
HF_HUB_OFFLINE=1 .venv-phase2/bin/python -s -m vla_jetson.smolvla_benchmark \
    --assets artifacts/phase2/assets --output artifacts/phase2/baseline
```

`-s` excludes user site-packages while allowing imports from the checkout. `--output` names a fresh run directory. As with the Phase 1 JSON, use SCP to retrieve the three run files from `artifacts/phase2/baseline/`. Keep raw diagnostics in ignored `artifacts/` because they can contain the resolved local project path. For input shapes and interpretation, see the [Phase 2 walkthrough](learning/PHASE2_WALKTHROUGH.md).

### Action-scale check

Use the following commands to check the same model with dataset-derived normalization. The first command downloads only Parquet files for the seven reference episodes and saves their state and action statistics. The second passes those statistics explicitly to the policy processors. The scored episodes and model weights are the same as for the default run.

```bash
.venv-phase2/bin/python -s -m vla_jetson.smolvla_dataset \
    --dataset artifacts/phase2/assets/dataset --output artifacts/phase2/reference-stats.json
HF_HUB_OFFLINE=1 .venv-phase2/bin/python -s -m vla_jetson.smolvla_benchmark \
    --assets artifacts/phase2/assets --dataset-stats artifacts/phase2/reference-stats.json \
    --output artifacts/phase2/reference-normalization
```

## Phase 2.5 floating-point baseline

Reuse the verified CUDA environment from Phase 2 and point `CACHED_WEIGHTS` at the existing checkpoint. Run from the remote project root. The first command stages the four additional evaluation episodes and checks their Parquet and video files against the pinned revision. The second builds the reference receipt from the seven calibration episodes.

```bash
mkdir -p artifacts/phase25
.venv-phase2/bin/python -s -m vla_jetson.smolvla_assets --refinement \
    --cached-weights "$CACHED_WEIGHTS" --assets artifacts/phase2/assets
.venv-phase2/bin/python -s -m vla_jetson.smolvla_dataset \
    --dataset artifacts/phase2/assets/dataset --output artifacts/phase25/reference-stats.json
.venv-phase2/bin/python -s -m unittest discover -s tests -v
```

The following loop expects a fresh run directory for each precision. It uses two precision orders and keeps the amount of warm-up and the input selection fixed. `--profile-chunks 3` adds detached profiling passes after timed measurement in the first sweep. The parameter expansions select the precision and sweep from each output name. On a shared board, run one process at a time and use an SSH session that stays connected or an existing detached-session mechanism.

```bash
export HF_HUB_OFFLINE=1
for entry in 1-fp32 1-fp16 1-bf16 2-bf16 2-fp16 2-fp32; do
    precision="${entry#*-}"
    profile=0
    if test "${entry%%-*}" = 1; then profile=3; fi
    sleep 8
    .venv-phase2/bin/python -s -m vla_jetson.smolvla_benchmark \
        --refinement --precision "$precision" --assets artifacts/phase2/assets \
        --dataset-stats artifacts/phase25/reference-stats.json --warmups 4 --per-episode 8 \
        --seed 1729 --telemetry-ms 100 --profile-chunks "$profile" \
        --output "artifacts/phase25/$entry" >"artifacts/phase25/$entry.log" 2>&1 || break
done
```

The comparison command validates that all six runs used the same inputs and calculates the pooled performance and per-joint errors. The audit command independently checks the first FP32 run's targets against the pinned Parquet data and exercises the pre- and postprocessors with known inputs.

```bash
.venv-phase2/bin/python -s -m scripts.compare_phase25 \
    --runs artifacts/phase25 --output artifacts/phase25/comparison.json
.venv-phase2/bin/python -s -m scripts.audit_phase25 \
    --assets artifacts/phase2/assets --reference artifacts/phase25/reference-stats.json \
    --benchmark artifacts/phase25/1-fp32/benchmark.json --output artifacts/phase25/action-audit.json
```

Use SCP to retrieve the artifacts for analysis. The benchmark folders contain JSON and CSV data, and the parent folder contains logs and the comparison and audit summaries. Git ignores all of them. See the [Phase 2.5 walkthrough](learning/PHASE2_5_WALKTHROUGH.md) for precision, units, and measurement boundaries.

## Phase 3 post-training quantization

Use the same pinned Python environment and the cached Phase 2 checkpoint. Stage the four activation-calibration episodes in addition to the existing evaluation data. The asset command verifies every evaluation and calibration Parquet and video hash. Use the existing Phase 2.5 reference statistics and keep its `1-fp16` and `1-fp32` results available for matching.

```bash
mkdir -p artifacts/phase3
.venv-phase2/bin/python -s -m vla_jetson.smolvla_assets --refinement --activation-calibration \
    --cached-weights "$CACHED_WEIGHTS" --assets artifacts/phase2/assets
.venv-phase2/bin/python -s -m unittest discover -s tests -v
```

Run these commands one process at a time. The fixed evaluation windows and noise are generated by the benchmark, and the output directory must be new for each run. `--phase3` passes the initial noise explicitly, emits its digest, and writes a reloadable `policy.pt` and a separate weight-materialization probe. The optional `--quantization` argument selects the PTQ plan. `--group-size` defaults to 64.

```bash
export HF_HUB_OFFLINE=1
common=(--assets artifacts/phase2/assets --refinement --dataset-stats artifacts/phase2/reference-stats.json
        --phase3 --precision fp16 --seed 1729 --telemetry-ms 100)
.venv-phase2/bin/python -s -m vla_jetson.smolvla_benchmark "${common[@]}" \
    --quantization w4a16 --warmups 1 --per-episode 1 --output artifacts/phase3/smoke-w4
.venv-phase2/bin/python -s -m vla_jetson.smolvla_benchmark "${common[@]}" \
    --warmups 4 --per-episode 8 --output artifacts/phase3/fp16
for mode in w8a16 w4a16 fake-w4a16 vision-w4a16 language-w4a16 expert-w4a16 projections-w4a16 selective w8a8-qdq; do
    .venv-phase2/bin/python -s -m vla_jetson.smolvla_benchmark "${common[@]}" \
        --quantization "$mode" --warmups 4 --per-episode 8 --output "artifacts/phase3/$mode" || break
done
.venv-phase2/bin/python -s -m vla_jetson.smolvla_benchmark "${common[@]}" \
    --quantization w4a16 --load-archive artifacts/phase3/smoke-w4/policy.pt \
    --warmups 1 --per-episode 1 --output artifacts/phase3/reload-w4
```

The reload command rebuilds the replacement topology from the existing checkpoint, then checks and restores the archived state with `weights_only=True`. Run the following checks after the suite and archive reload complete. Only the isolated TensorRT probes use system Python, which already exposes the board's TensorRT bindings.

```bash
.venv-phase2/bin/python -s -m scripts.probe_ptq_backends --output artifacts/phase3/torch-probes.json
python3 -s -m scripts.probe_trt_ptq --output artifacts/phase3
python3 -s -m scripts.compare_phase3 --runs artifacts/phase3 --historical artifacts/phase25 --output artifacts/phase3
.venv-phase2/bin/python -s -m scripts.audit_packed_weights --runs artifacts/phase3 --output artifacts/phase3
```

The comparison checks model and dataset revisions, versions, all window and noise identities, the FP16 replay, packed reload, and measured versus instrumented output equality. The reconstruction audit opens the archived tensors and calculates weight error by layer and component. Retrieve JSON, CSV, and logs with SCP. The model archives remain under the corresponding ignored run directories on the Jetson. [Phase 3 walkthrough](learning/PHASE3_QUANTIZATION_WALKTHROUGH.md)

## Phase 3.5 hardware-aware inference

Reuse the Phase 2 environment, the existing evaluation assets, and Phase 3 archives and calibration receipt. Run one workload at a time on the board. The next block captures one warmed chunk through CUDA's profiler API and attributes the GPU kernels to the corresponding CPU-side NVTX launches. `--sample=none` and `--cpuctxsw=none` keep the trace focused on CUDA without requiring system-wide CPU sampling.

```bash
mkdir -p artifacts/phase35
export HF_HUB_OFFLINE=1
for v in fp16 w8a16 w4a16; do
    nsys profile --sample=none --cpuctxsw=none --trace=cuda,nvtx --cuda-memory-usage=true \
        --capture-range=cudaProfilerApi --capture-range-end=stop -o "artifacts/phase35/$v" \
        .venv-phase2/bin/python -s -m scripts.trace_phase35 --variant "$v" \
        --archive "artifacts/phase3/$v/policy.pt" --assets artifacts/phase2/assets \
        --statistics artifacts/phase2/reference-stats.json --output "artifacts/phase35/$v-events.json" || break
    nsys export --type=sqlite --output "artifacts/phase35/$v.sqlite" "artifacts/phase35/$v.nsys-rep"
    python3 -s -m scripts.summarize_phase35_trace --trace "artifacts/phase35/$v.sqlite" \
        --output "artifacts/phase35/$v-kernels.json"
done
.venv-phase2/bin/python -s -m scripts.micro_phase35 --trace artifacts/phase35/fp16-events.json \
    --output artifacts/phase35/micro.json
python3 -s -m scripts.trt_phase35 --micro artifacts/phase35/micro.json --output artifacts/phase35/trt
```

The optional `scripts.micro_phase35 --counter` argument runs a single operation shape for Nsight Compute. Counter collection depends on the host's profiling privileges. The CUDA-event benchmark and Nsight Systems kernel trace work independently of those counters.

Run the uninstrumented matched policy suite into new output folders. Native plans keep packed CUDA weights. `--stage-packed` verifies an existing archive and restores dense FP16 weights once before the measured loop. The staged run reports the source archive's size and hash, and the CUDA measurements describe the restored runtime.

```bash
common=(--assets artifacts/phase2/assets --refinement --dataset-stats artifacts/phase2/reference-stats.json
        --phase3 --precision fp16 --seed 1729 --telemetry-ms 100 --warmups 4 --per-episode 8)
run_case() {
    local label="$1" status=0
    shift
    .venv-phase2/bin/python -s -m vla_jetson.smolvla_benchmark "${common[@]}" \
        --output "artifacts/phase35/$label" "$@" >"artifacts/phase35/$label.log" 2>&1 || status="$?"
    printf '%s\n' "$status" > "artifacts/phase35/$label.exit"
}
run_case fp16-control
run_case expert-int4 --native-plan expert-int4
run_case language-int8 --native-plan language-int8 --native-calibration artifacts/phase3/w8a8-qdq/benchmark.json
run_case mixed-native --native-plan mixed-native --native-calibration artifacts/phase3/w8a8-qdq/benchmark.json
run_case stage-w8 --quantization w8a16 --stage-packed --load-archive artifacts/phase3/w8a16/policy.pt
run_case stage-w4 --quantization w4a16 --stage-packed --load-archive artifacts/phase3/w4a16/policy.pt
python3 -s -m scripts.compare_phase35 --runs artifacts/phase35 --historical artifacts/phase3
.venv-phase2/bin/python -s -m unittest discover -s tests -v
```

To verify full-policy native dispatch, repeat a short mixed-native run under the same `nsys profile` capture options as above. Run the benchmark with `--warmups 1 --per-episode 1 --cuda-trace-after-timing` and a fresh output directory. The flag scopes Nsight capture to the post-timing dtype audit, so the kernel names are evidence from a separate trace. Use SCP to retrieve the benchmark JSON and CSVs, trace reports, and native dispatch and TensorRT layer-inspection logs from `artifacts/phase35/`. [Hardware walkthrough](learning/PHASE3_5_WALKTHROUGH.md)

Run the optional TensorRT gate pilot from the same shell after defining `common`. This command builds fixed-shape engines using the installed TensorRT Python bindings. It keeps the pinned Torch and NumPy imports and uses TensorRT only for the expert gate projections. Keep the output folder and trace basename fresh.

```bash
nsys profile --sample=none --cpuctxsw=none --trace=cuda,nvtx --cuda-memory-usage=true \
    --capture-range=cudaProfilerApi --capture-range-end=stop -o artifacts/phase35/trt-dispatch \
    .venv-phase2/bin/python -s -m scripts.bench_trt_expert "${common[@]}" \
    --native-plan expert-int8 --native-calibration artifacts/phase3/w8a8-qdq/benchmark.json \
    --cuda-trace-after-timing --output artifacts/phase35/trt-gate-pilot
nsys export --type=sqlite --output artifacts/phase35/trt-dispatch.sqlite artifacts/phase35/trt-dispatch.nsys-rep
python3 -s -m scripts.summarize_phase35_trace --trace artifacts/phase35/trt-dispatch.sqlite \
    --output artifacts/phase35/trt-dispatch-kernels.json
```

The pilot's `benchmark.json` records its engine layer inspection, archive receipt and measured actions. Check its ordered episode indices, frame indices, target actions and initial-noise digests against `fp16-control/benchmark.json` before calculating paired drift. Use `action_error` from `vla_jetson.benchmark_metrics` on the two ordered prediction arrays.

## Phase 4 low-rank and tensor-network compression

Reuse the pinned Phase 2 environment, cached assets, reference statistics, and Phase 3.5 FP16 results. Sync the repository first. Prepare a fresh bundle from the pinned checkpoint. The script checks its hash, counts linear invocations for one matched observation, moves the policy to CPU, computes exactly one reduced SVD per eligible linear, and writes one maximum-rank FP16 factor pair per MLP. Every smaller rank slices that same pair. The per-layer hashes verify the cache before inference.

```bash
mkdir -p artifacts/phase4
export HF_HUB_OFFLINE=1
OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 .venv-phase2/bin/python -s -m scripts.prepare_phase4 \
    --assets artifacts/phase2/assets --statistics artifacts/phase2/reference-stats.json \
    --output artifacts/phase4/bundle
```

Run one policy process at a time in the order below. `--phase3` reuses the identical noise, timing, and archive protocol. The outputs use fresh folders, and the two FP16 runs bracket the variants. `energy-95` requires at least one layer to qualify in the bundle.

```bash
base=artifacts/phase4
common=(--assets artifacts/phase2/assets --refinement --dataset-stats artifacts/phase2/reference-stats.json
        --phase3 --precision fp16 --seed 1729 --telemetry-ms 100 --warmups 4 --per-episode 8
        --factor-bundle "$base/bundle")
run_case() {
    local label="$1" plan="$2" status=0
    shift 2
    sleep 3
    .venv-phase2/bin/python -s -m vla_jetson.smolvla_benchmark "${common[@]}" \
        --factor-plan "$plan" --output "$base/$label" "$@" >"$base/$label.log" 2>&1 || status="$?"
    printf '%s\n' "$status" > "$base/$label.exit"
}
run_case fp16-start fp16
for plan in rank-75 expert-75 rank-25 vision-75 rank-90 language-75 rank-50 energy-95 selective-8; do
    run_case "$plan" "$plan"
done
run_case fp16-end fp16
run_case selective-8-reload selective-8 --load-factor-archive "$base/selective-8/policy.pt"
python3 -s -m scripts.compare_phase4 --runs "$base" --historical artifacts/phase35
```

The comparison verifies the software settings, targets, explicit noise hashes, and both FP16 replays. The archive reload checks that the factorized state exactly reproduces the original predictions. The benchmark reconstructs the policy topology from pinned assets before loading the archive with `weights_only=True`.

Run the operation-level probes once the policy runs have finished. The GEMM benchmark times warmed operations first, then starts a separate Nsight capture. The TT command checks a toy tensor, checks direct contraction against an offline oracle on the pinned expert gate, and times two mode layouts and four TT rank caps. Neither command alters the environment or rewrites Phase 3.5 outputs.

```bash
nsys profile --sample=none --cpuctxsw=none --trace=cuda,nvtx --capture-range=cudaProfilerApi \
    --capture-range-end=stop -o "$base/micro-trace" .venv-phase2/bin/python -s -m scripts.micro_phase4 \
    --trace artifacts/phase35/fp16-events.json --nsight --output "$base/micro.json"
nsys export --type=sqlite --output "$base/micro-trace.sqlite" "$base/micro-trace.nsys-rep"
python3 -s -m scripts.summarize_phase35_trace --trace "$base/micro-trace.sqlite" --output "$base/micro-kernels.json"
python3 -s -m scripts.analyze_phase4_trace --trace "$base/micro-trace.sqlite" --output "$base/micro-launches.json"
OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 .venv-phase2/bin/python -s -m scripts.probe_tt_phase4 \
    --checkpoint artifacts/phase2/assets/model/model.safetensors --output "$base/tensor-train.json"
OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 .venv-phase2/bin/python -s -m scripts.audit_phase4_factors \
    --bundle "$base/bundle" --checkpoint artifacts/phase2/assets/model/model.safetensors \
    --output "$base/factor-audit.json"
.venv-phase2/bin/python -s -m unittest discover -s tests -v
```

The optional one-layer follow-up uses the lowest-residual layer from the same checkpoint-only ranking. Run it after the main sweep and probes. It writes a separate bundle and preserves the exact receipt used by the earlier cases.

```bash
python3 -s -m scripts.derive_phase4_plan --bundle "$base/bundle" --output "$base/followup-bundle"
run_case selective-1 selective-1 --factor-bundle "$base/followup-bundle"
python3 -s -m scripts.compare_phase4 --runs "$base" --historical artifacts/phase35
```

Copy the JSON, CSV, logs, and Nsight artifacts over SCP. Keep the model archives and factor caches with the pinned assets on the Jetson. Generate the standalone SVGs locally with the existing Matplotlib installation. Matplotlib is used only to render the plots. It is unnecessary for Jetson inference and data collection.

```powershell
python -m scripts.plot_phase4 --comparison artifacts/phase4/comparison.json --output docs/figures
```

[Phase 4 walkthrough](learning/PHASE4_TENSOR_COMPRESSION_WALKTHROUGH.md)

## Phase 4.5 activation-aware rank selection

Use the same worktree sync, pinned Jetson Python environment and checkpoint. Phase 4.5 reuses the four cached calibration episodes and downloads 38.2 MB of pinned validation data. Keep the held-out downloads for the frozen follow-up. Run commands from the Jetson project root. Keep timing processes separate.

```bash
set -e
root=artifacts/phase45
assets=artifacts/phase2/assets
stats=artifacts/phase2/reference-stats.json
mkdir -p "$root"
python3 -s -m vla_jetson.phase45_data --dataset "$assets/dataset" --split validation
export HF_HUB_OFFLINE=1
OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 .venv-phase2/bin/python -s -m scripts.fit_phase45 \
    --assets "$assets" --statistics "$stats" --output "$root/fit"
nsys profile --sample=none --cpuctxsw=none --trace=cuda,nvtx --capture-range=cudaProfilerApi \
    --capture-range-end=stop -o "$root/hardware-trace" .venv-phase2/bin/python -s -m scripts.probe_phase45 \
    hardware --fit "$root/fit" --nsight --output "$root/hardware.json"
nsys export --type=sqlite --output "$root/hardware-trace.sqlite" "$root/hardware-trace.nsys-rep"
python3 -s -m scripts.analyze_phase4_trace --trace "$root/hardware-trace.sqlite" --output "$root/hardware-launches.json"
.venv-phase2/bin/python -s -m scripts.probe_phase45 sensitivity --fit "$root/fit" \
    --assets "$assets" --statistics "$stats" --output "$root/sensitivity.json"
bash scripts/run_phase45.sh validation "$root"
```

The fit saves checksummed FP16 factor pairs and an input-moment summary. The hardware command times the two linear operations and then records a separate CUDA trace. Sensitivity probes use one layer per projection class. The validation script chooses aligned ranks, recalibrates the sequential branch, runs the bounded comparison, and creates `freeze.json` with an exclusive write. Each run uses a fresh output directory.

Run the final split after the frozen receipt exists. This downloads only 35.9 MB of pinned held-out files. The runner verifies each selected plan and bundle against the frozen receipt before inference and checks the validation report hash during final analysis.

```bash
bash scripts/run_phase45.sh heldout "$root"
.venv-phase2/bin/python -s -m unittest discover -s tests -v
.venv-phase2/bin/python -I -m pip check
```

Transfer the JSON, CSV, trace files and logs over SCP. Model archives and factor caches can stay on the Jetson. Use local Matplotlib for the five-axis Pareto figure.

```powershell
python -m scripts.plot_phase45 --runs artifacts/phase45 --output docs/figures/phase45-pareto.svg
```

[Phase 4.5 walkthrough](learning/PHASE4_5_WALKTHROUGH.md)

## Phase 5 LIBERO closed loop

Stage the separate LIBERO checkpoint once. Run this from the local project root with the existing Python. The command streams and verifies the 1.22 GB policy. It also stages the pinned tokenizer and backbone configuration. Transfer the `assets` contents to the identical relative directory on the Jetson using SCP or SFTP. The policy verifies the full model hash again before loading. [Public checkpoint revision](https://huggingface.co/HuggingFaceVLA/smolvla_libero/tree/6721902bc4d61e50a3bfdb11dfb4cb626f05d102)

```powershell
python -m vla_jetson.libero_assets --assets artifacts/phase5/assets --download-weights
ssh -o BatchMode=yes $jetson "mkdir -p '$remoteDir/artifacts/phase5/assets'"
scp -o BatchMode=yes -r artifacts/phase5/assets/model artifacts/phase5/assets/backbone "${jetson}:$remoteDir/artifacts/phase5/assets/"
```

In WSL Ubuntu 22.04, open the project root on the mounted Windows drive. Create an isolated simulator environment. The CUDA wheel command uses the official PyTorch CUDA 12.6 index. The lock records the actual tested versions, including MuJoCo 3.3.2 and robosuite 1.4.0. The mesh setup installs the pinned LIBERO assets inside the simulator environment and avoids the upstream interactive first-run prompt. GLFW renders via WSLg. [PyTorch wheel install guidance](https://pytorch.org/get-started/previous-versions/), [LeRobot LIBERO evaluation](https://huggingface.co/docs/lerobot/v0.4.4/libero)

```bash
python3 -m venv "$HOME/.venvs/vla-phase5"
source "$HOME/.venvs/vla-phase5/bin/activate"
python -m pip install --index-url https://download.pytorch.org/whl/cu126 torch==2.8.0+cu126 torchvision==0.23.0+cu126
python -m pip install -r requirements/wsl-phase5.lock.txt
python -m pip check
export LIBERO_CONFIG_PATH="$HOME/.venvs/vla-phase5/libero-config"
HF_HUB_DISABLE_XET=1 python -m scripts.setup_libero_wsl \
    --config "$LIBERO_CONFIG_PATH" --assets "$HOME/.cache/vla-phase5/libero-0b3ea86"
export HF_HUB_OFFLINE=1 MUJOCO_GL=glfw
python -m vla_jetson.libero_rollout --mode local --max-steps 3 --warmups 1 \
    --output artifacts/phase5/reference-smoke
python -m vla_jetson.libero_rollout --mode local --suite libero_spatial --task-id 0 --seed 42 --init-state 0 \
    --output artifacts/phase5/local-seed42
python -m vla_jetson.libero_rollout --mode local --suite libero_object --task-id 0 --seed 43 --init-state 0 \
    --output artifacts/phase5/local-object-seed43
```

Start the inference server in a separate Jetson terminal. It needs the existing Phase 2 Jetson virtual environment. The server binds loopback and uses `tegrastats` during remote episodes.

```bash
HF_HUB_OFFLINE=1 .venv-phase2/bin/python -s -m vla_jetson.libero_service \
    --assets artifacts/phase5/assets --port 8745
```

Back in the same WSL environment, supply a Windows OpenSSH destination that has access to the Jetson. The `-W` tunnel connects to the Jetson's loopback port. A regular OpenSSH local port forward is also supported. Launch the matched rollout only after the local reference and initial smoke complete.

```bash
read -r -p 'Windows OpenSSH destination: ' JETSON_TARGET
python -m vla_jetson.libero_rollout --mode remote --ssh-executable ssh.exe --ssh-target "$JETSON_TARGET" \
    --suite libero_object --task-id 0 --seed 43 --init-state 0 --output artifacts/phase5/jetson-object-seed43
python -m vla_jetson.libero_rollout --mode remote --ssh-executable ssh.exe --ssh-target "$JETSON_TARGET" \
    --suite libero_spatial --task-id 0 --seed 42 --init-state 0 --output artifacts/phase5/jetson-seed42
python -m scripts.probe_phase5_network --ssh-executable ssh.exe --ssh-target "$JETSON_TARGET" \
    --output artifacts/phase5/network.json
python -m scripts.compare_phase5 --pair artifacts/phase5/local-seed42 artifacts/phase5/jetson-seed42 \
    --pair artifacts/phase5/local-object-seed43 artifacts/phase5/jetson-object-seed43 \
    --output artifacts/phase5/comparison-both.json
```

Use fresh run directories. Each run keeps its real rollout MP4, initial observation, full action trace and episode summary. The remote run also saves board telemetry. [Phase 5 walkthrough](learning/PHASE5_SIMULATION_WALKTHROUGH.md)

To check client timing independently of WSL, open a Windows PowerShell terminal and start a local SSH forward. Keep the Jetson policy service running for the check.

```powershell
ssh -N -o BatchMode=yes -o ExitOnForwardFailure=yes -L 127.0.0.1:18745:127.0.0.1:8745 $jetson
```

In another Windows PowerShell terminal at the project root, replay a real initial observation. The probe measures lightweight health RTT first, then two unmeasured inference requests and twelve timed requests with identical camera, state and noise bytes. End the SSH forward with Ctrl+C when the probe completes.

```powershell
py -3.10 -m scripts.probe_phase5_network --port 18745 `
    --observation artifacts/phase5/jetson-object-seed43/initial-observation.bin `
    --output artifacts/phase5/windows-probe-jetson-object-seed43.json
```

With FFmpeg available in WSL, replay the original MP4 or render the compact README animation from the completed object trial.

```bash
ffmpeg -nostdin -filter_complex_threads 1 -i artifacts/phase5/jetson-object-seed43/rollout.mp4 \
    -filter_complex 'fps=8,scale=384:-1:flags=lanczos,split[pictures][colors];[colors]palettegen=stats_mode=diff[palette];[pictures][palette]paletteuse=dither=bayer:bayer_scale=3' \
    -loop 0 docs/media/phase5-libero-jetson.gif
```

## Phase 6 TensorRT LIBERO

Keep the two Phase 5 machines, checkpoint and environments. From the WSL project root, record the short calibration and validation rollouts. Each split uses its own tasks and initialization states. The manifests carry the observation hashes. Copy `inputs.json` and the files under each run's `observations/` directory to the same relative paths on Jetson. The videos and JSONL traces can stay on the PC.

```bash
export HF_HUB_OFFLINE=1 MUJOCO_GL=glfw
export LIBERO_CONFIG_PATH="$HOME/.venvs/vla-phase5/libero-config"
"$HOME/.venvs/vla-phase5/bin/python" -s -m scripts.capture_phase6_inputs --output artifacts/phase6/inputs
```

On the Jetson, install the pinned ONNX wheel into an artifact-local directory. The existing virtual environment supplies NumPy and protobuf. TensorRT is already present in JetPack. Export the fixed-shape graphs using the first calibration observation as the trace example. Build and benchmark all FP16 components before preparing INT8 graphs.

```bash
root=artifacts/phase6
p=.venv-phase2/bin/python
mkdir -p "$root"
"$p" -s -m pip install --no-deps --target "$root/onnx-deps" onnx==1.18.0
export HF_HUB_OFFLINE=1 PYTHONPATH="$root/onnx-deps"
example="$root/inputs/calibration/libero_object-1-3-5101/observations/0000.bin"
"$p" -s -m scripts.export_phase6 --observation "$example" --output "$root/onnx-fp16"
"$p" -s -m scripts.build_phase6 --onnx "$root/onnx-fp16" --output "$root/trt-fp16" --runtime trt-fp16
"$p" -s -m scripts.benchmark_phase6 --inputs "$root/inputs" --output "$root/bench-torch-fp16"
control="$root/bench-torch-fp16/benchmark.json"
"$p" -s -m scripts.benchmark_phase6 --inputs "$root/inputs" --output "$root/bench-trt-fp16" \
    --engines "$root/trt-fp16/engines.json" --baseline "$control"
```

The next steps replay only calibration observations to determine activation ranges and build two explicit Q/DQ policies. The selective plan requests INT8 in the expert MLP and reuses the FP16 vision and prefix engines. The maximum plan also requests eligible attention and vision projections. The builder records failures and can reuse the corresponding FP16 component plan. Run build, benchmark and profiling commands sequentially to keep GPU load and power comparable.

```bash
"$p" -s -m scripts.export_phase6 --inputs "$root/inputs" --output "$root/calibrated"
for plan in selective maximum; do
    parts=()
    if [[ $plan == selective ]]; then parts=(--components expert); fi
    "$p" -s -m scripts.quantize_phase6 --onnx "$root/onnx-fp16" \
        --calibration "$root/calibrated/calibration.json" --output "$root/onnx-$plan" --plan "$plan" "${parts[@]}"
    "$p" -s -m scripts.build_phase6 --onnx "$root/onnx-$plan" --output "$root/trt-$plan" \
        --runtime "trt-$plan" --fp16-fallback "$root/trt-fp16/engines.json" "${parts[@]}"
    "$p" -s -m scripts.benchmark_phase6 --inputs "$root/inputs" --output "$root/bench-trt-$plan" \
        --engines "$root/trt-$plan/engines.json" --baseline "$control"
done
```

Add `--static-flow` to the PyTorch command to check the static graph boundary in eager mode. Add `--cuda-graph` to try full CUDA Graph capture or `--cuda-graph-expert` to capture only the expert integration while leaving the prefix eager. Add `--denoising-steps 5` to the TensorRT FP16 command for the independent schedule experiment. Use a fresh output directory for each run. For GPU evidence, profile a separate warmed chunk. Repeat this command with the other engine manifests or omit `--engines` for PyTorch.

```bash
mkdir -p "$root/trace"
fixture="$root/inputs/validation/libero_object-2-6-6101/observations/0000.bin"
nsys profile --sample=none --cpuctxsw=none --trace=cuda,nvtx --capture-range=cudaProfilerApi \
    --capture-range-end=stop --output "$root/trace/trt-maximum" \
    "$p" -s -m scripts.benchmark_phase6 --observation "$fixture" --trace \
    --output "$root/trace/bench-trt-maximum" --engines "$root/trt-maximum/engines.json"
nsys export --type=sqlite --output "$root/trace/trt-maximum.sqlite" "$root/trace/trt-maximum.nsys-rep"
"$p" -s -m scripts.audit_phase6 --benchmarks "$root"/bench-*/benchmark.json \
    --engines "$root/trt-fp16" "$root/trt-selective" "$root/trt-maximum" \
    --traces "$root"/trace/*.sqlite --output "$root/audit.json"
```

Start a service for one runtime at a time. Omit `--engines` for PyTorch FP16. Keep the service bound to its Jetson loopback address. Start and stop each service in its own Jetson terminal before switching runtimes, so every episode starts with the intended model. In WSL, use the same Windows OpenSSH destination as in Phase 5.

```bash
# Jetson
HF_HUB_OFFLINE=1 .venv-phase2/bin/python -s -m vla_jetson.libero_service \
    --assets artifacts/phase5/assets --port 8746 --engines artifacts/phase6/trt-fp16/engines.json
```

```bash
# WSL
read -r -p 'Windows OpenSSH destination: ' JETSON_TARGET
p="$HOME/.venvs/vla-phase5/bin/python"
"$p" -s -m scripts.evaluate_phase6 --ssh-target "$JETSON_TARGET" --port 8746 \
    --runtime trt-fp16 --output artifacts/phase6/closed-trt-fp16
"$p" -s -m scripts.evaluate_phase6 --ssh-target "$JETSON_TARGET" --port 8746 \
    --runtime trt-fp16 --output artifacts/phase6/closed-horizons --horizon-pilot
```

Pass `--case` to `scripts.compare_phase6_rollouts` followed by all the directories for one matched seed and initialization state. Repeat the argument for each evaluated case and supply `--output` for the JSON summary. The validator computes step rate from the recorded service window and checks board energy and chunk reuse against the raw traces. [Technical report](PHASE6_TENSORRT_REPORT.md), [walkthrough](learning/PHASE6_TENSORRT_WALKTHROUGH.md)

To reproduce the independent five-step episodes, start the FP16 service with `--denoising-steps 5` and pass the same flag to `scripts.evaluate_phase6`. Use a fresh output directory. The evaluator checks that the reported schedule matches before sending the first observation.

To reproduce expert-only CUDA Graph episodes, start the FP16 service with `--cuda-graph-expert` and keep the ten-step schedule. Pass `--runtime trt-fp16-graph-expert` to `scripts.evaluate_phase6` with a fresh output directory.

## Phase 6.5 LIBERO Pareto analysis

Sync the source using the existing Jetson workflow. Reuse the checkpoint, verified TensorRT plans and hashed observations from Phase 6. From the Jetson project root, run the two passes back to back while the inference service is stopped. The command checks power mode 0 before each process and writes a receipt with the launch order, storage sizes and errors. Timing launches three fresh processes per configuration. Memory launches two separately traced processes per configuration, with the same inputs and warm-ups. The bounded W4A16 probe uses TensorRT and `trtexec` already installed on the board.

```bash
p=.venv-phase2/bin/python
root=artifacts/phase65
export HF_HUB_OFFLINE=1
"$p" -s -m scripts.benchmark_phase65 --output "$root" --pass timing
"$p" -s -m scripts.benchmark_phase65 --output "$root" --pass memory
"$p" -s -m scripts.probe_phase65_w4 --output "$root/w4-probe"
"$p" -s -m scripts.analyze_phase65 --matrix "$root" --output "$root/offline.json"
```

Read `evaluation_required` in `offline.json`. For each named configuration, start the Phase 6 service with the matching engine manifest, denoising steps and graph flag. Its runtime name is the manifest runtime with `-graph-expert` appended when graph replay is enabled. Use eager PyTorch for the `torch` control. If `torch-static` qualifies, serve it with `--static-flow`. The static variant uses runtime name `torch-static`. Fetch the timing, memory and probe directories to the local project before analysis.

```bash
# Example on Jetson for selective W8A8, CUDA Graph and five updates.
HF_HUB_OFFLINE=1 .venv-phase2/bin/python -s -m vla_jetson.libero_service \
    --assets artifacts/phase5/assets --port 8746 --engines artifacts/phase6/trt-selective/engines.json \
    --cuda-graph-expert --denoising-steps 5
```

```bash
# In the Phase 5 WSL simulator environment, with the existing OpenSSH destination.
p="$HOME/.venvs/vla-phase5/bin/python"
root=artifacts/phase65
"$p" -s -m scripts.evaluate_phase6 --ssh-target "$JETSON_TARGET" --port 8746 \
    --runtime trt-selective-graph-expert --denoising-steps 5 --additional \
    --output "$root/closed/selective-graph-five"
"$p" -s -m scripts.analyze_phase65 --matrix "$root" --closed "$root/closed" --output "$root/final.json"
"$p" -s -m scripts.plot_phase65 --input "$root/final.json" --output "$root/pareto.svg"
```

For the second bounded W4A16 probe, stop the rollout service and rerun the same three microbenchmark cases at TensorRT optimization level 3. The optimization-level 1 results stay in their original directory.

```bash
timeout 210 .venv-phase2/bin/python -s -m scripts.probe_phase65_w4 \
    --optimization-level 3 --output artifacts/phase65/w4-probe-opt3
```

For the historical reference, substitute `--reference artifacts/phase6` for `--matrix` and omit `--closed`. Generate the SVG with the existing WSL Matplotlib environment. [Phase 6.5 report](PHASE6_5_PARETO_REPORT.md), [walkthrough](learning/PHASE6_5_PARETO_WALKTHROUGH.md)

## Phase 7 gRPC edge backend

Sync the checkout with the file-list workflow above. Work from the repository root on both machines and keep the Phase 5 assets, Phase 6 engine manifest and Phase 6.5 benchmark evidence in their existing locations. Use a free loopback port for the gateway and stop earlier services if they occupy port 8746. The service and simulator retain their separate environments.

```bash
# Jetson. Install the small network wheels in an isolated project directory.
p=.venv-phase2/bin/python
"$p" -m pip install --only-binary=:all: --no-deps \
    --target artifacts/phase7/grpc-deps -r requirements/edge-phase7.txt
export PYTHONPATH="$PWD/artifacts/phase7/grpc-deps"
export HF_HUB_OFFLINE=1
"$p" -m vla_jetson.edge_service --assets artifacts/phase5/assets \
    --engines artifacts/phase6/trt-selective/engines.json
```

`--only-binary=:all:` requires prebuilt ARM64 wheels, and `--no-deps` applies only the three pinned network packages. `PYTHONPATH` adds the isolated directory, and `HF_HUB_OFFLINE=1` prevents the policy loader from fetching a different model. The server starts with neither profile resident. `--triton-port 8800` switches the gateway to a separately running Triton instance.

```bash
# WSL, first terminal. Reuse Windows SSH key authentication.
read -r -p 'Windows OpenSSH destination: ' JETSON_TARGET
p="$HOME/.venvs/vla-phase5/bin/python"
"$p" -m scripts.edge_ssh_bridge --ssh-target "$JETSON_TARGET"
```

On Linux with SSH keys available locally, use `ssh -N -o ExitOnForwardFailure=yes -L 8746:127.0.0.1:8746 "$JETSON_TARGET"` instead. The WSL bridge connects to the same Jetson loopback endpoint through Windows OpenSSH. Keep the tunnel open during the runs.

```bash
# WSL, second terminal.
p="$HOME/.venvs/vla-phase5/bin/python"
export LIBERO_CONFIG_PATH="$HOME/.venvs/vla-phase5/libero-config"
export HF_HUB_OFFLINE=1 MUJOCO_GL=glfw
"$p" -m vla_jetson.edge_client health
"$p" -m vla_jetson.edge_client speed
"$p" -m vla_jetson.edge_client unload
"$p" -m scripts.evaluate_edge --output artifacts/phase7/worker-closed
```

The evaluation script runs two fixed Phase 6.5 cases for each profile and scheduler at horizon four and a 280-step cap. It records videos, step-level actions, timing and Jetson telemetry. A fresh output directory keeps the previous run intact. Before launching a second evaluation, wait for the first to finish or stop its active episode.

```bash
# Jetson, while the gateway is running. This is a separate measurement run.
export PYTHONPATH="$PWD/artifacts/phase7/grpc-deps"
.venv-phase2/bin/python -m scripts.benchmark_edge --board-sampling \
    --output artifacts/phase7/worker-loopback
curl -fsS http://127.0.0.1:8747/metrics
.venv-phase2/bin/python -m unittest discover -s tests -v
```

The benchmark checks the Phase 6.5 observation hashes, replays each validation sample twice per profile, and writes JSON and CSV. Use `scripts.probe_edge_transport` on the Jetson and on a forwarded desktop port with the same `--observation` file to measure two RPC sizes independently of model execution. Run the probe between model measurements. The model repository layout, compatibility checks and container prerequisites are documented separately. [Technical report](PHASE7_EDGE_REPORT.md), [deployment files](../deploy/phase7/README.md)

For the native Triton run, use the approved archive and isolated preflight in the deployment guide. Start the gateway with `--triton-port 8800` after Triton is live. Run the benchmark with a new output directory such as `artifacts/phase7/triton-loopback`. Start the WSL evaluator with `--cases 1 --output artifacts/phase7/triton-closed` to reproduce the four Triton trials. Unload the active profile before switching gateway backends.

To repeat Docker validation, use the pinned image and project-local dependencies in the deployment guide. Select free loopback ports if the native deployment is running. On the Jetson, run `scripts.benchmark_edge` with the Docker gateway port, `--repeats 1 --profiles speed memory --board-sampling` and a fresh output directory. Repeat in the reverse order with another output directory. Each replay ends with neither profile loaded. The follow-up also used the WSL SSH bridge and the synchronous Object case at seed 6501 through the containerized gateway. [Compose instructions](../deploy/phase7/README.md) · [Follow-up results](PHASE7_EDGE_REPORT.md#unload-fix-and-docker-validation)

```powershell
# Windows. Use the OpenSSH target variable from the private workflow above.
ssh -N -o ExitOnForwardFailure=yes -L 127.0.0.1:18746:127.0.0.1:8746 $jetson
```

```powershell
# Windows, second terminal. Use the host clock for the network measurements.
$clientLibs = 'artifacts/phase7/windows-grpc-deps'
py -3.10 -m pip install --only-binary=:all: --no-deps --target $clientLibs -r requirements/edge-phase7.txt
$env:PYTHONPATH = $clientLibs
$fixture = 'artifacts/phase6/inputs/validation/libero_object-2-6-6101/observations/0000.bin'
py -3.10 -m scripts.probe_edge_transport --port 18746 --observation $fixture --output artifacts/phase7/windows-probe.json
py -3.10 -m scripts.benchmark_edge --port 18746 --repeats 1 --output artifacts/phase7/worker-windows-ssh
```

`-N` starts only the tunnel. `ExitOnForwardFailure` stops SSH if the local listener fails to start. The Windows client needs the network wheels and the hashed observation and benchmark reference files. It does not load PyTorch. Copy the two transport probes into a shared directory before generating a public summary.

```bash
python -m scripts.audit_edge_profiles --output artifacts/phase7/phase65-memory-audit.json
python -m scripts.summarize_edge --benchmark artifacts/phase7/worker-loopback \
    --episodes artifacts/phase7/worker-closed --probes artifacts/phase7/network \
    --forward-replay artifacts/phase7/worker-windows-ssh --output artifacts/phase7/summary.json
python -m scripts.summarize_edge --benchmark artifacts/phase7/triton-loopback \
    --episodes artifacts/phase7/triton-closed --cases 1 --probes artifacts/phase7/triton-network \
    --output artifacts/phase7/triton-summary.json
```

## Phase 8 Jetson dashboard

Reuse the Phase 7 Triton archive, policy files, Python environment and gRPC wheels. Sync the Phase 8 source with the Phase 1 procedure above. Keep the SSH destination and token in private local files. A running Phase 7 deployment can use a separate set of loopback ports for validation.

```bash
# Jetson, in the repository root. Create a new token once and keep it private.
mkdir -p artifacts/phase8/state
export EDGE_MONITOR_TOKEN="$PWD/artifacts/phase8/token"
export EDGE_MONITOR_STATE="$PWD/artifacts/phase8/state"
export PYTHONPATH="$PWD/artifacts/phase7/grpc-deps"
(umask 077; set -o noclobber; .venv-phase2/bin/python -c 'import secrets; print(secrets.token_urlsafe(32))' > "$EDGE_MONITOR_TOKEN")
```

`umask 077` restricts the new token file to its owner. `noclobber` protects an existing token if you repeat the command. Copy the file to the WSL client through your authorized private transfer workflow and restrict its permissions there too. Browser sign-in uses username `operator` and the token as the password. Restart the monitor after rotating the token.

```bash
# Native Jetson. Start the Phase 7 Triton process first.
# Terminal 1 starts the gateway. Terminal 2 runs the collector for that same gateway.
.venv-phase2/bin/python -m vla_jetson.edge_service --triton-port 8800 --telemetry
.venv-phase2/bin/python -m vla_jetson.dashboard --token-file "$EDGE_MONITOR_TOKEN" \
    --database "$EDGE_MONITOR_STATE/metrics.sqlite" --cuda-memory
```

The gateway binds its existing gRPC and metrics ports `8746` and `8747`. The monitor polls Triton HTTP `8800` and metrics `8802` by default and listens on `127.0.0.1:8750`. Add `--help` to either module for alternate ports. `--cuda-memory` is optional. It creates a separate CUDA context and enables the CUDA free-memory field. Start from the same repository root and export the same variables in both terminals.

```bash
# Jetson, Docker alternative. Keep the Phase 7 service stopped or use free loopback ports.
export EDGE_PROJECT="$PWD" EDGE_UID="$(id -u)" EDGE_GID="$(id -g)"
export EDGE_TRITON="$PWD/artifacts/phase7/triton-2.49/tritonserver"
docker compose -f deploy/phase7/compose.yaml -f deploy/phase8/compose.yaml \
    up -d --pull never --wait
```

The overlay adds `--telemetry` to the edge service and starts a third service with the existing pinned image and NVIDIA runtime. `--pull never` uses the Phase 7 image already on the Jetson. The dashboard mounts the database directory read-write and the token and telemetry helpers read-only. The model control remains the existing loopback gateway. Use the same two `-f` arguments and any project name you used with `up` when inspecting logs or running `down`. [Phase 7 container prerequisites](../deploy/phase7/README.md)

```bash
# Local OpenSSH client, with a destination loaded from your private settings.
ssh -N -o ExitOnForwardFailure=yes \
    -L 127.0.0.1:8746:127.0.0.1:8746 \
    -L 127.0.0.1:8750:127.0.0.1:8750 "$JETSON_TARGET"
```

Open `http://127.0.0.1:8750/` where the forward is listening. Keep the SSH process open. For WSL with existing Windows keys, run `scripts.edge_ssh_bridge` in two terminals with `--local-port 8746 --remote-port 8746` and `--local-port 8750 --remote-port 8750`. Both use the private `--ssh-target` value. When local ports differ between Windows and WSL, use the respective browser URL and simulator `--dashboard-port`.

```bash
# WSL. Select Speed-first in the browser and wait for Ready.
p="$HOME/.venvs/vla-phase5/bin/python"
export LIBERO_CONFIG_PATH="$HOME/.venvs/vla-phase5/libero-config"
export HF_HUB_OFFLINE=1 MUJOCO_GL=glfw
"$p" -m vla_jetson.libero_rollout --mode grpc --port 8746 \
    --suite libero_object --task-id 0 --init-state 2 --seed 6501 \
    --expect-denoising-steps 5 --expect-runtime trt-selective-graph-expert \
    --execute-actions 4 --max-steps 280 --expect-power-mode 0 \
    --dashboard-port 8750 --dashboard-token artifacts/phase8/token \
    --output artifacts/phase8/object-demo
```

The rollout reuses the Phase 7 LIBERO Object case and refuses a different expected runtime or power mode. The output directory contains the simulator video, step trace and separate board samples. Open a screen recorder on the browser window during the run to capture real progress and hardware charts. A loopback tunnel timeout can omit dashboard updates while the rollout's local trace remains intact.

```bash
# Jetson. Run on an idle test device with a separate, unloaded Triton server.
# The benchmark starts its own gateway and optional dashboard in each block.
export HF_HUB_OFFLINE=1
.venv-phase2/bin/python -m scripts.benchmark_phase8 \
    --triton-port 18810 --triton-metrics-port 18812 \
    --token-file "$EDGE_MONITOR_TOKEN" --output artifacts/phase8/abba-next
PYTHONPATH="$PWD/artifacts/phase7/grpc-deps:$PWD/artifacts/phase6/onnx-deps" \
    .venv-phase2/bin/python -m unittest discover -s tests -v
```

The benchmark requires the 12 archived Phase 6.5 input files, reference actions, and the same observed board mode. Set the `TRITON_HTTP_PORT` and `TRITON_METRICS_PORT` environment variables for the dedicated Triton process. Pick fresh output directories to retain every run. The Python test runner verifies application code without loading a model on the board. [Technical report and artifacts](PHASE8_MONITORING_REPORT.md)
