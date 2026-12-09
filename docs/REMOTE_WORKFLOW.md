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

## Run on the board

Use `ssh $jetson` to open a remote shell and change to the remote project directory with `cd`. If there is no project virtual environment yet, run `python3 -m venv --without-pip .venv` to create one from the existing system Python without bootstrapping pip. Run the diagnostics and tests through that interpreter. `mkdir -p` creates the output directory if needed. `>` saves the JSON and `2>` saves the debug log. The `unittest` invocation discovers the repository's current tests and prints each result.

```bash
mkdir -p artifacts
.venv/bin/python -m vla_jetson.diagnostics --storage-path . --log-level DEBUG \
    > artifacts/phase1-jetson.json 2> artifacts/phase1-jetson-diagnostics.log
.venv/bin/python -m unittest discover -s tests -v
```

Cross-check the output with the native commands in the [README](../README.md#read-and-verify-the-diagnostic). On this board, the absolute compiler path worked in SSH sessions and only system Python could see the installed TensorRT bindings. The observed versions and the reasons for those differences are in the [physical validation report](PHASE1_JETSON_REPORT.md).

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
