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
