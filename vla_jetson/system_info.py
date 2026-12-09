"""Collect host information independently of the command-line interface."""

import json
import logging
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys

from .gpu import inspect_gpu

logger = logging.getLogger(__name__)

COMMAND_TIMEOUT = 5
JETPACK_PACKAGES = ("nvidia-jetpack", "nvidia-jetpack-runtime", "nvidia-jetpack-dev")
DPKG_FORMAT = r"${binary:Package}\t${db:Status-Status}\t${Version}\n"
CUDA_PACKAGES = re.compile(r"cuda(?:-toolkit|-runtime|-cudart)?(?:-\d+(?:-\d+)?)?")
TENSORRT_PACKAGES = re.compile(
    r"tensorrt(?:-libs)?|python3-libnvinfer(?:-lean|-dispatch)?|libnvinfer(?:-lean|-dispatch)?\d+"
)
# A distinct exit code separates an absent module from a failed native import.
TENSORRT_NOT_FOUND = 3
TENSORRT_IMPORT_CHECK = f"""\
import importlib.util

if importlib.util.find_spec("tensorrt") is None:
    raise SystemExit({TENSORRT_NOT_FOUND})

import tensorrt

print(tensorrt.__version__)
"""


def _run(command: list[str]) -> subprocess.CompletedProcess[str] | None:
    """Run an optional command without a shell and bound its wait time."""
    logger.debug("Running %s", command[0])
    try:
        return subprocess.run(
            command, capture_output=True, text=True, errors="replace", timeout=COMMAND_TIMEOUT
        )
    except subprocess.TimeoutExpired:
        logger.warning("%s timed out after %s seconds", command[0], COMMAND_TIMEOUT)
    except OSError as error:
        logger.debug("Could not run %s: %s", command[0], error)
    return None


def _read_text(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8", errors="replace").strip("\0 \t\r\n")
    except OSError as error:
        logger.debug("Could not read %s: %s", path, error)
        return ""


def _installed_packages() -> dict[str, str]:
    result = _run(["dpkg-query", "--show", f"--showformat={DPKG_FORMAT}"])
    if result is None or result.returncode != 0:
        return {}

    packages = {}
    for line in result.stdout.splitlines():
        name, _, fields = line.partition("\t")
        status, _, version = fields.partition("\t")
        if name and status == "installed" and version:
            packages[name] = version
    return packages


def _inspect_jetpack(packages: dict[str, str]) -> dict:
    model = _read_text(Path("/proc/device-tree/model"))
    if not model:
        model = _read_text(Path("/sys/firmware/devicetree/base/model"))
    release = _read_text(Path("/etc/nv_tegra_release"))
    return {
        "model": model or None,
        "l4t_release_line": release.splitlines()[0] if release else None,
        "l4t_core_package_version": packages.get("nvidia-l4t-core"),
        "jetpack_packages": {name: packages[name] for name in JETPACK_PACKAGES if name in packages},
    }


def _inspect_cuda(packages: dict[str, str], linux: bool) -> dict:
    nvcc = shutil.which("nvcc")
    if nvcc is None and linux:
        default_nvcc = Path("/usr/local/cuda/bin/nvcc")
        if default_nvcc.is_file():
            nvcc = str(default_nvcc)

    release = None
    if nvcc:
        result = _run([nvcc, "--version"])
        if result is not None and result.returncode == 0:
            match = re.search(r"\brelease (\d+\.\d+)", result.stdout)
            if match:
                release = match[1]

    toolkit_version = None
    if linux:
        metadata = _read_text(Path("/usr/local/cuda/version.json"))
        if metadata:
            try:
                toolkit_version = json.loads(metadata)["cuda"]["version"]
            except (KeyError, TypeError, ValueError):
                logger.debug("Could not read the CUDA version in /usr/local/cuda/version.json")
            if not isinstance(toolkit_version, str):
                toolkit_version = None

    return {
        "nvcc_path": nvcc,
        "nvcc_release": release,
        "default_toolkit_version": toolkit_version,
        "packages": {
            name: version for name, version in packages.items()
            if CUDA_PACKAGES.fullmatch(name.partition(":")[0])
        },
    }


def _inspect_tensorrt(packages: dict[str, str]) -> dict:
    result = _run([sys.executable, "-B", "-c", TENSORRT_IMPORT_CHECK])
    status = "probe_failed"
    version = None
    if result is not None:
        if result.returncode == TENSORRT_NOT_FOUND:
            status = "not_found"
        elif result.returncode == 0 and result.stdout.strip():
            status = "importable"
            version = result.stdout.strip().splitlines()[-1]
        else:
            status = "import_failed"
            logger.warning("TensorRT import check failed (exit %s)", result.returncode)
            logger.debug("TensorRT import subprocess stderr:\n%s", result.stderr.strip())

    return {
        "python_import_status": status,
        "python_binding_version": version,
        "packages": {
            name: version for name, version in packages.items()
            if TENSORRT_PACKAGES.fullmatch(name.partition(":")[0])
        },
    }


def _inspect_ram() -> dict:
    contents = _read_text(Path("/proc/meminfo"))
    sizes = {
        key: int(value) * 1024
        for key, value in re.findall(r"^(MemTotal|MemAvailable):[ \t]+(\d+)[ \t]+kB$", contents, re.M)
    }
    return {
        "source": "/proc/meminfo",
        "total_bytes": sizes.get("MemTotal"),
        "available_bytes": sizes.get("MemAvailable"),
    }


def _inspect_storage(storage_path: Path) -> dict:
    path = storage_path.resolve(strict=True)
    if not path.is_dir():
        raise NotADirectoryError(f"expected a directory: {path}")
    usage = shutil.disk_usage(path)
    return {"path": str(path), "total_bytes": usage.total, "free_bytes": usage.free}


def collect_report(storage_path: Path) -> dict:
    storage = _inspect_storage(storage_path)
    logger.info("Collecting system diagnostics for %s", storage["path"])
    linux = sys.platform.startswith("linux")
    packages = _installed_packages() if linux else {}
    return {
        "system": {
            "os": platform.system(),
            "kernel_release": platform.release(),
            "architecture": platform.machine(),
        },
        "python": {
            "version": platform.python_version(),
            "executable": sys.executable,
            "virtual_environment": sys.prefix != sys.base_prefix,
        },
        "jetson": _inspect_jetpack(packages) if linux else None,
        "cuda": _inspect_cuda(packages, linux),
        "tensorrt": _inspect_tensorrt(packages),
        "gpu": inspect_gpu() if linux else None,
        "ram": _inspect_ram() if linux else None,
        "storage": storage,
    }
