"""Test report assembly with simulated Jetson inputs and exercise the CLI."""

import ctypes
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from vla_jetson import system_info
from vla_jetson.gpu import inspect_gpu


class SystemInfoTests(unittest.TestCase):
    def test_report_keeps_package_versions_and_runtime_checks_distinct(self):
        package_rows = (
            "nvidia-jetpack-runtime\tinstalled\t6.2.1-b38\n"
            "nvidia-l4t-core\tinstalled\t36.4.4-1\n"
            "cuda-cudart-12-6\tinstalled\t12.6.77-1\n"
            "libnvinfer10:arm64\tinstalled\t10.3.0-1+cuda12.5\n"
            "nvidia-jetpack\tconfig-files\t6.1-b1\n"
        )
        files = {
            Path("/sys/firmware/devicetree/base/model"): "NVIDIA Jetson Orin NX",
            Path("/etc/nv_tegra_release"): "# R36 (release), REVISION: 4.4\nfixture",
            Path("/usr/local/cuda/version.json"): '{"cuda": {"version": "12.6.0"}}',
            Path("/proc/meminfo"): "MemTotal: 16384000 kB\nMemAvailable: 8192000 kB",
        }
        gpu = {"status": "detected", "devices": [{"ordinal": 0, "name": "Orin"}]}

        def run(command):
            if command[0] == "dpkg-query":
                return subprocess.CompletedProcess(command, 0, package_rows, "")
            if command == ["/custom/bin/nvcc", "--version"]:
                return subprocess.CompletedProcess(command, 0, "CUDA compilation tools, release 12.8", "")
            self.assertEqual(command[:3], [sys.executable, "-B", "-c"])
            return subprocess.CompletedProcess(command, system_info.TENSORRT_NOT_FOUND, "", "")

        with (
            tempfile.TemporaryDirectory() as directory,
            patch.object(system_info.sys, "platform", "linux"),
            patch.object(system_info, "_run", side_effect=run),
            patch.object(system_info, "_read_text", side_effect=lambda path: files.get(path, "")),
            patch.object(system_info.shutil, "which", return_value="/custom/bin/nvcc"),
            patch.object(system_info, "inspect_gpu", return_value=gpu),
        ):
            report = system_info.collect_report(Path(directory))

        self.assertEqual(report["jetson"], {
            "model": "NVIDIA Jetson Orin NX",
            "l4t_release_line": "# R36 (release), REVISION: 4.4",
            "l4t_core_package_version": "36.4.4-1",
            "jetpack_packages": {"nvidia-jetpack-runtime": "6.2.1-b38"},
        })
        self.assertEqual(report["cuda"]["nvcc_release"], "12.8")
        self.assertEqual(report["cuda"]["default_toolkit_version"], "12.6.0")
        self.assertEqual(report["cuda"]["packages"], {"cuda-cudart-12-6": "12.6.77-1"})
        self.assertEqual(report["tensorrt"]["packages"], {"libnvinfer10:arm64": "10.3.0-1+cuda12.5"})
        self.assertEqual(report["tensorrt"]["python_import_status"], "not_found")
        self.assertIsNone(report["tensorrt"]["python_binding_version"])
        self.assertEqual(report["ram"]["available_bytes"], 8192000 * 1024)
        self.assertEqual(report["ram"]["total_bytes"], 16384000 * 1024)
        self.assertEqual(report["gpu"], gpu)

    def test_tensorrt_import_check_distinguishes_failure_from_success(self):
        cases = (
            (0, "10.3.0\n", "importable", "10.3.0"),
            (1, "", "import_failed", None),
        )
        for returncode, stdout, status, version in cases:
            with self.subTest(status=status), patch.object(system_info, "_run") as run:
                run.return_value = subprocess.CompletedProcess([], returncode, stdout, "")
                with patch.object(system_info.logger, "warning"):
                    report = system_info._inspect_tensorrt({})
                self.assertEqual(report["python_import_status"], status)
                self.assertEqual(report["python_binding_version"], version)

    def test_optional_command_timeout_is_logged(self):
        command = ["nvcc", "--version"]
        timeout = subprocess.TimeoutExpired(command, system_info.COMMAND_TIMEOUT)
        with patch.object(system_info.subprocess, "run", side_effect=timeout):
            with self.assertLogs(system_info.logger, "WARNING") as logs:
                self.assertIsNone(system_info._run(command))
        self.assertIn("nvcc timed out", logs.output[0])

    def test_ram_availability_missing_is_null(self):
        with patch.object(system_info, "_read_text", return_value="MemTotal: 1024 kB"):
            report = system_info._inspect_ram()
        self.assertEqual(report["total_bytes"], 1048576)
        self.assertIsNone(report["available_bytes"])


class GpuTests(unittest.TestCase):
    def test_names_cuda_visible_devices(self):
        with patch("vla_jetson.gpu.ctypes.CDLL") as load:
            driver = load.return_value
            driver.cuInit.return_value = 0

            def get_count(pointer):
                ctypes.cast(pointer, ctypes.POINTER(ctypes.c_int))[0] = 1
                return 0

            def get_device(pointer, ordinal):
                self.assertEqual(ordinal, 0)
                ctypes.cast(pointer, ctypes.POINTER(ctypes.c_int))[0] = 42
                return 0

            def get_name(buffer, length, device):
                self.assertEqual(device.value, 42)
                self.assertGreater(length, len(b"Orin"))
                buffer.value = b"Orin"
                return 0

            driver.cuDeviceGetCount.side_effect = get_count
            driver.cuDeviceGet.side_effect = get_device
            driver.cuDeviceGetName.side_effect = get_name
            report = inspect_gpu()

        self.assertEqual(report["status"], "detected")
        self.assertEqual(report["devices"], [{"ordinal": 0, "name": "Orin"}])

    def test_missing_driver_returns_unavailable(self):
        with patch("vla_jetson.gpu.ctypes.CDLL", side_effect=OSError("missing library")):
            report = inspect_gpu()
        self.assertEqual(report["status"], "unavailable")
        self.assertEqual(report["devices"], [])


class CliTests(unittest.TestCase):
    def test_report_is_json_and_logs_use_stderr(self):
        with tempfile.TemporaryDirectory() as directory:
            result = subprocess.run(
                [sys.executable, "-m", "vla_jetson.diagnostics", "--storage-path", directory],
                capture_output=True, text=True, timeout=30,
            )
            expected_path = Path(directory).resolve()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("INFO vla_jetson.system_info", result.stderr)
        report = json.loads(result.stdout)
        self.assertEqual(Path(report["storage"]["path"]), expected_path)
        self.assertGreater(report["storage"]["total_bytes"], 0)
        self.assertEqual(report["python"]["executable"], sys.executable)

    def test_invalid_storage_path_fails_without_a_partial_report(self):
        with tempfile.TemporaryDirectory() as directory:
            missing = Path(directory) / "missing"
            result = subprocess.run(
                [sys.executable, "-m", "vla_jetson.diagnostics", "--storage-path", str(missing)],
                capture_output=True, text=True, timeout=30,
            )
        self.assertEqual(result.returncode, 2)
        self.assertEqual(result.stdout, "")
        self.assertIn("cannot inspect storage", result.stderr)
