"""Enumerate GPUs visible to the Linux CUDA driver."""

import ctypes
import logging

logger = logging.getLogger(__name__)

CUDA_SUCCESS = 0
CUDA_ERROR_NO_DEVICE = 100


def _check_result(operation: str, result: int) -> None:
    if result != CUDA_SUCCESS:
        raise RuntimeError(f"{operation} returned CUDA error {result}")


def inspect_gpu() -> dict:
    """Query device ordinals and names without creating a CUDA context."""
    report = {"source": "libcuda.so.1", "status": "unavailable", "devices": []}
    try:
        driver = ctypes.CDLL(report["source"])
        driver.cuInit.argtypes = (ctypes.c_uint,)
        driver.cuDeviceGetCount.argtypes = (ctypes.POINTER(ctypes.c_int),)
        driver.cuDeviceGet.argtypes = (ctypes.POINTER(ctypes.c_int), ctypes.c_int)
        driver.cuDeviceGetName.argtypes = (
            ctypes.POINTER(ctypes.c_char), ctypes.c_int, ctypes.c_int
        )
    except (OSError, AttributeError) as error:
        logger.debug("CUDA driver API unavailable: %s", error)
        return {**report, "detail": str(error)}

    count = ctypes.c_int()
    devices = []
    try:
        result = driver.cuInit(0)
        if result == CUDA_ERROR_NO_DEVICE:
            return {**report, "status": "no_devices"}
        _check_result("cuInit", result)
        _check_result("cuDeviceGetCount", driver.cuDeviceGetCount(ctypes.byref(count)))
        for ordinal in range(count.value):
            device = ctypes.c_int()
            name = ctypes.create_string_buffer(256)
            _check_result("cuDeviceGet", driver.cuDeviceGet(ctypes.byref(device), ordinal))
            _check_result("cuDeviceGetName", driver.cuDeviceGetName(name, len(name), device))
            devices.append({"ordinal": ordinal, "name": name.value.decode("ascii", "replace")})
    except RuntimeError as error:
        logger.warning("GPU enumeration failed: %s", error)
        return {**report, "status": "driver_error", "devices": devices, "detail": str(error)}

    return {**report, "status": "detected" if devices else "no_devices", "devices": devices}
