import argparse
import ctypes
import hashlib
import os
from pathlib import Path
import re
import sys


# CUdevice_attribute values from the CUDA Driver API.
COMPUTE_CAPABILITY_MAJOR = 75
COMPUTE_CAPABILITY_MINOR = 76


class DlInfo(ctypes.Structure):
    _fields_ = [("filename", ctypes.c_char_p), ("base", ctypes.c_void_p),
                ("symbol", ctypes.c_char_p), ("address", ctypes.c_void_p)]


def loaded_driver_path(driver):
    dladdr = ctypes.CDLL("libdl.so.2").dladdr
    dladdr.argtypes = (ctypes.c_void_p, ctypes.POINTER(DlInfo))
    dladdr.restype = ctypes.c_int
    info = DlInfo()
    if not dladdr(ctypes.cast(driver.cuInit, ctypes.c_void_p), ctypes.byref(info)) or not info.filename:
        raise RuntimeError("Could not locate the runtime libcuda.so.1 driver.")
    loaded = Path(os.fsdecode(info.filename))
    resolved = loaded.resolve(strict=True)
    if "stubs" in loaded.parts or "stubs" in resolved.parts:
        raise RuntimeError(f"The runtime loader selected a CUDA toolkit stub at {loaded}.")
    return resolved


def cuda_call(function, *args):
    result = function(*args)
    if result != 0:
        raise RuntimeError(f"{function.__name__} failed with CUDA driver error {result}.")


def verify_sm75(driver):
    cuda_call(driver.cuInit, 0)
    count = ctypes.c_int()
    cuda_call(driver.cuDeviceGetCount, ctypes.byref(count))
    if count.value != 2:
        raise RuntimeError(f"Expected two visible GPUs for PCIe IPC. CUDA reports {count.value}.")
    for ordinal in range(count.value):
        device, major, minor = ctypes.c_int(), ctypes.c_int(), ctypes.c_int()
        cuda_call(driver.cuDeviceGet, ctypes.byref(device), ordinal)
        cuda_call(driver.cuDeviceGetAttribute, ctypes.byref(major), COMPUTE_CAPABILITY_MAJOR, device)
        cuda_call(driver.cuDeviceGetAttribute, ctypes.byref(minor), COMPUTE_CAPABILITY_MINOR, device)
        capability = (major.value, minor.value)
        if capability != (7, 5):
            raise RuntimeError(f"CUDA device {ordinal} reports SM{major.value}{minor.value}. Expected SM75.")


def prepare_driver_link(cache):
    driver = ctypes.CDLL("libcuda.so.1")
    target = loaded_driver_path(driver)
    print(f"Runtime CUDA driver {target}", file=sys.stderr)
    verify_sm75(driver)
    print("CUDA driver verified two visible SM75 devices.", file=sys.stderr)

    # Keep the link path stable while reusing a successful FlashInfer build.
    key = hashlib.sha256(os.fsencode(target)).hexdigest()[:16]
    directory = cache.resolve() / "cuda-driver-link" / key
    # FlashInfer inserts flags into a Ninja command, so use a literal path token.
    if not re.fullmatch(r"/[A-Za-z0-9_./-]+", str(directory)):
        raise RuntimeError("CUDA build cache path must be a simple absolute Linux path.")
    directory.mkdir(parents=True, exist_ok=True, mode=0o700)
    alias = directory / "libcuda.so"
    try:
        alias.symlink_to(target)
    except FileExistsError:
        if not alias.is_symlink() or alias.resolve(strict=True) != target:
            raise RuntimeError(f"CUDA build alias {alias} points at an unexpected file.")
    print(f"FlashInfer build-only CUDA alias {alias} -> {target}", file=sys.stderr)
    return directory


def main():
    parser = argparse.ArgumentParser(description="Verify the SM75 runtime driver and prepare a CUDA link alias.")
    parser.add_argument("cache", type=Path)
    args = parser.parse_args()
    try:
        print(prepare_driver_link(args.cache))
    except (OSError, RuntimeError, AttributeError) as exc:
        parser.exit(1, f"CUDA driver link setup failed: {exc}\n")


if __name__ == "__main__":
    main()
