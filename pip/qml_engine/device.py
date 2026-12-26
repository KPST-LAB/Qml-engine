# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
"""The GPUs of this machine, asked from the driver (libcuda) without nvidia-smi: Jetson devices answer the same way."""
import ctypes
import os

ATTR_INTEGRATED, ATTR_CC_MAJOR, ATTR_CC_MINOR = 18, 75, 76
DRIVER_MIN = 13000          # cuDriverGetVersion of a driver for CUDA 13


class DeviceError(Exception):
    """no usable GPU: the text says why"""


def gpus():
    """in: none. out: [{name, sm, bytes, free, integrated}] in the driver's order; raises DeviceError"""
    try:
        lib = ctypes.CDLL("libcuda.so.1")
    except OSError:
        raise DeviceError("NVIDIA driver not found (libcuda.so.1)")
    ver = ctypes.c_int()
    if lib.cuInit(0) != 0:
        raise DeviceError("the NVIDIA driver found no GPU")
    lib.cuDriverGetVersion(ctypes.byref(ver))
    if ver.value < DRIVER_MIN:
        raise DeviceError("the NVIDIA driver supports CUDA %d.%d; CUDA 13 needs driver 580 or later"
                          % (ver.value // 1000, ver.value % 1000 // 10))
    n = ctypes.c_int()
    lib.cuDeviceGetCount(ctypes.byref(n))
    out = []
    for i in range(n.value):
        dev, val, size = ctypes.c_int(), ctypes.c_int(), ctypes.c_size_t()
        name = ctypes.create_string_buffer(128)
        lib.cuDeviceGet(ctypes.byref(dev), i)
        lib.cuDeviceGetName(name, 128, dev)
        lib.cuDeviceTotalMem_v2(ctypes.byref(size), dev)

        def attr(a):
            lib.cuDeviceGetAttribute(ctypes.byref(val), a, dev)
            return val.value
        free = ctypes.c_size_t()
        ctx = ctypes.c_void_p()
        if lib.cuDevicePrimaryCtxRetain(ctypes.byref(ctx), dev) == 0:      # what other programs left of the memory
            lib.cuCtxPushCurrent(ctx)
            if lib.cuMemGetInfo_v2(ctypes.byref(free), ctypes.byref(size)) != 0:
                free.value = size.value
            lib.cuCtxPopCurrent(None)
            lib.cuDevicePrimaryCtxRelease_v2(dev)
        out.append({"name": name.value.decode("utf-8", "replace"), "sm": attr(ATTR_CC_MAJOR) * 10 + attr(ATTR_CC_MINOR),
                    "bytes": size.value, "free": free.value or size.value, "integrated": attr(ATTR_INTEGRATED) == 1})
    if not out:
        raise DeviceError("the NVIDIA driver found no GPU")
    return out


def ram_available():
    """in: none. out: bytes of host memory a new program can take: MemAvailable, less when a container limits it"""
    avail = 0
    with open("/proc/meminfo", encoding="ascii") as f:
        for line in f:
            if line.startswith("MemAvailable:"):
                avail = int(line.split()[1]) * 1024
    for d, lim, use, file in (("/sys/fs/cgroup", "memory.max", "memory.current", ("active_file", "inactive_file")),
                              ("/sys/fs/cgroup/memory", "memory.limit_in_bytes", "memory.usage_in_bytes",
                               ("total_active_file", "total_inactive_file"))):
        try:
            with open(os.path.join(d, lim), encoding="ascii") as a, open(os.path.join(d, use), encoding="ascii") as b, \
                    open(os.path.join(d, "memory.stat"), encoding="ascii") as c:
                cache = sum(int(v) for k, v in (line.split() for line in c) if k in file)     # given back under pressure
                avail = min(avail, int(a.read()) - int(b.read()) + cache)
        except (OSError, ValueError):     # no such file, or "max" = no limit
            pass
    return max(avail, 0)


def cpu_count():
    """in: none. out: CPU threads this process may use"""
    return len(os.sched_getaffinity(0))
