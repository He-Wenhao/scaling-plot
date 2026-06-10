"""Minimal pynvml stub for AMD/ROCm.

The benchmark's logger samples GPU utilisation into a side log
(loss/iter_nvml.txt) via NVIDIA's pynvml.  That library is NVIDIA-only and is
not used for the actual scaling measurement (per-epoch wall time / throughput),
so on this AMD MI100 machine we provide a no-op-ish stub.  Memory-used is
backed by real torch.cuda stats; GPU/mem utilisation percentages are reported
as 0 (not queried on this path for AMD).  None of this affects the timed
region or the results CSV.
"""

try:
    import torch as _torch
except Exception:  # pragma: no cover
    _torch = None


def nvmlInit():
    return None


def nvmlShutdown():
    return None


def nvmlDeviceGetHandleByIndex(idx):
    return int(idx)


class _Util:
    __slots__ = ("gpu", "memory")

    def __init__(self, gpu=0, memory=0):
        self.gpu = gpu
        self.memory = memory


class _Mem:
    __slots__ = ("total", "free", "used")

    def __init__(self, used=0, total=0, free=0):
        self.used = used
        self.total = total
        self.free = free


def nvmlDeviceGetUtilizationRates(handle):
    # GPU compute/mem utilisation % not queried for AMD on this path.
    return _Util(gpu=0, memory=0)


def nvmlDeviceGetMemoryInfo(handle):
    used = 0
    total = 0
    if _torch is not None and _torch.cuda.is_available():
        try:
            dev = int(handle)
            used = int(_torch.cuda.memory_allocated(dev))
            total = int(_torch.cuda.get_device_properties(dev).total_memory)
        except Exception:
            pass
    return _Mem(used=used, total=total, free=max(0, total - used))
