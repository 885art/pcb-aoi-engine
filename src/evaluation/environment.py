"""Record what else the GPU was doing, so every published latency carries its test conditions."""

from __future__ import annotations

import time
from typing import Any


def gpu_snapshot(seconds: float = 2.0) -> dict[str, Any]:
    """Sample the GPU *before* a benchmark starts: any load seen here belongs to other processes."""
    import pynvml

    pynvml.nvmlInit()
    handle = pynvml.nvmlDeviceGetHandleByIndex(0)
    util = []
    end = time.perf_counter() + seconds
    while time.perf_counter() < end:
        util.append(pynvml.nvmlDeviceGetUtilizationRates(handle).gpu)
        time.sleep(0.1)
    name = pynvml.nvmlDeviceGetName(handle)
    return {
        "gpu": name.decode() if isinstance(name, bytes) else name,
        "background_util_mean_pct": round(sum(util) / len(util), 1),
        "background_util_max_pct": max(util),
        "background_memory_mb": round(pynvml.nvmlDeviceGetMemoryInfo(handle).used / 2**20),
        "time": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
