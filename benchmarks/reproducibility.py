"""Reproducible benchmark helpers; measurements are descriptive, not guarantees."""

from __future__ import annotations

import platform
import statistics
import sys
import time
from collections.abc import Callable
from typing import Any


def synchronize_device(device: Any) -> None:
    """Synchronize asynchronous accelerators when supported by the device."""
    if getattr(device, "type", None) == "cuda":
        import torch

        torch.cuda.synchronize(device)
    elif getattr(device, "type", None) == "mps":
        import torch

        synchronize = getattr(torch.mps, "synchronize", None)
        if callable(synchronize):
            synchronize()


def measure_repeated(
    operation: Callable[[], Any],
    *,
    warmup: int = 2,
    repeats: int = 7,
    before_sample: Callable[[], None] | None = None,
    after_sample: Callable[[], None] | None = None,
) -> dict[str, float | int]:
    """Run warmups, then collect independent wall-clock samples."""
    if (
        not isinstance(warmup, int)
        or isinstance(warmup, bool)
        or not 0 <= warmup <= 100
    ):
        raise ValueError("warmup must be an integer between 0 and 100")
    if (
        not isinstance(repeats, int)
        or isinstance(repeats, bool)
        or not 2 <= repeats <= 1000
    ):
        raise ValueError("repeats must be an integer between 2 and 1000")
    for _ in range(warmup):
        operation()
    samples: list[float] = []
    for _ in range(repeats):
        if before_sample:
            before_sample()
        started = time.perf_counter()
        operation()
        if after_sample:
            after_sample()
        elapsed = time.perf_counter() - started
        if elapsed <= 0:
            raise RuntimeError("benchmark produced a non-positive duration")
        samples.append(elapsed)
    return {
        "samples": len(samples),
        "min_seconds": min(samples),
        "median_seconds": statistics.median(samples),
        "mean_seconds": statistics.fmean(samples),
        "max_seconds": max(samples),
        "stdev_seconds": statistics.stdev(samples),
    }


def runtime_metadata(torch_module: Any | None = None) -> dict[str, str | None]:
    """Capture enough runtime context to interpret a benchmark result."""
    metadata: dict[str, str | None] = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor() or None,
        "torch": None,
        "cuda": None,
        "mps_available": None,
    }
    if torch_module is not None:
        metadata["torch"] = str(torch_module.__version__)
        metadata["cuda"] = (
            str(torch_module.version.cuda) if torch_module.version.cuda else None
        )
        mps = getattr(getattr(torch_module, "backends", None), "mps", None)
        metadata["mps_available"] = str(bool(mps and mps.is_available()))
    return metadata
