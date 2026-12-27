"""Pure-Python layer-selection rules for mixed precision (no TensorRT import, CPU-CI safe)."""

from __future__ import annotations

import re
from collections.abc import Iterable

_MODULE_RE = re.compile(r"/model\.(\d+)/")


def module_index(layer_name: str) -> int | None:
    """Return N for a layer whose ONNX name contains `/model.N/`, else None."""
    match = _MODULE_RE.search(layer_name)
    return int(match.group(1)) if match else None


def head_index(layer_names: Iterable[str]) -> int:
    """The Detect head is the highest-numbered `/model.N/` module."""
    indices = [i for name in layer_names if (i := module_index(name)) is not None]
    if not indices:
        raise ValueError("No '/model.N/' layer names found; cannot locate the Detect head.")
    return max(indices)


def head_guard_precision(layer_name: str, is_activation: bool, head: int) -> str | None:
    """Replicate Ultralytics' default INT8 head protection.

    Class-score Sigmoids stay FP32, and the last conv of each head branch plus the DFL conv stay
    FP16. Everything else in the head is still eligible for INT8.
    """
    if module_index(layer_name) != head:
        return None
    if is_activation and "sigmoid" in layer_name.lower():
        return "fp32"
    if layer_name.endswith("/Conv") and ("/conv/" not in layer_name or "/dfl/" in layer_name):
        return "fp16"
    return None
