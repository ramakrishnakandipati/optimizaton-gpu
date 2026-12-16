"""Runtime GPU detection with explicit, recorded CPU fallbacks.

Import this module before JAX so that JAX does not preallocate the whole GPU,
which would starve PyTorch, CuPy and cuOpt in the same process.
"""
from __future__ import annotations

import importlib
import os
from functools import lru_cache
from importlib import metadata

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

from src.utils.logger import get_logger  # noqa: E402

_USED: dict[str, str] = {}
_FALLBACKS: list[dict] = []


def _version(*dists: str) -> str | None:
    for d in dists:
        try:
            return metadata.version(d)
        except metadata.PackageNotFoundError:
            continue
    return None


@lru_cache(maxsize=None)
def has(module: str) -> bool:
    try:
        importlib.import_module(module)
        return True
    except Exception as exc:  # noqa: BLE001 - any import failure means "not usable"
        get_logger().warning("backend %s unavailable: %s", module, exc)
        return False


@lru_cache(maxsize=None)
def cuda_available() -> bool:
    if os.environ.get("RMS_FORCE_CPU") == "1":
        return False
    if not has("torch"):
        return False
    import torch

    return torch.cuda.is_available()


def torch_device() -> str:
    return "cuda" if cuda_available() else "cpu"


def array_module():
    """CuPy on GPU, NumPy otherwise."""
    if cuda_available() and has("cupy"):
        import cupy

        return cupy
    import numpy

    return numpy


def to_numpy(a):
    return a.get() if hasattr(a, "get") else a


def dataframe_module():
    if cuda_available() and has("cudf"):
        import cudf

        return cudf
    import pandas

    return pandas


def record_backend(task: str, backend: str) -> None:
    """Remember which backend actually executed a task."""
    _USED[task] = backend


def record_fallback(task: str, wanted: str, used: str, reason: str) -> None:
    _FALLBACKS.append({"task": task, "wanted": wanted, "used": used, "reason": reason[:300]})
    get_logger().warning("FALLBACK %s: %s -> %s (%s)", task, wanted, used, reason)


def backends_used() -> dict:
    return dict(_USED)


def fallbacks() -> list[dict]:
    return list(_FALLBACKS)


def gpu_memory() -> dict:
    if not cuda_available():
        return {}
    import torch

    free, total = torch.cuda.mem_get_info()
    return {"total_gb": round(total / 1e9, 2), "free_gb": round(free / 1e9, 2),
            "used_gb": round((total - free) / 1e9, 2)}


def hardware_report() -> dict:
    info = {
        "cuda_available": cuda_available(),
        "device": torch_device(),
        "vram": gpu_memory(),
        "libraries": {
            "torch": _version("torch"),
            "cupy": _version("cupy-cuda12x", "cupy"),
            "cudf": _version("cudf-cu12", "cudf"),
            "xgboost": _version("xgboost"),
            "cuopt": _version("cuopt-cu12", "cuopt"),
            "cupdlpx": _version("cupdlpx"),
            "mpax": _version("mpax"),
            "jax": _version("jax"),
            "cvxpy": _version("cvxpy"),
        },
        "backends_used": backends_used(),
        "fallbacks": fallbacks(),
    }
    if info["cuda_available"]:
        import torch

        info["gpu_name"] = torch.cuda.get_device_name(0)
        info["cuda_version"] = torch.version.cuda
    return info
