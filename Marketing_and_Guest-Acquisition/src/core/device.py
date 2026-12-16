"""CUDA / CuPy / cuOpt detection, recorded CPU fallbacks and hardware telemetry.

Set HMO_FORCE_CPU=1 to force every component onto the CPU path.
"""
from __future__ import annotations

import importlib
import os
from functools import lru_cache
from importlib import metadata

from src.core.logger import get_logger

_USED: dict[str, str] = {}
_FALLBACKS: list[dict] = []


def _version(*dists: str) -> str | None:
    for dist in dists:
        try:
            return metadata.version(dist)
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


def forced_cpu() -> bool:
    return os.environ.get("HMO_FORCE_CPU") == "1"


def cuda_available() -> bool:
    if forced_cpu() or not has("torch"):
        return False
    import torch

    return torch.cuda.is_available()


def torch_device() -> str:
    return "cuda" if cuda_available() else "cpu"


def cuopt_available() -> bool:
    return cuda_available() and has("cuopt")


def record_backend(task: str, backend: str) -> None:
    """Remember which backend actually executed a task."""
    _USED[task] = backend


def record_fallback(task: str, wanted: str, used: str, reason: str) -> None:
    _FALLBACKS.append({"task": task, "wanted": wanted, "used": used, "reason": reason[:300]})
    get_logger().warning("FALLBACK %s: %s -> %s (%s)", task, wanted, used, reason)


def hardware_report() -> dict:
    gpu = cuda_available()
    info = {
        "cuda_available": gpu,
        "device": torch_device(),
        "gpu_name": None,
        "cuda_version": None,
        "vram_total_gb": None,
        "vram_free_gb": None,
        "libraries": {
            "torch": _version("torch"),
            "cupy": _version("cupy-cuda12x", "cupy"),
            "cuopt": _version("cuopt-cu12", "cuopt"),
            "xgboost": _version("xgboost"),
            "scipy": _version("scipy"),
        },
        "active_backends": {
            "mmm": "torch-cuda" if gpu else "torch-cpu",
            "uplift": "xgboost-cuda" if gpu else "xgboost-cpu",
            "nlp": "torch-cuda augmented Lagrangian" if gpu else "torch-cpu augmented Lagrangian",
            "lp": "torch-cuda PDHG" if gpu else "scipy HiGHS",
        },
        "last_used": dict(_USED),
        "fallbacks": list(_FALLBACKS),
    }
    if gpu:
        import torch

        free, total = torch.cuda.mem_get_info()
        info.update(gpu_name=torch.cuda.get_device_name(0), cuda_version=torch.version.cuda,
                    vram_total_gb=round(total / 1e9, 2), vram_free_gb=round(free / 1e9, 2))
    return info
