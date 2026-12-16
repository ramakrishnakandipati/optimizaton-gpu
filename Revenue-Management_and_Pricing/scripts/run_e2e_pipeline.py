"""Headless end-to-end run that writes every deliverable under outputs/."""
from __future__ import annotations

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.pipeline import RMSPipeline  # noqa: E402

if __name__ == "__main__":
    result = RMSPipeline().run_all()
    s = result["summary"]
    print(json.dumps({"stage_seconds": s["stage_seconds"], "network": s["network"],
                      "lift": {k: v["lift"] for k, v in s["kpis"].items()},
                      "backends_used": s["backends_used"], "fallbacks": s["fallbacks"]}, indent=2))
    print(f"{len(result['files'])} files written")
