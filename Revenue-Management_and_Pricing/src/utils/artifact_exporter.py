"""Central writer for everything under outputs/."""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

from src.utils.logger import ROOT, get_logger


class ArtifactExporter:
    def __init__(self, base: Path | str | None = None):
        self.base = Path(base) if base else ROOT / "outputs"
        self.plots = self.base / "plots"
        self.graphs = self.base / "interactive_graphs"
        self.logs = self.base / "logs"
        self.deliverables = self.base / "deliverables"
        self.models = self.deliverables / "models"
        self.screenshots = self.base / "screenshots"
        for d in (self.plots, self.graphs, self.logs, self.models, self.screenshots):
            d.mkdir(parents=True, exist_ok=True)

    def csv(self, df, name: str) -> Path:
        path = self.deliverables / name
        df.to_csv(path, index=False)
        get_logger().info("wrote %s (%d rows)", path.name, len(df))
        return path

    def json(self, obj, name: str) -> Path:
        path = self.deliverables / name
        payload = {"generated_at": datetime.now().isoformat(timespec="seconds"), **obj}
        path.write_text(json.dumps(payload, indent=2, default=float))
        get_logger().info("wrote %s", path.name)
        return path

    def figure(self, fig, name: str) -> Path:
        import matplotlib.pyplot as plt

        path = self.plots / name
        fig.savefig(path, dpi=300, bbox_inches="tight")
        plt.close(fig)
        get_logger().info("wrote %s", path.name)
        return path

    def html(self, fig, name: str) -> Path:
        path = self.graphs / name
        fig.write_html(path, include_plotlyjs=True, full_html=True)
        get_logger().info("wrote %s", path.name)
        return path
