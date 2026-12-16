import copy
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest  # noqa: E402

from src.pipeline import RMSPipeline, load_config  # noqa: E402
from src.utils.artifact_exporter import ArtifactExporter  # noqa: E402


@pytest.fixture(scope="session")
def small_cfg():
    cfg = copy.deepcopy(load_config())
    cfg["calendar"].update(history_days=240, horizon_days=21)
    cfg["forecast"].update(xgb_rounds=200, nn_epochs=400)
    cfg["network"].update(n_scenarios=40, scenario_batch=20, milp_time_limit=15)
    return cfg


@pytest.fixture(scope="session")
def pipe(small_cfg, tmp_path_factory):
    """A pipeline run once on a small problem; outputs go to a temporary directory."""
    p = RMSPipeline(copy.deepcopy(small_cfg), ArtifactExporter(tmp_path_factory.mktemp("outputs")))
    p.generate_data()
    p.train()
    p.optimize_network()
    p.optimize_pricing()
    return p
