import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
# tests must not overwrite the artifacts in outputs/
os.environ["HMO_OUTPUT_DIR"] = tempfile.mkdtemp(prefix="hmo_test_")

import pytest  # noqa: E402

from src.core.schemas import load_config  # noqa: E402
from src.data.synthetic_generator import generate  # noqa: E402
from src.ml import mmm_saturation, uplift_cate  # noqa: E402

SMALL_DATA = {"n_properties": 2, "horizon_days": 21, "history_days": 240, "n_guests": 3000, "n_campaign": 16000}


def small_config() -> dict:
    cfg = load_config()
    cfg["data"].update(SMALL_DATA)
    cfg["mmm"].update(epochs=600, starts=6)
    cfg["uplift"].update(n_estimators=100)
    cfg["nlp"]["budget"] = 60_000
    cfg["lp"]["promo_budget"] = 12_000
    return cfg


@pytest.fixture(scope="session")
def cfg():
    return small_config()


@pytest.fixture(scope="session")
def ds(cfg):
    return generate(cfg)


@pytest.fixture(scope="session")
def mmm(ds, cfg):
    return mmm_saturation.fit(ds, cfg)


@pytest.fixture(scope="session")
def uplift(ds, cfg):
    return uplift_cate.fit(ds, cfg)
