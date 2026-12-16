import copy

import pytest

from api.app import create_app
from src.pipeline import RMSPipeline
from src.utils.artifact_exporter import ArtifactExporter


@pytest.fixture(scope="module")
def client(small_cfg, tmp_path_factory):
    pipeline = RMSPipeline(copy.deepcopy(small_cfg), ArtifactExporter(tmp_path_factory.mktemp("api")))
    return create_app(pipeline).test_client()


def test_health_hardware_and_swagger(client):
    assert client.get("/api/v1/health").get_json()["status"] == "ok"
    assert "cuda_available" in client.get("/api/v1/system/hardware").get_json()
    paths = client.get("/apispec.json").get_json()["paths"]
    for path in ("/api/v1/data/generate", "/api/v1/forecast/train", "/api/v1/optimize/network-rm",
                 "/api/v1/optimize/dynamic-pricing", "/api/v1/simulate/booking-request", "/api/v1/pipeline/run-all"):
        assert path in paths
    assert client.get("/apidocs/").status_code == 200


def test_stage_order_and_validation(client):
    assert client.post("/api/v1/forecast/train", json={}).status_code == 409
    assert client.post("/api/v1/data/generate", json={"seed": -1}).status_code == 422
    assert client.post("/api/v1/data/generate", json={"unknown": 1}).status_code == 422


def test_full_flow_and_booking_contract(client):
    assert client.post("/api/v1/data/generate", json={}).status_code == 200
    assert client.post("/api/v1/forecast/train", json={}).status_code == 200
    curve = client.post("/api/v1/forecast/predict", json={"room_type": "STD", "segment": "OTA_Retail"}).get_json()
    assert curve["demand_constant_elasticity"] == sorted(curve["demand_constant_elasticity"], reverse=True)
    net = client.post("/api/v1/optimize/network-rm", json={"milp": False}).get_json()
    assert min(row["bid_price"] for row in net["bid_prices"]) >= 0
    priced = client.post("/api/v1/optimize/dynamic-pricing", json={}).get_json()
    assert priced["nlp"]["diagnostics"]["hard_violations"]["parity"] == 0

    day = sorted({row["date"][:10] for row in priced["rates"]})[18]     # far out: mostly unsold
    body = {"arrival_date": day, "los": 2, "room_type": "STD", "segment": "Transient_BAR"}
    ok = client.post("/api/v1/simulate/booking-request", json={**body, "offered_rate": 5000}).get_json()
    assert ok["decision"] == "ACCEPT" and len(ok["nightly_quotes"]) == 2 and ok["trace"]
    low = client.post("/api/v1/simulate/booking-request", json={**body, "offered_rate": 0.01}).get_json()
    assert low["decision"] in ("FENCE", "UPSELL")
    huge = client.post("/api/v1/simulate/booking-request", json={**body, "rooms": 50, "commit": True}).get_json()
    assert huge["committed"] == (huge["decision"] == "ACCEPT")
    bad = client.post("/api/v1/simulate/booking-request", json={**body, "arrival_date": "1999-01-01"})
    assert bad.status_code == 422


def test_sandbox_does_not_replace_state(client):
    before = client.get("/api/v1/results/summary").get_json()["rates"]
    r = client.post("/api/v1/optimize/dynamic-pricing", json={"sandbox": True, "smoothing_delta": 10})
    assert r.status_code == 200
    assert client.get("/api/v1/results/summary").get_json()["rates"] == before


def test_end_to_end_flow_has_two_examples_at_every_stage(client):
    stages = client.get("/api/v1/results/flow").get_json()["stages"]
    assert [s["key"] for s in stages] == ["data", "forecast", "network", "pricing", "booking", "overall"]
    for stage in stages:
        assert len(stage["examples"]) >= 2 and stage["metrics"], stage["key"]
        fields = {tuple(e["values"]) for e in stage["examples"]}
        assert len(fields) == 1, stage["key"]                      # examples are comparable side by side
    decisions = [e["values"]["Decision"] for e in stages[4]["examples"]]
    assert decisions[0] == "ACCEPT" and set(decisions[1:]) <= {"UPSELL", "FENCE"}

