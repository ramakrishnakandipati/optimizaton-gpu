"""End-to-end tests of the Flask API on a small dataset."""
from pathlib import Path

import pytest

from conftest import SMALL_DATA, small_config
from src.api.app import create_app
from src.api.service import Service
from src.core import device as dev
from src.viz.figures import BACKEND_COLORS, backend_label, benchmark_bars


@pytest.fixture(scope="module")
def client():
    c = create_app(Service(small_config())).test_client()
    r = c.post("/api/v1/data/generate", json={**SMALL_DATA, "seed": 7})
    assert r.status_code == 200, r.get_json()
    assert r.get_json()["scale"]["guests"] == SMALL_DATA["n_guests"]
    r = c.post("/api/v1/ml/train", json={})
    assert r.status_code == 200, r.get_json()
    return c


def test_health_reports_hardware_and_models(client):
    body = client.get("/api/v1/health").get_json()
    assert body["status"] == "ok"
    assert body["models"] == {"mmm": True, "uplift": True}
    assert body["hardware"]["cuda_available"] == dev.cuda_available()


def test_marketing_nlp(client):
    body = client.post("/api/v1/optimize/marketing-nlp",
                       json={"budget": 60000, "roas_min": 2.0, "include_plan": True, "benchmark": True}).get_json()
    assert body["status"] == "optimal"
    assert max(body["violation"].values()) <= 1e-4
    assert body["spend"] <= 60000 * (1 + 1e-4)
    assert len(body["plan"]) == 4 * 2 * 21
    assert body["shadow_prices"]["budget"] >= 0
    assert len(body["benchmark"]) == 2
    assert all(0.3 <= row["bid_multiplier"] <= 2.0 for row in body["plan"])


def test_offers_lp(client):
    body = client.post("/api/v1/optimize/offers-lp",
                       json={"promo_budget": 12000, "include_assignments": True}).get_json()
    assert max(body["violation"].values()) <= 1e-4
    assert body["expected_cost"] <= 12000 + 1e-4
    assert len(body["assignments"]) == sum(o["guests"] for o in body["offers"] if o["offer"] != "No Offer")
    assert len({a["guest_id"] for a in body["assignments"]}) == len(body["assignments"])
    assert [t["room_tier"] for t in body["shadow_prices"]["tiers"]] == ["Deluxe", "Oceanfront Suite"]
    assert body["audit"]["cannibalization_savings"] > 0


def test_closed_loop_writes_deliverables(client):
    r = client.post("/api/v1/optimize/closed-loop", json={"budget": 60000, "promo_budget": 12000})
    assert r.status_code == 200, r.get_json()
    body = r.get_json()
    assert body["rounds"] and body["kpis"]["incremental_room_revenue"] > 0
    assert all(Path(p).stat().st_size > 0 for p in body["files"].values())
    assert {row["problem"] for row in body["benchmark"]} == {"Marketing NLP", "Offer LP"}
    # every backend that ran must have a label and colour, or it silently disappears from the chart
    assert all(backend_label(row["backend"]) in BACKEND_COLORS for row in body["benchmark"])
    drawn = sum(len(trace.x) for trace in benchmark_bars(body["benchmark"]).data)
    assert drawn == len(body["benchmark"])
    flows = body["flow"]["flows"]
    assert [f["key"] for f in flows] == ["media", "offers", "overall"]
    for stage in (s for f in flows for s in f["stages"]):
        assert stage["metrics"] and len(stage["examples"]) >= 2, stage["key"]
        assert all(e["values"] for e in stage["examples"])
    assert (Path(body["files"]["bid_sheet"]).parent / "e2e_flow.json").stat().st_size > 0


@pytest.mark.parametrize("path,payload", [
    ("/api/v1/optimize/marketing-nlp", {"budget": -5}),
    ("/api/v1/optimize/marketing-nlp", {"budgt": 1000}),
    ("/api/v1/optimize/marketing-nlp", {"budget": 10}),          # below the pacing floors
    ("/api/v1/optimize/offers-lp", {"backend": "quantum"}),
    ("/api/v1/data/generate", {"n_guests": 1}),
])
def test_bad_requests_get_400(client, path, payload):
    r = client.post(path, json=payload)
    assert r.status_code == 400, r.get_json()
    assert r.get_json()["error"]


def test_malformed_json_gets_400(client):
    r = client.post("/api/v1/optimize/offers-lp", data="{not json", content_type="application/json")
    assert r.status_code == 400


def test_swagger_documents_every_endpoint(client):
    spec = client.get("/apispec_1.json").get_json()
    assert set(spec["paths"]) == {"/api/v1/health", "/api/v1/data/generate", "/api/v1/ml/train",
                                  "/api/v1/optimize/marketing-nlp", "/api/v1/optimize/offers-lp",
                                  "/api/v1/optimize/closed-loop"}
    assert client.get("/apidocs/").status_code == 200


def test_forced_cpu_mode(client, monkeypatch):
    monkeypatch.setenv("HMO_FORCE_CPU", "1")
    assert client.get("/api/v1/health").get_json()["hardware"]["device"] == "cpu"
    media = client.post("/api/v1/optimize/marketing-nlp", json={}).get_json()
    offers = client.post("/api/v1/optimize/offers-lp", json={}).get_json()
    assert media["backend"] == "torch-cpu"
    assert offers["backend"] == "scipy-highs"
    assert max(offers["violation"].values()) <= 1e-4
