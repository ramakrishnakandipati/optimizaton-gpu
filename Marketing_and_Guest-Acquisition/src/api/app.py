"""Flask REST API with Swagger UI at /apidocs."""
from __future__ import annotations

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from flasgger import Swagger  # noqa: E402
from flask import Flask, jsonify, redirect, request  # noqa: E402
from pydantic import ValidationError  # noqa: E402

from src.api.service import Service  # noqa: E402
from src.core.logger import get_logger  # noqa: E402
from src.core.schemas import ClosedLoopRequest, DataRequest, LPRequest, NLPRequest, TrainRequest  # noqa: E402


def _inline(schema: dict) -> dict:
    """Swagger 2 has no anyOf: collapse Pydantic's Optional[...] to the underlying type."""
    props = {}
    for name, field in schema.get("properties", {}).items():
        options = [o for o in field.get("anyOf", [field]) if o.get("type") != "null"]
        keep = {k: v for k, v in options[0].items() if k in ("type", "enum", "minimum", "maximum")}
        if field.get("default") is not None:
            keep["default"] = field["default"]
        props[name] = keep
    return {"type": "object", "properties": props}


def _spec(tag: str, summary: str, model=None, example: dict | None = None) -> dict:
    spec = {"tags": [tag], "summary": summary, "produces": ["application/json"],
            "responses": {"200": {"description": "OK"}}}
    if model is not None:
        schema = _inline(model.model_json_schema())
        schema["example"] = example or {}
        spec["consumes"] = ["application/json"]
        spec["parameters"] = [{"in": "body", "name": "body", "required": False, "schema": schema}]
        spec["responses"]["400"] = {"description": "Invalid payload or infeasible problem"}
    return spec


def create_app(service: Service | None = None) -> Flask:
    from flasgger import swag_from

    service = service or Service()
    app = Flask(__name__)
    app.json.sort_keys = False
    # "auth" must be set: without it flasgger writes Python's None into the page's JavaScript
    Swagger(app, config={**Swagger.DEFAULT_CONFIG, "auth": {}},
            template={"info": {"title": "Hospitality Marketing & Guest Acquisition Optimization API",
                               "version": "1.0",
                               "description": "GPU convex NLP media allocation and large-scale LP offer allocation."}})

    def route(path: str, model, handler, tag, summary, example):
        def view():
            body = request.get_json(silent=True)
            if body is None:
                if request.get_data().strip():
                    return jsonify(error="body is not valid JSON"), 400
                body = {}
            try:
                parsed = model.model_validate(body)
                return jsonify(handler(parsed))
            except ValidationError as exc:
                return jsonify(error="invalid payload", details=exc.errors(include_url=False, include_context=False)), 400
            except ValueError as exc:
                return jsonify(error=str(exc)), 400
            except Exception as exc:  # noqa: BLE001
                get_logger("api").exception("request to %s failed", path)
                return jsonify(error=f"{type(exc).__name__}: {exc}"), 500

        view.__name__ = path.strip("/").replace("/", "_").replace("-", "_")
        app.post(path)(swag_from(_spec(tag, summary, model, example))(view))

    @app.get("/")
    def index():
        return redirect("/apidocs/")

    @app.get("/api/v1/health")
    @swag_from(_spec("system", "Service health, GPU telemetry, active solver backends and model status"))
    def health():
        return jsonify(service.health())

    route("/api/v1/data/generate", DataRequest, service.generate, "data", "Generate the synthetic dataset",
          {"n_properties": 5, "horizon_days": 90, "n_guests": 50000})
    route("/api/v1/ml/train", TrainRequest, service.train, "ml", "Fit Hill/Adstock curves and uplift models", {})
    route("/api/v1/optimize/marketing-nlp", NLPRequest, service.marketing_nlp, "optimize",
          "Convex NLP budget and meta-search bidding optimizer", {"budget": 650000, "roas_min": 3.5})
    route("/api/v1/optimize/offers-lp", LPRequest, service.offers_lp, "optimize",
          "Large-scale LP/MILP personalised offer allocation", {"promo_budget": 200000})
    route("/api/v1/optimize/closed-loop", ClosedLoopRequest, service.closed_loop, "optimize",
          "Integrated end-to-end pipeline; writes CSV deliverables", {"budget": 650000, "promo_budget": 200000})
    return app


if __name__ == "__main__":
    create_app().run(host="127.0.0.1", port=int(os.environ.get("HMO_PORT", "5000")), threaded=True, debug=False)
