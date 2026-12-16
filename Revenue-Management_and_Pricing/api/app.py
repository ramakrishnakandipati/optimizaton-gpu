"""Flask application factory with CORS, Swagger UI (/apidocs) and request audit logging."""
from __future__ import annotations

import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from flasgger import Swagger  # noqa: E402
from flask import Flask, g, request  # noqa: E402
from flask_cors import CORS  # noqa: E402

from api.common import register_errors  # noqa: E402
from api.routes import (data_routes, forecast_routes, optimization_routes, simulation_routes,  # noqa: E402
                        system_routes)
from src.pipeline import RMSPipeline  # noqa: E402
from src.utils.logger import get_logger  # noqa: E402

PREFIX = "/api/v1"


def create_app(pipeline: RMSPipeline | None = None) -> Flask:
    app = Flask(__name__)
    app.config["PIPELINE"] = pipeline or RMSPipeline()
    app.json.sort_keys = False
    # only the local Streamlit UI may call the API from a browser
    CORS(app, origins=os.environ.get("RMS_CORS_ORIGINS", "http://localhost:8501,http://127.0.0.1:8501").split(","))
    Swagger(app, template={"info": {"title": "GPU Hospitality Revenue Management API", "version": "1.0"}},
            config={"specs": [{"endpoint": "apispec", "route": "/apispec.json"}], "specs_route": "/apidocs/", "auth": {}},
            merge=True)
    for module in (system_routes, data_routes, forecast_routes, optimization_routes, simulation_routes):
        app.register_blueprint(module.bp, url_prefix=PREFIX)
    register_errors(app)
    access = get_logger("api")

    @app.before_request
    def start_timer():
        g.t0 = time.perf_counter()

    @app.after_request
    def audit(response):
        ms = round(1000 * (time.perf_counter() - g.get("t0", time.perf_counter())), 1)
        access.info("%s %s -> %s %.1fms", request.method, request.path, response.status_code, ms,
                    extra={"data": {"method": request.method, "path": request.path,
                                    "status": response.status_code, "latency_ms": ms}})
        return response

    return app


if __name__ == "__main__":
    # binds to loopback by default: the API has no authentication
    create_app().run(host=os.environ.get("RMS_HOST", "127.0.0.1"), port=int(os.environ.get("RMS_PORT", "5000")),
                     threaded=True)
