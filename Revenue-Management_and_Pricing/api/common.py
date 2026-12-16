"""Shared state, validation, locking and Swagger helpers for the routes."""
from __future__ import annotations

import json
import threading

from flask import current_app, jsonify, request
from pydantic import BaseModel, ValidationError

from src.pipeline import RMSPipeline, StageError

GPU_LOCK = threading.Lock()          # one GPU job at a time


class Busy(RuntimeError):
    pass


def pipeline() -> RMSPipeline:
    return current_app.config["PIPELINE"]


def parse(model: type[BaseModel]) -> BaseModel:
    return model.model_validate(request.get_json(silent=True) or {})


def run_locked(fn):
    if not GPU_LOCK.acquire(blocking=False):
        raise Busy("another GPU job is running; retry when it finishes")
    try:
        return fn()
    finally:
        GPU_LOCK.release()


def records(df) -> list[dict]:
    """DataFrame -> JSON-safe records (ISO dates)."""
    return json.loads(df.to_json(orient="records", date_format="iso"))


def spec(tag: str, summary: str, body: type[BaseModel] | None = None) -> dict:
    out = {"tags": [tag], "summary": summary, "responses": {
        "200": {"description": "Success"}, "409": {"description": "Earlier stage missing, or GPU busy"},
        "422": {"description": "Validation error"}}}
    if body is not None:
        schema = body.model_json_schema()
        out["parameters"] = [{"name": "body", "in": "body", "required": False, "schema": schema}]
    return out


def register_errors(app):
    @app.errorhandler(ValidationError)
    def invalid(exc):
        return jsonify(error="validation failed", detail=json.loads(exc.json(include_url=False))), 422

    @app.errorhandler(ValueError)
    def bad_value(exc):
        return jsonify(error=str(exc)), 422

    @app.errorhandler(StageError)
    def stage(exc):
        return jsonify(error=str(exc)), 409

    @app.errorhandler(Busy)
    def busy(exc):
        return jsonify(error=str(exc)), 409
