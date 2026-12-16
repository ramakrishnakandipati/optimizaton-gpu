from flasgger import swag_from
from flask import Blueprint, jsonify

from api.common import pipeline, records, run_locked, spec
from src.flow import build_flow
from src.utils import gpu_manager as gm

bp = Blueprint("system", __name__)


@bp.get("/health")
@swag_from(spec("system", "Liveness and pipeline stage status"))
def health():
    p = pipeline()
    return jsonify(status="ok", cuda=gm.cuda_available(), stages={
        "data": p.data is not None, "forecast": p.forecast is not None, "network": p.rlp is not None,
        "pricing": p.nlp is not None})


@bp.get("/system/hardware")
@swag_from(spec("system", "CUDA, cuOpt, cuPDLPx and VRAM diagnostics, backends actually used"))
def hardware():
    return jsonify(gm.hardware_report())


@bp.get("/results/summary")
@swag_from(spec("system", "Executive KPI summary of the current pipeline state"))
def summary():
    p = pipeline()
    return jsonify(p.summary() | {"rates": records(p.rate_table(p.problem, {
        m: r for m, r in (("qp", p.qp), ("nlp", p.nlp)) if r}))})


@bp.get("/results/network")
@swag_from(spec("system", "Current bid prices and LOS controls"))
def network():
    p = pipeline()
    p._require("rlp", "optimize/network-rm")
    return jsonify(bid_prices=records(p.net.bid_price_table(p.rlp, p.dlp)),
                   los_controls=records(p.net.los_controls(p.rlp["bid_prices"])))


@bp.get("/results/flow")
@swag_from(spec("system", "End-to-end walkthrough: stage metrics and worked examples"))
def flow():
    return jsonify(run_locked(lambda: build_flow(pipeline())))
