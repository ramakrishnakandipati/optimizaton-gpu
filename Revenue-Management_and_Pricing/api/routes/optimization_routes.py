from flasgger import swag_from
from flask import Blueprint, jsonify

from api.common import parse, pipeline, records, run_locked, spec
from api.schemas import NetworkRequest, PricingRequest

bp = Blueprint("optimization", __name__)


@bp.post("/optimize/network-rm")
@swag_from(spec("optimization", "DLP, Monte Carlo RLP and MILP: bid prices and LOS controls", NetworkRequest))
def network_rm():
    req = parse(NetworkRequest)
    out = run_locked(lambda: pipeline().optimize_network(req.n_scenarios, req.overbooking_max_pct, req.milp,
                                                         req.sandbox))
    out["bid_prices"], out["los_controls"] = records(out["bid_prices"]), records(out["los_controls"])
    return jsonify(out)


@bp.post("/optimize/dynamic-pricing")
@swag_from(spec("optimization", "Joint QP / NLP room pricing with guardrail diagnostics", PricingRequest))
def dynamic_pricing():
    req = parse(PricingRequest)
    out = run_locked(lambda: pipeline().optimize_pricing(tuple(req.models), req.overrides(), req.sandbox))
    out["rates"] = records(out["rates"])
    return jsonify(out)
