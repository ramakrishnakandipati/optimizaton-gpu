from flasgger import swag_from
from flask import Blueprint, jsonify

from api.common import parse, pipeline, run_locked, spec
from api.schemas import DataRequest

bp = Blueprint("data", __name__)


@bp.post("/data/generate")
@swag_from(spec("data", "Generate synthetic PMS, OTA and rate-shopper data", DataRequest))
def generate():
    req = parse(DataRequest)
    return jsonify(run_locked(lambda: pipeline().generate_data(req.seed)))
