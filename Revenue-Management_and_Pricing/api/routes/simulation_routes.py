from flasgger import swag_from
from flask import Blueprint, jsonify

from api.common import parse, pipeline, run_locked, spec
from api.schemas import BookingRequest, BookingResponse, Empty

bp = Blueprint("simulation", __name__)


@bp.post("/simulate/booking-request")
@swag_from(spec("simulation", "Evaluate a booking request: ACCEPT, FENCE or UPSELL", BookingRequest))
def booking():
    req = parse(BookingRequest)
    result = run_locked(lambda: pipeline().simulate_booking(**req.model_dump()))
    return jsonify(BookingResponse.model_validate(result).model_dump())


@bp.post("/pipeline/run-all")
@swag_from(spec("simulation", "Run every stage and write all outputs/ deliverables", Empty))
def run_all():
    parse(Empty)
    return jsonify(run_locked(lambda: pipeline().run_all()))
