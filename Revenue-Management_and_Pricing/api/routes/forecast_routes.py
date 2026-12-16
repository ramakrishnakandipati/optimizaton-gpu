import numpy as np
from flasgger import swag_from
from flask import Blueprint, jsonify

from api.common import parse, pipeline, run_locked, spec
from api.schemas import PredictRequest, TrainRequest

bp = Blueprint("forecast", __name__)


@bp.post("/forecast/train")
@swag_from(spec("forecast", "Train the three demand models on the GPU", TrainRequest))
def train():
    req = parse(TrainRequest)
    return jsonify(run_locked(lambda: pipeline().train(req.demand_model)))


@bp.post("/forecast/predict")
@swag_from(spec("forecast", "Demand and revenue curves D(p) for a room type and segment", PredictRequest))
def predict():
    req = parse(PredictRequest)
    p = pipeline()
    p._require("forecast", "forecast/train")
    f = p.forecast[(p.forecast.room_type == req.room_type) & (p.forecast.segment == req.segment)]
    if req.date:
        f = f[f.date.astype(str).str.startswith(req.date)]
        if f.empty:
            raise ValueError("date is outside the forecast horizon")
    d0, p0, eps = f.d0.mean(), f.p0.mean(), float(np.average(f.eps, weights=f.d0))
    room = p.cfg["room_types"][req.room_type]
    price = np.linspace(room["min_rate"], room["max_rate"], req.points)
    constant = d0 * (price / p0) ** (-eps)
    linear = np.maximum(d0 * (1 + eps) - d0 * eps / p0 * price, 0)
    return jsonify(price=price.round(2).tolist(), demand_constant_elasticity=constant.round(3).tolist(),
                   demand_linear=linear.round(3).tolist(), revenue=(price * constant).round(2).tolist(),
                   reference_price=round(float(p0), 2), elasticity=round(eps, 3))
