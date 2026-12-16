"""Pydantic v2 request and response models."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

RoomType = Literal["STD", "DLX", "STE", "EXEC"]
Segment = Literal["Transient_BAR", "OTA_Retail", "Corporate_Negotiated"]
DemandModel = Literal["pytorch_monotonic_nn", "xgboost_monotonic", "causal_dml"]


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class DataRequest(Strict):
    seed: int | None = Field(None, ge=0, le=2**31 - 1)


class TrainRequest(Strict):
    demand_model: DemandModel = "pytorch_monotonic_nn"


class PredictRequest(Strict):
    room_type: RoomType
    segment: Segment
    date: str | None = Field(None, description="YYYY-MM-DD in the horizon; omit for the horizon average")
    points: int = Field(60, ge=2, le=500)


class NetworkRequest(Strict):
    n_scenarios: int | None = Field(None, ge=1, le=2000)
    overbooking_max_pct: float | None = Field(None, ge=0, le=0.3)
    milp: bool = True
    sandbox: bool = Field(False, description="Return results without replacing pipeline state")


class PricingRequest(Strict):
    models: list[Literal["qp", "nlp"]] = Field(default_factory=lambda: ["qp", "nlp"], min_length=1)
    ladder_gaps: list[float] | None = Field(None, min_length=3, max_length=3)
    competitor_band: list[float] | None = Field(None, min_length=2, max_length=2)
    smoothing_delta: float | None = Field(None, gt=0)
    penalty_competitor: float | None = Field(None, ge=0)
    penalty_smoothing: float | None = Field(None, ge=0)
    sandbox: bool = False

    def overrides(self) -> dict:
        return self.model_dump(exclude={"models", "sandbox"}, exclude_none=True)


class BookingRequest(Strict):
    arrival_date: str = Field(..., description="YYYY-MM-DD inside the optimisation horizon")
    los: int = Field(..., ge=1, le=7)
    room_type: RoomType
    segment: Segment
    rooms: int = Field(1, ge=1, le=50)
    offered_rate: float | None = Field(None, gt=0, description="Nightly rate offered; omit to use the quote")
    commit: bool = Field(False, description="Deduct inventory when the decision is ACCEPT")


class Empty(Strict):
    pass


class BookingResponse(BaseModel):
    decision: Literal["ACCEPT", "FENCE", "UPSELL"]
    room_type: RoomType
    average_rate: float
    total_value: float
    hurdle: float
    committed: bool
    nightly_quotes: dict[str, float]
    trace: list[dict]


class ErrorResponse(BaseModel):
    error: str
    detail: object | None = None

    @model_validator(mode="after")
    def _non_empty(self):
        if not self.error:
            raise ValueError("error message required")
        return self
