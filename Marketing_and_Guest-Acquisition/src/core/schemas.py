"""Pydantic validation for API payloads, and configuration loading."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from src.core.logger import ROOT

CONFIG_PATH = ROOT / "config" / "default_config.yaml"


@lru_cache(maxsize=4)
def _read(path: str) -> str:
    return Path(path).read_text()


def load_config(path: Path = CONFIG_PATH) -> dict:
    return yaml.safe_load(_read(str(path)))  # a fresh copy on every call


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class DataRequest(Strict):
    n_properties: int | None = Field(None, ge=1, le=50)
    horizon_days: int | None = Field(None, ge=7, le=180)
    history_days: int | None = Field(None, ge=60, le=1095)
    n_guests: int | None = Field(None, ge=100, le=500_000)
    n_campaign: int | None = Field(None, ge=2_000, le=500_000)
    seed: int | None = Field(None, ge=0)


class TrainRequest(Strict):
    mmm_epochs: int | None = Field(None, ge=100, le=10_000)
    uplift_rounds: int | None = Field(None, ge=20, le=2_000)


class NLPRequest(Strict):
    budget: float | None = Field(None, gt=0)
    roas_min: float | None = Field(None, ge=0, le=50)
    lower_frac: float | None = Field(None, ge=0.01, le=1.0)
    upper_frac: float | None = Field(None, ge=1.0, le=10.0)
    backend: Literal["auto", "cuda", "cpu", "scipy"] = "auto"
    benchmark: bool = False
    include_plan: bool = False

    @model_validator(mode="after")
    def bounds_ordered(self):
        if self.lower_frac and self.upper_frac and self.lower_frac >= self.upper_frac:
            raise ValueError("lower_frac must be below upper_frac")
        return self


class LPRequest(Strict):
    promo_budget: float | None = Field(None, ge=0)
    deluxe_cap_scale: float = Field(1.0, ge=0, le=20)
    suite_cap_scale: float = Field(1.0, ge=0, le=20)
    backend: Literal["auto", "pdhg", "cuopt", "highs"] = "auto"
    benchmark: bool = False
    include_assignments: bool = False


class ClosedLoopRequest(Strict):
    budget: float | None = Field(None, gt=0)
    roas_min: float | None = Field(None, ge=0, le=50)
    promo_budget: float | None = Field(None, ge=0)
    max_rounds: int | None = Field(None, ge=1, le=10)
