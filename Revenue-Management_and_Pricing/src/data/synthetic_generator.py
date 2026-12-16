"""GPU-vectorised synthetic PMS / OTA / rate-shopper data with KNOWN price elasticities.

Demand is generated as
    E[D] = A(room, segment, lead) * shifter(date) * (price/ref)^-eps * (comp/ref)^cross
and the hotel's historical price rises with the same date shifters, so a naive
price-demand regression is biased. The shifters are observed, which lets DML and
the forecasters recover `eps`.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.utils import gpu_manager as gm
from src.utils.logger import get_logger

# Share of bookings per lead bucket, per segment, and the price multiplier applied that close in
LEAD_SHARE = {
    "Transient_BAR": [0.24, 0.18, 0.20, 0.19, 0.12, 0.07],
    "OTA_Retail": [0.16, 0.15, 0.20, 0.24, 0.16, 0.09],
    "Corporate_Negotiated": [0.12, 0.18, 0.27, 0.25, 0.13, 0.05],
}
LEAD_PRICE = [1.08, 1.05, 1.02, 1.00, 0.96, 0.92]
ROOM_SHARE_ELASTICITY = {"STD": 1.08, "DLX": 1.00, "STE": 0.92, "EXEC": 0.88}


@dataclass
class HotelData:
    demand: pd.DataFrame          # history panel: date x room x segment x lead bucket
    future: pd.DataFrame          # same keys for the horizon, without demand
    reservations: pd.DataFrame    # booking-level PMS extract
    rate_shop: pd.DataFrame       # daily competitor rates per date x room
    truth: pd.DataFrame           # true elasticity per room x segment


def los_distribution(mean_los: float, los_max: int) -> np.ndarray:
    """Truncated geometric length-of-stay mix for LOS 1..los_max."""
    q = 1.0 - 1.0 / mean_los
    p = q ** np.arange(los_max)
    return p / p.sum()


def _calendar(start: str, days: int, seed: int) -> pd.DataFrame:
    dates = pd.date_range(start, periods=days, freq="D")
    doy, dow = dates.dayofyear.values, dates.dayofweek.values
    season = 1.0 + 0.18 * np.sin(2 * np.pi * (doy - 80) / 365.25) + 0.08 * np.cos(4 * np.pi * doy / 365.25)
    dow_factor = np.array([0.90, 0.93, 0.96, 1.02, 1.17, 1.20, 0.82])[dow]
    rng = np.random.default_rng(seed + 7)
    event = np.zeros(days)
    for s in rng.choice(days - 3, size=max(2, days // 22), replace=False):
        event[s:s + rng.integers(2, 4)] = rng.uniform(0.5, 1.0)
    return pd.DataFrame({"date": dates, "dow": dow, "month": dates.month.values, "doy": doy,
                         "season": season, "dow_factor": dow_factor, "event": event})


def generate(cfg: dict, horizon_days: int | None = None) -> HotelData:
    xp = gm.array_module()
    gm.record_backend("data.generation", "cupy" if xp.__name__ == "cupy" else "numpy")
    seed = cfg["seed"]
    hist_days = cfg["calendar"]["history_days"]
    horizon = horizon_days or cfg["calendar"]["horizon_days"]
    rooms, segs = list(cfg["room_types"]), list(cfg["segments"])
    buckets = cfg["demand"]["lead_buckets"]
    cross = cfg["demand"]["competitor_cross_elasticity"]
    cal = _calendar(cfg["calendar"]["history_start"], hist_days + horizon, seed)
    T, R, S, B = len(cal), len(rooms), len(segs), len(buckets)

    rs = xp.random.RandomState(seed)
    season = xp.asarray(cal.season.values)[:, None, None, None]
    dowf = xp.asarray(cal.dow_factor.values)[:, None, None, None]
    event = xp.asarray(cal.event.values)[:, None, None, None]
    shifter = season * dowf * (1.0 + cfg["demand"]["event_uplift"] * event)   # observed demand shifter

    base_rate = xp.asarray([cfg["room_types"][r]["base_rate"] for r in rooms])[None, :, None, None]
    cap = xp.asarray([cfg["room_types"][r]["capacity"] for r in rooms])[None, :, None, None]
    seg_factor = xp.asarray([cfg["segments"][s]["rate_factor"] for s in segs])[None, None, :, None]
    seg_share = xp.asarray([cfg["segments"][s]["share"] for s in segs])[None, None, :, None]
    lead_share = xp.asarray([LEAD_SHARE[s] for s in segs])[None, None, :, :]
    lead_price = xp.asarray(LEAD_PRICE[:B])[None, None, None, :]
    eps = xp.asarray([[cfg["segments"][s]["elasticity"] * ROOM_SHARE_ELASTICITY[r] for s in segs]
                      for r in rooms])[None, :, :, None]

    ref = base_rate * seg_factor * lead_price * shifter ** 0.6           # list price for the date
    comp_day = xp.exp(0.07 * rs.standard_normal((T, R, 1, 1)))
    comp = base_rate * shifter ** 0.6 * comp_day                         # rate-shopper index
    price = ref * xp.exp(cfg["demand"]["price_noise"] * rs.standard_normal((T, R, S, B)))

    base_demand = cap * cfg["demand"]["base_occupancy"] * seg_share * lead_share
    comp_effect = (comp / (base_rate * shifter ** 0.6)) ** cross
    mu = base_demand * shifter * (price / ref) ** (-eps) * comp_effect
    demand = rs.poisson(mu)
    mu_ref = base_demand * shifter * comp_effect                         # hidden ground truth

    idx = np.indices((T, R, S, B)).reshape(4, -1)
    comp_full = xp.broadcast_to(comp, (T, R, S, B))
    ref_full = xp.broadcast_to(ref, (T, R, S, B))
    host = lambda a: gm.to_numpy(a).reshape(-1)
    panel = pd.DataFrame({
        "date": cal.date.values[idx[0]], "day_index": idx[0],
        "room_type": np.asarray(rooms)[idx[1]], "room_idx": idx[1],
        "segment": np.asarray(segs)[idx[2]], "segment_idx": idx[2],
        "lead_bucket": idx[3],
        "lead_days_min": np.asarray([b[0] for b in buckets])[idx[3]],
        "dow": cal.dow.values[idx[0]], "month": cal.month.values[idx[0]], "doy": cal.doy.values[idx[0]],
        "season": cal.season.values[idx[0]], "event": cal.event.values[idx[0]],
        "comp_price": host(comp_full).round(2), "ref_price": host(ref_full).round(2),
        "price": host(price).round(2), "demand": host(demand).astype(int),
        "true_demand_at_ref": host(xp.broadcast_to(mu_ref, (T, R, S, B))),   # evaluation only
    })
    history = panel[panel.day_index < hist_days].reset_index(drop=True)
    future = panel[panel.day_index >= hist_days].drop(columns=["demand", "price"]).reset_index(drop=True)
    future["day_index"] -= hist_days

    truth = pd.DataFrame([{"room_type": r, "segment": s,
                           "true_elasticity": cfg["segments"][s]["elasticity"] * ROOM_SHARE_ELASTICITY[r]}
                          for r in rooms for s in segs])
    reservations = _reservations(cfg, history, seed)
    rate_shop = (panel.groupby(["date", "room_type"], sort=False)["comp_price"].first().reset_index()
                 .rename(columns={"comp_price": "competitor_rate"}))
    get_logger().info("generated %d demand rows, %d reservations (%s)", len(history), len(reservations),
                      gm.backends_used()["data.generation"])
    return HotelData(history, future, reservations, rate_shop, truth)


def _reservations(cfg: dict, history: pd.DataFrame, seed: int) -> pd.DataFrame:
    """Expand room-night demand into individual bookings (arrival, LOS, lead time, cancellation)."""
    segs = list(cfg["segments"])
    los_max = cfg["network"]["los_max"]
    rng = np.random.default_rng(seed + 11)
    mix = [los_distribution(cfg["segments"][s]["mean_los"], los_max) for s in segs]
    mean_los = np.array([(m * np.arange(1, los_max + 1)).sum() for m in mix])
    arrivals = rng.poisson(history.demand.values / mean_los[history.segment_idx.values])
    rows = np.repeat(np.arange(len(history)), arrivals)
    src = history.iloc[rows]
    n = len(src)
    los = np.zeros(n, dtype=int)
    for i, m in enumerate(mix):
        sel = src.segment_idx.values == i
        los[sel] = rng.choice(np.arange(1, los_max + 1), size=sel.sum(), p=m)
    bounds = np.array(cfg["demand"]["lead_buckets"])
    lead = rng.integers(bounds[src.lead_bucket.values, 0], bounds[src.lead_bucket.values, 1] + 1)
    cancel_p = np.array([cfg["demand"]["cancel_rate"][s] for s in segs])[src.segment_idx.values]
    cancel_p = np.clip(cancel_p * (0.6 + 0.8 * np.minimum(lead, 60) / 60), 0, 0.9)
    df = pd.DataFrame({
        "reservation_id": np.char.add("R", np.arange(n).astype(str)),
        "arrival_date": src.date.values, "room_type": src.room_type.values, "segment": src.segment.values,
        "channel": np.where(src.segment.values == "OTA_Retail", "OTA",
                            np.where(src.segment.values == "Transient_BAR", "Direct", "Corporate")),
        "los": los, "lead_days": lead, "rate": src.price.values,
        "cancelled": rng.random(n) < cancel_p,
    })
    df["booking_date"] = df.arrival_date - pd.to_timedelta(df.lead_days, unit="D")
    xdf = gm.dataframe_module()
    if xdf.__name__ == "cudf":
        # summary check on GPU dataframes; the pandas frame stays the exchange format
        g = xdf.from_pandas(df[["segment", "cancelled"]].astype({"cancelled": "int8"}))
        rates = g.groupby("segment").cancelled.mean().to_pandas().to_dict()
        gm.record_backend("data.dataframe", "cudf")
    else:
        rates = df.groupby("segment").cancelled.mean().to_dict()
        gm.record_backend("data.dataframe", "pandas")
    get_logger().info("cancellation rates by segment: %s", {k: round(float(v), 3) for k, v in rates.items()})
    return df
