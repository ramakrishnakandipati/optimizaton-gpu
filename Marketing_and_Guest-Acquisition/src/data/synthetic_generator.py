"""Deterministic synthetic hospitality world: inventory, media history, guests and a randomized campaign.

Columns and arrays prefixed `true_` are ground truth. They are used to score models and
decisions, never as model inputs.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

FEATURES = ["loyalty_tier", "lead_time", "los", "hist_spend", "propensity", "room_type",
            "spa_affinity", "price_sensitivity", "email_engagement", "property_id"]
TIERS = ["Member", "Silver", "Gold", "Platinum"]
ROOM_TYPES = ["Standard", "Deluxe"]
SEGMENTS = ["Sure Thing", "Persuadable", "Lost Cause"]


@dataclass
class Dataset:
    inventory: pd.DataFrame      # one row per property x stay night, ordered (property, day)
    media: pd.DataFrame          # history: one row per channel x property x day, same order
    guests: pd.DataFrame         # upcoming reservations to be offered something
    campaign: pd.DataFrame       # randomized history: guests + arm + outcome
    meta: dict

    def cube(self, column: str) -> np.ndarray:
        """History column as (channel, property, day)."""
        m = self.meta
        return self.media[column].to_numpy().reshape(m["n_channels"], m["n_properties"], m["history_days"])

    def grid(self, column: str) -> np.ndarray:
        """Inventory column as (property, stay night)."""
        m = self.meta
        return self.inventory[column].to_numpy().reshape(m["n_properties"], m["horizon_days"])


def adstock(x: np.ndarray, lam: float, init=0.0) -> np.ndarray:
    out = np.empty_like(x, dtype=float)
    carry = np.broadcast_to(init, x.shape[:-1]).astype(float)
    for t in range(x.shape[-1]):
        carry = x[..., t] + lam * carry
        out[..., t] = carry
    return out


def hill(a, gamma, kappa):
    ag = np.power(a, gamma)
    return ag / (ag + kappa ** gamma)


def _demand(day: np.ndarray) -> np.ndarray:
    return 1 + 0.18 * np.sin(2 * np.pi * day / 365) + 0.08 * np.isin(day % 7, [4, 5])


def _properties(cfg: dict) -> list[dict]:
    base, n = cfg["properties"], cfg["data"]["n_properties"]
    return [dict(base[i % len(base)], name=base[i % len(base)]["name"] + (f" {i // len(base) + 1}" if i >= len(base) else ""))
            for i in range(n)]


def _inventory(cfg, props, rng) -> pd.DataFrame:
    H = cfg["data"]["horizon_days"]
    day = np.arange(H)
    season = _demand(day + cfg["data"]["history_days"])
    frames = []
    for p, prop in enumerate(props):
        occ = 0.68 + 0.35 * (season - 1) + 0.13 * np.sin(2 * np.pi * (day + 17 * p) / 43) + rng.normal(0, 0.05, H)
        occ = np.clip(occ, 0.45, 0.98)
        # compression events: blocks of consecutive sold-out nights
        for start in rng.choice(np.arange(3, max(4, H - 8)), size=max(1, H // 40), replace=False):
            occ[start:start + 6] = rng.uniform(0.995, 1.0, len(occ[start:start + 6]))
        adr = prop["adr"] * (1 + 0.5 * (occ - 0.7))
        avail = np.where(occ >= 0.99, 0.3, 1.0)
        frames.append(pd.DataFrame({
            "property_id": p, "property": prop["name"], "day": day, "rooms": prop["rooms"],
            "base_occ": occ, "net_adr": adr, "marginal_cost": prop["marginal_cost"],
            "demand_index": season,
            "deluxe_avail": np.floor(prop["deluxe_upgrades"] * avail * rng.uniform(0.7, 1.3, H)),
            "suite_avail": np.floor(prop["suite_upgrades"] * avail * rng.uniform(0.7, 1.3, H))}))
    return pd.concat(frames, ignore_index=True)


def _media(cfg, props, rng) -> pd.DataFrame:
    H, P = cfg["data"]["history_days"], len(props)
    day = np.arange(H)
    frames = []
    for c, ch in enumerate(cfg["channels"]):
        scale = np.array([p["rooms"] / 260 for p in props])[:, None]
        # weekly flighting (dark, normal, heavy) gives the variation needed to identify the curve
        flight = rng.choice([0.1, 0.5, 1.0, 1.8, 3.0], size=(P, H // 7 + 1), p=[.12, .18, .4, .18, .12])
        spend = ch["daily_spend"] * np.repeat(flight, 7, axis=1)[:, :H] * rng.lognormal(0, 0.35, (P, H))
        a = adstock(spend, ch["adstock"], init=ch["daily_spend"] / (1 - ch["adstock"]))
        alpha = ch["alpha"] * scale * rng.uniform(0.9, 1.1, (P, 1))
        mean = alpha * _demand(day) * hill(a, ch["gamma"], ch["kappa"])
        bookings = np.clip(mean + rng.normal(0, 0.35 * np.sqrt(mean + 0.5)), 0, None)
        for p in range(P):
            frames.append(pd.DataFrame({
                "channel_id": c, "channel": ch["name"], "property_id": p, "day": day,
                "demand_index": _demand(day), "spend": spend[p], "clicks": spend[p] / ch["cpc"],
                "bookings": bookings[p], "true_alpha": alpha[p, 0]}))
    return pd.concat(frames, ignore_index=True)


def _guests(cfg, props, rng, n: int) -> pd.DataFrame:
    H, P = cfg["data"]["horizon_days"], len(props)
    rooms = np.array([p["rooms"] for p in props], float)
    pid = rng.choice(P, n, p=rooms / rooms.sum())
    tier = rng.choice(4, n, p=[0.45, 0.28, 0.18, 0.09])
    lead = np.clip(rng.gamma(2.0, 18, n), 1, 180).round()
    los = np.clip(1 + rng.poisson(2.0, n), 1, 10)
    spa = rng.beta(2, 3, n)
    price = rng.beta(2, 2, n)
    engage = rng.beta(2, 2.5, n)
    spend = np.round(rng.lognormal(6.6 + 0.35 * tier, 0.5, n), 2)
    room = (rng.random(n) < 0.18 + 0.08 * tier).astype(int)

    logits = np.stack([
        3.0 * (tier / 3) + 5.0 * (0.5 - price) - 1.0,                        # sure thing
        6.0 * (price - 0.5) + 5.0 * (engage - 0.45) + 0.8,                   # persuadable
        0.025 * (lead - 36) + 6.0 * (0.4 - engage) - 0.5], axis=1)           # lost cause
    prob = np.exp(1.6 * logits)
    prob /= prob.sum(1, keepdims=True)
    seg = (rng.random((n, 1)) > prob.cumsum(1)).sum(1).clip(0, 2)

    sure, pers = seg == 0, seg == 1
    p0 = np.select([sure, pers], [0.74 + 0.12 * engage, 0.18 + 0.18 * engage], 0.04 + 0.04 * engage)
    t_up = np.select([sure, pers], [-0.04, 0.05 + 0.24 * price * (1 - 0.3 * spa)], 0.004)
    t_spa = np.select([sure, pers], [-0.03, 0.02 + 0.40 * spa ** 1.3], 0.006)
    t_pts = np.select([sure, pers], [-0.02, 0.06 + 0.05 * tier], 0.003)
    df = pd.DataFrame({
        "guest_id": np.arange(n), "property_id": pid, "arrival_day": rng.integers(0, H, n),
        "loyalty_tier": tier, "lead_time": lead, "los": los, "hist_spend": spend,
        "propensity": np.clip(p0 + rng.normal(0, 0.05, n), 0.01, 0.99),
        "room_type": room, "spa_affinity": spa, "price_sensitivity": price, "email_engagement": engage,
        "true_segment": np.array(SEGMENTS)[seg], "true_p0": p0,
        "true_tau_upgrade": t_up, "true_tau_spa": t_spa, "true_tau_points": t_pts})
    adr = np.array([p["adr"] for p in props], float)[pid]
    df["margin_at_stake"] = cfg["lp"]["value_margin"] * adr * los
    df["spa_face_cost"] = 0.20 * (60 + 320 * spa)
    return df


def generate(cfg: dict) -> Dataset:
    d = cfg["data"]
    rng = np.random.default_rng(cfg["seed"])
    props = _properties(cfg)
    inventory = _inventory(cfg, props, rng)
    media = _media(cfg, props, rng)
    guests = _guests(cfg, props, rng, d["n_guests"])
    campaign = _guests(cfg, props, rng, d["n_campaign"])
    arm = rng.integers(0, 1 + len(cfg["offers"]), len(campaign))       # 0 = control
    tau = np.column_stack([np.zeros(len(campaign))] + [campaign[f"true_tau_{o['key']}"] for o in cfg["offers"]])
    p = np.clip(campaign["true_p0"].to_numpy() + tau[np.arange(len(campaign)), arm], 0, 1)
    campaign["arm"] = arm
    campaign["outcome"] = (rng.random(len(campaign)) < p).astype(int)
    meta = {"n_properties": len(props), "n_channels": len(cfg["channels"]), "horizon_days": d["horizon_days"],
            "history_days": d["history_days"], "properties": [p["name"] for p in props],
            "channels": [c["name"] for c in cfg["channels"]], "seed": cfg["seed"]}
    return Dataset(inventory, media, guests, campaign, meta)


def save(ds: Dataset, folder) -> list[str]:
    files = []
    for name in ("inventory", "media", "guests", "campaign"):
        path = folder / f"{name}.parquet"
        getattr(ds, name).to_parquet(path, index=False)
        files.append(str(path))
    return files
