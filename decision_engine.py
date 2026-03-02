"""
decision_engine.py — Capacity projection, closure decisions, and order routing.

Key fix: Three-tier routing replaces the old forced-overflow fallback.
- Tier 1 (PRIMARY):    route to stores < 85% utilisation
- Tier 2 (SECONDARY):  route to stores 85-98% utilisation
- Tier 3 (UNROUTABLE): flag for manual ops review — never force overflow

Capacity projection uses the p90 upper bound from the orders model
for worst-case planning.
"""
import numpy as np
import pandas as pd
from typing import Dict, List, Optional
from enum import Enum
import logging

log = logging.getLogger(__name__)


class RoutingStatus(Enum):
    PRIMARY = "routed_primary"
    SECONDARY = "routed_secondary"
    UNROUTABLE = "unroutable_manual_review"


# ── Constants ─────────────────────────────────────────────
# Confirmed with ops team (Dor, 2026-02-21)
VOLUME_MULTIPLIER = 7.0   # multi-SKU pharmacy items with packaging + display space take ~7x raw CBM
CAPACITY_THRESHOLD = 0.95  # 5% walk-in buffer
CONSECUTIVE_HOURS = 7      # 7 consecutive hours — conservative trigger (reduces false positives from p90 pessimism)
OVERFLOW_THRESHOLD = 1.05  # only flag severe spikes (>105%) — marginal overflow is operationally acceptable

# Routing tiers
PRIMARY_CEILING = 0.85
MAX_CAPACITY_CEILING = 0.98


# ── Capacity Projection ──────────────────────────────────

def project_capacity(stores: pd.DataFrame, ref_data: pd.DataFrame,
                     pred_orders_p90: np.ndarray, pred_pickups: np.ndarray,
                     avg_vol: float, ref_hour: int = 8) -> pd.DataFrame:
    """Project 8-hour capacity curves using upper-bound (p90) order predictions.

    Uses p90 for worst-case planning: if actual demand is at the median,
    we have headroom. If it hits p90, we're still covered.

    Args:
        stores: cleaned store dataframe with store_id, city, lat, lon, etc.
        ref_data: hourly dataframe for reference window (8 hours)
        pred_orders_p90: upper-bound (90th percentile) order predictions
        pred_pickups: pickup predictions (from median orders input)
        avg_vol: average volume per order in m3
        ref_hour: start hour for projection window
    """
    ref_data = ref_data.copy()
    ref_data["pred_orders_p90"] = pred_orders_p90
    ref_data["pred_pickups"] = pred_pickups

    results = []
    for store_id, sdata in ref_data.groupby("store_id"):
        store_info = stores[stores["store_id"] == store_id]
        if len(store_info) == 0:
            continue
        si = store_info.iloc[0]
        cap = si["storage_capacity_m3"]
        stock = si["current_stock_m3"]
        hourly_stock = [stock]
        hours_above_90 = 0
        peak_util = stock / cap

        for _, hr in sdata.sort_values("hour").iterrows():
            net = (hr["pred_orders_p90"] - hr["pred_pickups"]) * avg_vol * VOLUME_MULTIPLIER
            stock = max(0, min(cap * 1.1, stock + net))
            hourly_stock.append(stock)
            util = stock / cap
            peak_util = max(peak_util, util)
            if util > 0.90:
                hours_above_90 += 1

        while len(hourly_stock) < 9:
            hourly_stock.append(hourly_stock[-1])

        results.append({
            "store_id": store_id,
            "city": si["city"],
            "capacity_m3": cap,
            "current_stock_m3": si["current_stock_m3"],
            "current_util_pct": round(si["current_stock_m3"] / cap * 100, 1),
            "peak_projected_stock_m3": round(max(hourly_stock), 2),
            "peak_util_pct": round(peak_util * 100, 1),
            "hours_above_90pct": hours_above_90,
            "hourly_stock": [round(s, 2) for s in hourly_stock],
        })

    return pd.DataFrame(results)


# ── Closure Decision Engine ──────────────────────────────

def decide_closures(cap_df: pd.DataFrame,
                    capacity_threshold: float = CAPACITY_THRESHOLD,
                    consecutive_hours: int = CONSECUTIVE_HOURS,
                    overflow_threshold: float = OVERFLOW_THRESHOLD) -> pd.DataFrame:
    """Rule-based closure with two triggers:

    1. Capacity > threshold for N consecutive hours (sustained pressure)
    2. Peak > overflow threshold (single-hour spike)

    Returns DataFrame with closure decisions per store.
    """
    decisions = []
    for _, row in cap_df.iterrows():
        cap = row["capacity_m3"]
        hourly_util = [s / cap for s in row["hourly_stock"]]

        # Check consecutive hours above threshold
        consecutive = max_consecutive = 0
        for u in hourly_util:
            if u > capacity_threshold:
                consecutive += 1
                max_consecutive = max(max_consecutive, consecutive)
            else:
                consecutive = 0

        rule1 = max_consecutive >= consecutive_hours
        rule2 = max(hourly_util) > overflow_threshold
        should_close = rule1 or rule2
        trigger = ("consecutive_capacity" if rule1
                   else ("overflow_risk" if rule2 else "none"))

        closure_hours = []
        if should_close:
            closure_hours = [i for i, u in enumerate(hourly_util) if u > 0.90]

        decisions.append({
            "store_id": row["store_id"],
            "city": row["city"],
            "should_close": should_close,
            "trigger": trigger,
            "peak_util_pct": max(hourly_util) * 100,
            "max_consecutive_hours": max_consecutive,
            "closure_hours": closure_hours,
            "closure_duration_h": len(closure_hours),
            "capacity_m3": cap,
            "current_util_pct": row["current_util_pct"],
        })

    return pd.DataFrame(decisions)


# ── Three-Tier Routing ───────────────────────────────────

def route_orders(closure_df: pd.DataFrame, cap_df: pd.DataFrame,
                 stores: pd.DataFrame, avg_vol: float) -> pd.DataFrame:
    """Three-tier routing for closed stores.

    Replaces the old fallback that arbitrarily added +5% to the nearest
    store, causing cascading failures. Now:

      Tier 1 (PRIMARY):    route to nearest store under 85%
      Tier 2 (SECONDARY):  route to nearest store 85-98%
      Tier 3 (UNROUTABLE): no store available → ops queue

    Each routed order carries a routing_status so ops can track
    how many hit the secondary/manual tiers in the dashboard.
    """
    from data_pipeline import haversine

    closed = closure_df[closure_df["should_close"]].merge(
        stores[["store_id", "lat", "lon", "storage_capacity_m3"]], on="store_id"
    )
    open_stores = closure_df[~closure_df["should_close"]].merge(
        stores[["store_id", "lat", "lon", "storage_capacity_m3"]], on="store_id"
    )
    open_stores = open_stores.merge(
        cap_df[["store_id", "peak_util_pct", "hourly_stock"]], on="store_id", how="left"
    )
    open_stores["peak_stock"] = open_stores["hourly_stock"].apply(
        lambda x: max(x) if isinstance(x, list) and len(x) > 0 else 0
    )

    avg_redirect_vol = avg_vol * VOLUME_MULTIPLIER * 5  # ~5 orders per redirect window

    routing_table = []
    for _, cs in closed.iterrows():
        # Distance to all open stores
        dists = []
        for _, os in open_stores.iterrows():
            d = haversine(cs["lat"], cs["lon"], os["lat"], os["lon"])
            dists.append({
                "target_id": os["store_id"],
                "target_city": os["city"],
                "distance_km": d,
                "current_util": os.get("peak_util_pct", 50) / 100,
                "target_cap": os["storage_capacity_m3"],
                "target_lat": os["lat"],
                "target_lon": os["lon"],
            })

        if not dists:
            routing_table.append(_unroutable_entry(cs))
            continue

        dists_df = pd.DataFrame(dists).sort_values("distance_km")

        # Tier 1: primary — under 85%
        routed = _try_route(cs, dists_df, avg_redirect_vol,
                            ceiling=PRIMARY_CEILING,
                            status=RoutingStatus.PRIMARY)

        if routed is None:
            # Tier 2: secondary — 85% to 98%
            routed = _try_route(cs, dists_df, avg_redirect_vol,
                                ceiling=MAX_CAPACITY_CEILING,
                                status=RoutingStatus.SECONDARY)

        if routed is None:
            # Tier 3: manual review — never force overflow
            routed = _unroutable_entry(cs)

        routing_table.append(routed)

    if routing_table:
        return pd.DataFrame(routing_table)
    return pd.DataFrame(columns=[
        "closed_store", "closed_city", "redirected_to", "target_city",
        "distance_km", "target_util_after", "routing_status",
        "closed_lat", "closed_lon", "target_lat", "target_lon",
    ])


def _try_route(closed_store, candidates_df, redirect_vol,
               ceiling, status) -> Optional[Dict]:
    """Try to route to the nearest store under the given utilisation ceiling."""
    for _, cand in candidates_df.iterrows():
        new_util = cand["current_util"] + (redirect_vol / cand["target_cap"])
        if new_util < ceiling:
            return {
                "closed_store": closed_store["store_id"],
                "closed_city": closed_store["city"],
                "redirected_to": cand["target_id"],
                "target_city": cand["target_city"],
                "distance_km": round(cand["distance_km"], 2),
                "target_util_after": round(new_util * 100, 1),
                "routing_status": status.value,
                "closed_lat": closed_store["lat"],
                "closed_lon": closed_store["lon"],
                "target_lat": cand["target_lat"],
                "target_lon": cand["target_lon"],
            }
    return None


def _unroutable_entry(closed_store) -> Dict:
    """Generate an unroutable entry for manual ops review."""
    return {
        "closed_store": closed_store["store_id"],
        "closed_city": closed_store["city"],
        "redirected_to": None,
        "target_city": None,
        "distance_km": np.nan,
        "target_util_after": np.nan,
        "routing_status": RoutingStatus.UNROUTABLE.value,
        "closed_lat": closed_store["lat"],
        "closed_lon": closed_store["lon"],
        "target_lat": np.nan,
        "target_lon": np.nan,
    }


# ── Impact Simulation ────────────────────────────────────

def simulate_impact(cap_df: pd.DataFrame, closure_df: pd.DataFrame,
                    routing_df: pd.DataFrame, avg_vol: float,
                    avg_order_ils: float = 167) -> Dict:
    """Before/after comparison. Conservative assumptions throughout.

    Unroutable orders count as rejected. Redirect friction = 5% of
    redirected order value (customer drop-off from longer walk).
    """
    closed_ids = set(closure_df[closure_df["should_close"]]["store_id"].values)

    # Baseline: no system
    baseline_overflows = 0
    baseline_rejected = 0
    for _, row in cap_df.iterrows():
        for stock in row["hourly_stock"]:
            if stock > row["capacity_m3"]:
                baseline_overflows += 1
                baseline_rejected += max(1, int((stock - row["capacity_m3"]) / avg_vol))

    # Optimised: with closures + routing
    opt_overflows = 0
    opt_rejected = 0

    # Count unroutable orders as rejected
    if len(routing_df) > 0 and "routing_status" in routing_df.columns:
        unroutable = routing_df[
            routing_df["routing_status"] == RoutingStatus.UNROUTABLE.value
        ]
        opt_rejected += len(unroutable) * 3  # ~3 orders per unroutable closure

    for _, row in cap_df.iterrows():
        if row["store_id"] in closed_ids:
            continue
        for stock in row["hourly_stock"]:
            if stock > row["capacity_m3"]:
                opt_overflows += 1
                opt_rejected += max(1, int((stock - row["capacity_m3"]) / avg_vol))

    redirect_friction = len(routing_df) * avg_order_ils * 0.05
    baseline_rev_loss = baseline_rejected * avg_order_ils
    opt_rev_loss = opt_rejected * avg_order_ils + redirect_friction

    # Routing tier breakdown
    breakdown = {"primary": 0, "secondary": 0, "unroutable": 0}
    if len(routing_df) > 0 and "routing_status" in routing_df.columns:
        for status in RoutingStatus:
            breakdown[status.name.lower()] = int(
                (routing_df["routing_status"] == status.value).sum()
            )

    return {
        "baseline_overflows": baseline_overflows,
        "baseline_rejected": baseline_rejected,
        "baseline_rev_loss": baseline_rev_loss,
        "opt_overflows": opt_overflows,
        "opt_rejected": opt_rejected,
        "opt_rev_loss": opt_rev_loss,
        "redirect_friction": redirect_friction,
        "revenue_saved": baseline_rev_loss - opt_rev_loss,
        "annual_revenue_protected_naive": (baseline_rev_loss - opt_rev_loss) * 365,
        "high_risk_days_per_year": 30,  # ~20 peak Fridays + ~10 pre-holiday/sale days (not ALL Fridays overflow)
        "annual_revenue_protected": (baseline_rev_loss - opt_rev_loss) * 30,
        "routing_breakdown": breakdown,
    }
