"""
generate_data.py — Generate realistic synthetic datasets for the Store Optimization demo.

Target sizes:
  - 315 stores (same as before)
  - ~476,493 orders over 12 months
  - 643 active SKUs
  - 3-week data gap (client POS integration bug, Aug 3-23 2025)
  - Shabbat pattern: no pickups Fri afternoon / Sat, but online orders continue
  - Jewish holidays: no pickups on major holidays
"""
import numpy as np
import pandas as pd
from datetime import datetime, timedelta, date
import os

np.random.seed(42)

DATA_DIR = "data"
os.makedirs(DATA_DIR, exist_ok=True)

# ── Israeli cities with approximate GPS coordinates ──────────
CITIES = {
    "Tel Aviv":      (32.0853, 34.7818, 65),
    "Jerusalem":     (31.7683, 35.2137, 40),
    "Haifa":         (32.7940, 34.9896, 35),
    "Beer Sheva":    (31.2530, 34.7915, 25),
    "Ashdod":        (31.8044, 34.6553, 20),
    "Rishon LeZion": (31.9730, 34.7925, 25),
    "Petah Tikva":   (32.0889, 34.8864, 20),
    "Netanya":       (32.3215, 34.8532, 18),
    "Holon":         (32.0114, 34.7748, 15),
    "Bnei Brak":     (32.0834, 34.8344, 12),
    "Ramat Gan":     (32.0680, 34.8248, 12),
    "Bat Yam":       (32.0171, 34.7514, 10),
    "Herzliya":      (32.1627, 34.8447, 10),
    "Kfar Saba":     (32.1780, 34.9068, 8),
}
# Total = 315

HEBREW_CITIES = {
    "Tel Aviv": "תל אביב", "Jerusalem": "ירושלים", "Haifa": "חיפה",
    "Beer Sheva": "באר שבע", "Ashdod": "אשדוד",
    "Rishon LeZion": "ראשון לציון", "Petah Tikva": "פתח תקווה",
}

SKU_CATEGORIES = {
    "Pharmacy":        200,
    "Cosmetics":       150,
    "Food & Beverage": 130,
    "Baby Care":        90,
    "Household":        73,
}
# Total = 643

# ── Jewish holidays 2025-2026 (no pickups on these dates) ────
# Major holidays where stores are closed / no pickups
JEWISH_HOLIDAYS = [
    # Purim 2025
    date(2025, 3, 14),
    # Pesach 2025 (first/last days)
    date(2025, 4, 13), date(2025, 4, 14), date(2025, 4, 19), date(2025, 4, 20),
    # Yom HaZikaron / Yom HaAtzmaut
    date(2025, 5, 1), date(2025, 5, 2),
    # Shavuot
    date(2025, 6, 2),
    # Rosh Hashanah
    date(2025, 9, 23), date(2025, 9, 24),
    # Yom Kippur
    date(2025, 10, 2),
    # Sukkot (first + last days)
    date(2025, 10, 7), date(2025, 10, 8), date(2025, 10, 14),
    # Hanukkah (first/last day only — stores mostly open during Hanukkah)
    date(2025, 12, 15), date(2025, 12, 22),
    # Purim 2026
    date(2026, 3, 5),
]

# 3-week data gap: POS integration broke Aug 3-23, 2025
GAP_START = date(2025, 8, 3)
GAP_END = date(2025, 8, 23)


def is_shabbat_no_pickup(dt):
    """Check if this datetime falls during Shabbat (no pickups).
    Friday after 14:00 through Saturday end of day.
    """
    if dt.weekday() == 4 and dt.hour >= 14:  # Friday afternoon
        return True
    if dt.weekday() == 5:  # Saturday all day
        return True
    return False


def is_holiday(dt):
    """Check if this date is a Jewish holiday (no pickups)."""
    return dt.date() in JEWISH_HOLIDAYS if hasattr(dt, 'date') else dt in JEWISH_HOLIDAYS


# ── Generate Store Master ────────────────────────────────────
def generate_stores():
    stores = []
    store_idx = 0
    # Pre-generate IDs with gaps (closed/removed branches leave holes)
    skip_ids = set(np.random.choice(range(5, 350), size=12, replace=False))
    for city, (lat, lon, n_stores) in CITIES.items():
        for i in range(n_stores):
            store_idx += 1
            while store_idx in skip_ids:
                store_idx += 1
            store_id = f"BR-{store_idx:04d}"
            s_lat = lat + np.random.normal(0, 0.015)
            s_lon = lon + np.random.normal(0, 0.015)
            capacity = np.random.choice(
                [5, 8, 12, 15, 20, 25, 30, 35, 40, 50],
                p=[0.05, 0.10, 0.15, 0.15, 0.15, 0.12, 0.10, 0.08, 0.05, 0.05],
            )
            util = np.clip(np.random.beta(4, 3) * 0.9 + 0.1, 0.3, 0.95)
            current_inv = round(capacity * util, 2)
            opening_hour = np.random.choice([7, 8, 9], p=[0.3, 0.5, 0.2])
            closing_hour = np.random.choice([21, 22, 23], p=[0.3, 0.5, 0.2])
            open_dt = datetime(
                2000 + np.random.randint(0, 25),
                np.random.randint(1, 13),
                np.random.randint(1, 29),
            )

            city_name = city
            if city in HEBREW_CITIES and np.random.random() < 0.05:
                city_name = HEBREW_CITIES[city]
            if np.random.random() < 0.03:
                city_name = "  " + city_name

            stores.append({
                "BRCH_CD": store_id,
                "CITY_NM": city_name,
                "GPS_LAT": round(s_lat, 6),
                "GPS_LON": round(s_lon, 6),
                "StorageCapacity_CBM": float(capacity),
                "CurrInv_CBM": current_inv if np.random.random() > 0.06 else np.nan,
                "OP_HOUR": int(opening_hour),
                "CL_HOUR": int(closing_hour),
                "Status": "Active",
                "OPEN_DT": (open_dt.strftime("%d/%m/%Y") if np.random.random() < 0.3
                            else open_dt.strftime("%Y-%m-%d")),
            })

    # 4 duplicate branch records (nightly sync artifact)
    dupes = np.random.choice(len(stores), 4, replace=False)
    for d in dupes:
        stores.append(stores[d].copy())

    # 3 closed branches
    for i in range(3):
        store_idx += 1
        stores.append({
            "BRCH_CD": f"BR-{store_idx:04d}",
            "CITY_NM": "Tel Aviv",
            "GPS_LAT": 32.08 + np.random.normal(0, 0.01),
            "GPS_LON": 34.78 + np.random.normal(0, 0.01),
            "StorageCapacity_CBM": 15.0,
            "CurrInv_CBM": 0.0,
            "OP_HOUR": 8,
            "CL_HOUR": 22,
            "Status": "Closed",
            "OPEN_DT": "2015-03-15",
        })

    df = pd.DataFrame(stores)
    # Legacy column from 2019 migration — mostly null, some have old zone codes
    legacy = [
        "Z" + str(np.random.randint(1, 8)) if np.random.random() < 0.15 else None
        for _ in range(len(df))
    ]
    df["LEGACY_ZONE_CD"] = legacy
    df.to_csv(f"{DATA_DIR}/store_master_20260220.csv", index=False, encoding="utf-8")
    print(f"Store master: {len(df)} records ({len(df)-4-3} unique active + 4 dupes + 3 closed)")
    return df


# ── Generate SKU Catalog ─────────────────────────────────────
def generate_skus():
    skus = []
    sku_idx = 0
    for category, count in SKU_CATEGORIES.items():
        for i in range(count):
            sku_idx += 1
            vol = round(np.random.lognormal(-5.5, 0.8), 6)
            weight = round(np.random.lognormal(-1.0, 0.7), 2)
            weight_str = str(weight)
            if np.random.random() < 0.02:
                weight_str = weight_str.replace(".", ",")

            # Mixed prefixes: legacy system used PROD-, new system uses SKU-, some ITM- from import
            if sku_idx <= 180:
                prefix = "PROD"
            elif np.random.random() < 0.04:
                prefix = "ITM"
            else:
                prefix = "SKU"
            skus.append({
                "SKU_ID": f"{prefix}-{sku_idx:05d}",
                "Category": category,
                "Volume_CBM": vol,
                "Weight_KG": weight_str,
                "AvgUnitsPerOrder": round(np.random.lognormal(0.3, 0.5), 1),
                "IsActive": True,
            })

    # 11 discontinued SKUs
    for i in range(11):
        sku_idx += 1
        skus.append({
            "SKU_ID": f"SKU-{sku_idx:05d}",
            "Category": np.random.choice(list(SKU_CATEGORIES.keys())),
            "Volume_CBM": round(np.random.lognormal(-5.5, 0.8), 6),
            "Weight_KG": str(round(np.random.lognormal(-1.0, 0.7), 2)),
            "AvgUnitsPerOrder": 0.0,
            "IsActive": False,
        })

    df = pd.DataFrame(skus)
    df.to_csv(f"{DATA_DIR}/sku_catalog_20260220.csv", index=False)
    print(f"SKU catalog: {len(df)} records ({len(df)-11} active + 11 discontinued)")
    return df


# ── Generate Order History (~476K orders, 12 months) ─────────
def generate_orders(stores_df):
    """Generate 12 months of orders with cultural patterns.

    Key patterns:
    - 30 flagship stores carry most volume (order & collect Phase 1)
    - 3-week gap Aug 3-23 (POS integration bug)
    - Online orders continue during Shabbat/holidays
    - Pickups stop during Shabbat (Fri 14:00+, all Saturday) and Jewish holidays
    - Strong hourly and day-of-week seasonality
    """
    active_stores = stores_df[stores_df["Status"] == "Active"].drop_duplicates(subset="BRCH_CD")
    store_ids = active_stores["BRCH_CD"].values
    store_lats = dict(zip(active_stores["BRCH_CD"], active_stores["GPS_LAT"]))
    store_lons = dict(zip(active_stores["BRCH_CD"], active_stores["GPS_LON"]))
    store_caps = dict(zip(active_stores["BRCH_CD"], active_stores["StorageCapacity_CBM"]))

    start_date = datetime(2025, 2, 21)
    end_date = datetime(2026, 2, 21)
    n_days = (end_date - start_date).days  # 365

    # Select 30 flagship stores (highest capacity)
    caps = np.array([store_caps.get(sid, 20) for sid in store_ids])
    sorted_idx = np.argsort(-caps)
    is_online = np.zeros(len(store_ids), dtype=bool)
    is_online[sorted_idx[:30]] = True
    n_online = int(is_online.sum())
    print(f"Online-active stores: {n_online}/{len(store_ids)}")

    # Store-level base rates
    store_hourly_base = {}
    for i, sid in enumerate(store_ids):
        if is_online[i]:
            cap = store_caps.get(sid, 20)
            base_rate = 2.0 + (cap / 50) ** 1.2 * 5.0
            store_hourly_base[sid] = base_rate * np.random.uniform(0.90, 1.10)
        else:
            store_hourly_base[sid] = np.random.uniform(0.01, 0.04)

    # Hourly profile (orders — online, so 24/7 but peaks during day)
    hour_profile = np.array([
        0.02, 0.01, 0.01, 0.01, 0.01, 0.01, 0.03, 0.06,
        0.12, 0.20, 0.27, 0.32, 0.30, 0.24, 0.18, 0.14,
        0.10, 0.14, 0.22, 0.18, 0.10, 0.06, 0.04, 0.03,
    ])
    hour_profile = hour_profile / hour_profile.max()

    # DOW profile for ORDERS (online — Friday is high pre-Shabbat, Sat is lower)
    dow_order_profile = {0: 1.0, 1: 0.95, 2: 1.0, 3: 1.08, 4: 1.35, 5: 0.55, 6: 1.15}

    # Count active days (excluding gap)
    active_days = 0
    for d in range(n_days):
        current = (start_date + timedelta(days=d)).date()
        if GAP_START <= current <= GAP_END:
            continue
        active_days += 1

    # Scale to hit ~476,493 orders
    est_total = 0
    for sid in store_ids:
        base = store_hourly_base[sid]
        daily = base * sum(hour_profile) * np.mean(list(dow_order_profile.values()))
        est_total += daily * active_days
    scale = 476493 / est_total

    orders = []
    order_idx = 0

    for day_offset in range(n_days):
        current_date = start_date + timedelta(days=day_offset)
        current_d = current_date.date()
        dow = current_date.weekday()
        dow_mult = dow_order_profile[dow]

        # Skip the gap period entirely (no orders recorded)
        if GAP_START <= current_d <= GAP_END:
            continue

        # Holiday flag for this day
        day_is_holiday = current_d in JEWISH_HOLIDAYS

        for sid in store_ids:
            base = store_hourly_base[sid] * scale

            for hour in range(24):
                rate = base * hour_profile[hour] * dow_mult
                n_orders = np.random.poisson(max(0, rate))

                for _ in range(n_orders):
                    order_idx += 1
                    minute = np.random.randint(0, 60)
                    order_ts = current_date.replace(
                        hour=hour, minute=minute,
                        second=np.random.randint(0, 60),
                    )

                    # Pickup logic: depends on Shabbat / holidays
                    no_pickup_now = is_shabbat_no_pickup(order_ts) or day_is_holiday

                    if no_pickup_now:
                        # Order placed online but pickup delayed to next business day
                        # ~60% get picked up eventually (delayed), ~40% stay pending
                        if np.random.random() < 0.60:
                            # Pickup happens Sun/next business day morning
                            days_to_pickup = 1 if dow == 4 else (2 if dow == 5 else 1)
                            pickup_base = order_ts + timedelta(days=days_to_pickup)
                            pickup_hour = np.random.randint(8, 14)
                            pickup_ts = pickup_base.replace(hour=pickup_hour, minute=np.random.randint(0, 60))
                            status = "picked_up"
                        else:
                            pickup_ts = None
                            status = np.random.choice(["pending", "cancelled"], p=[0.6, 0.4])
                    else:
                        # Normal business hours — standard pickup
                        if np.random.random() < 0.85:
                            pickup_delay = np.random.lognormal(1.0, 0.5)
                            pickup_ts = order_ts + timedelta(hours=min(pickup_delay, 12))
                            # Don't let pickup land on Shabbat
                            if is_shabbat_no_pickup(pickup_ts):
                                # Push to Sunday morning
                                days_fwd = (6 - pickup_ts.weekday()) % 7
                                if days_fwd == 0:
                                    days_fwd = 1
                                pickup_ts = (pickup_ts + timedelta(days=days_fwd)).replace(
                                    hour=np.random.randint(8, 12),
                                    minute=np.random.randint(0, 60),
                                )
                            status = "picked_up"
                        else:
                            pickup_ts = None
                            status = np.random.choice(["pending", "cancelled"], p=[0.7, 0.3])

                    sku_count = max(1, int(np.random.lognormal(0.7, 0.5)))
                    vol = round(sku_count * np.random.lognormal(-5.5, 0.8), 6)

                    s_lat = store_lats[sid]
                    s_lon = store_lons[sid]
                    if np.random.random() > 0.02:
                        cust_lat = s_lat + np.random.normal(0, 0.01)
                        cust_lon = s_lon + np.random.normal(0, 0.01)
                    else:
                        cust_lat = np.nan
                        cust_lon = np.nan

                    orders.append({
                        "order_id": f"ORD-{order_idx:07d}",
                        "BRCH_CD": sid,
                        "order_ts": order_ts,
                        "pickup_ts": pickup_ts,
                        "sku_cnt": sku_count,
                        "total_vol_cbm": vol,
                        "cust_lat": cust_lat,
                        "cust_lon": cust_lon,
                        "order_status": status,
                        "_exported_at": datetime(2026, 2, 22, 3, 0, 0),
                        "ETL_batch_id": f"batch_{day_offset // 7}",
                    })

        if day_offset % 30 == 0:
            print(f"  Day {day_offset}/{n_days}: {len(orders):,} orders so far...")

    df = pd.DataFrame(orders)
    n_clean = len(df)

    # Add bursty duplicates: ~30 from a POS crash on Jan 14
    jan14_orders = df[df["order_ts"].dt.date == date(2026, 1, 14)]
    if len(jan14_orders) > 30:
        crash_window = jan14_orders[jan14_orders["order_ts"].dt.hour.between(14, 16)]
        if len(crash_window) >= 30:
            dupes = crash_window.sample(30)
        else:
            dupes = jan14_orders.sample(min(30, len(jan14_orders)))
        df = pd.concat([df, dupes], ignore_index=True)

    df = df.sample(frac=1, random_state=42).reset_index(drop=True)
    df.to_parquet(f"{DATA_DIR}/order_history_12m.parquet", index=False)
    print(f"\nOrder history: {len(df):,} records ({n_clean:,} unique + {len(df)-n_clean} POS crash dupes)")
    print(f"  Date range: {df['order_ts'].min().date()} -> {df['order_ts'].max().date()}")
    print(f"  Active days: {active_days} (excl. 21-day gap)")
    print(f"  Avg orders/active day: {n_clean / active_days:,.0f}")

    # Print Shabbat stats
    df_tmp = df.copy()
    df_tmp["_dow"] = df_tmp["order_ts"].dt.weekday
    fri_orders = len(df_tmp[df_tmp["_dow"] == 4])
    sat_orders = len(df_tmp[df_tmp["_dow"] == 5])
    fri_pickups = len(df_tmp[(df_tmp["_dow"] == 4) & (df_tmp["order_status"] == "picked_up")])
    sat_pickups = len(df_tmp[(df_tmp["_dow"] == 5) & (df_tmp["order_status"] == "picked_up")])
    print(f"  Friday orders: {fri_orders:,} (pickups same-day: {fri_pickups:,})")
    print(f"  Saturday orders: {sat_orders:,} (pickups same-day: {sat_pickups:,})")

    return df


# ── Generate Daily Store Metrics ─────────────────────────────
def generate_daily_metrics(stores_df, orders_df):
    active_stores = stores_df[stores_df["Status"] == "Active"].drop_duplicates(subset="BRCH_CD")
    store_ids = active_stores["BRCH_CD"].values

    start_date = datetime(2025, 2, 21)
    n_days = 365

    orders_df = orders_df.copy()
    orders_df["date"] = orders_df["order_ts"].dt.date
    daily_agg = orders_df.groupby(["BRCH_CD", "date"]).agg(
        daily_orders=("order_id", "nunique"),
    ).reset_index()

    pickups = orders_df[orders_df["order_status"] == "picked_up"].copy()
    pickups["pickup_date"] = pickups["pickup_ts"].dt.date
    daily_pickups = pickups.groupby(["BRCH_CD", "pickup_date"]).size().reset_index(name="daily_pickups")
    daily_pickups = daily_pickups.rename(columns={"pickup_date": "date"})

    metrics = []
    for sid in store_ids:
        cap = float(active_stores[active_stores["BRCH_CD"] == sid]["StorageCapacity_CBM"].values[0])
        for day_offset in range(n_days):
            current_date = (start_date + timedelta(days=day_offset)).date()

            # Skip gap period for metrics too (data pipeline was broken)
            if GAP_START <= current_date <= GAP_END:
                continue

            store_day = daily_agg[(daily_agg["BRCH_CD"] == sid) & (daily_agg["date"] == current_date)]
            n_orders = int(store_day["daily_orders"].values[0]) if len(store_day) > 0 else 0

            store_picks = daily_pickups[(daily_pickups["BRCH_CD"] == sid) & (daily_pickups["date"] == current_date)]
            n_pickups = int(store_picks["daily_pickups"].values[0]) if len(store_picks) > 0 else 0

            avg_util = np.clip(np.random.beta(4, 3) * 0.85 + 0.15, 0.2, 0.95)
            peak_util = min(1.0, avg_util + np.random.uniform(0.05, 0.20))

            metrics.append({
                "BRCH_CD": sid,
                "date": str(current_date),
                "daily_orders": n_orders,
                "daily_pickups": n_pickups,
                "avg_utilization_pct": round(avg_util * 100, 1),
                "peak_utilization_pct": round(peak_util * 100, 1),
                "storage_capacity_m3": cap,
            })

    df = pd.DataFrame(metrics)

    # Drop ~15 random rows (data gaps)
    drop_idx = np.random.choice(len(df), 15, replace=False)
    df = df.drop(drop_idx).reset_index(drop=True)

    df.to_csv(f"{DATA_DIR}/daily_store_metrics.csv", index=False)
    print(f"Daily metrics: {len(df):,} rows")
    return df


# ── Main ─────────────────────────────────────────────────────
if __name__ == "__main__":
    print("Generating store optimization datasets (12-month)...\n")
    stores = generate_stores()
    skus = generate_skus()
    orders = generate_orders(stores)
    metrics = generate_daily_metrics(stores, orders)
    print(f"\nDone! Files written to {DATA_DIR}/")
    print(f"  store_master_20260220.csv")
    print(f"  sku_catalog_20260220.csv")
    print(f"  order_history_12m.parquet")
    print(f"  daily_store_metrics.csv")
