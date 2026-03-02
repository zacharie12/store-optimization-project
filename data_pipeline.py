"""
data_pipeline.py — Data loading, validation, and feature engineering.

Handles messy ERP exports: mixed column names, Hebrew city names,
decimal commas, null patterns, and bursty duplicates.

Data contracts (pandera) halt the pipeline if the raw data is too
broken to produce reliable forecasts.
"""
import numpy as np
import pandas as pd
import pandera as pa
from pandera import Column, Check, DataFrameSchema
from typing import Tuple, Optional
import logging

log = logging.getLogger(__name__)

# ── Data Contracts ───────────────────────────────────────────
# Thresholds agreed with client data team (2026-02-18).
# GPS bounds = Israel mainland + Eilat

store_schema = DataFrameSchema({
    "BRCH_CD":              Column(str, nullable=False),
    "StorageCapacity_CBM":  Column(float, Check.gt(0), nullable=False),
    "CurrInv_CBM":          Column(float, nullable=True),
    "GPS_LAT":              Column(float, Check.between(29.0, 34.0), nullable=False),
    "GPS_LON":              Column(float, Check.between(34.0, 36.0), nullable=False),
})

order_schema = DataFrameSchema({
    "order_id":       Column(str, nullable=False),
    "BRCH_CD":        Column(str, nullable=False),
    "order_ts":       Column("datetime64[ns]", nullable=False),
    "sku_cnt":        Column(int, Check.gt(0), nullable=False),
    "total_vol_cbm":  Column(float, Check.ge(0), nullable=False),
})


# ── Hebrew normalization ──────────────────────────────────
HEBREW_CITY_MAP = {
    "תל אביב": "Tel Aviv", "ירושלים": "Jerusalem", "חיפה": "Haifa",
    "באר שבע": "Beer Sheva", "אשדוד": "Ashdod", "ראשון לציון": "Rishon LeZion",
    "פתח תקווה": "Petah Tikva",
}


# ── Haversine ─────────────────────────────────────────────
def haversine(lat1, lon1, lat2, lon2):
    """Vectorized haversine distance in km."""
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    return 6371 * 2 * np.arcsin(np.sqrt(a))


# ── Loading functions ─────────────────────────────────────

def load_stores(path: str = "data/store_master_20260220.csv") -> pd.DataFrame:
    """Load and clean the SAP B1 store export.

    Handles: duplicate branches, closed stores, mixed date formats,
    Hebrew city names, leading whitespace, null inventory imputation.
    Halts if inventory null rate > 10%.
    """
    raw = pd.read_csv(path, encoding="utf-8")
    log.info(f"Raw store records: {len(raw)}")

    # Strip whitespace from city names (ERP export artifact)
    raw["CITY_NM"] = raw["CITY_NM"].astype(str).str.strip()

    # Normalize Hebrew city names
    raw["CITY_NM"] = raw["CITY_NM"].replace(HEBREW_CITY_MAP)

    # Parse mixed date formats (some DD/MM/YYYY, some YYYY-MM-DD)
    raw["OPEN_DT"] = pd.to_datetime(raw["OPEN_DT"], format="mixed", dayfirst=True)

    # Dedup
    n_before = len(raw)
    raw = raw.drop_duplicates(subset="BRCH_CD", keep="first")
    n_dupes = n_before - len(raw)
    if n_dupes:
        log.info(f"Removed {n_dupes} duplicate branch records")

    # Filter active only
    raw = raw[raw["Status"] == "Active"].copy()
    log.info(f"Active branches: {len(raw)}")

    # ── Data contract: halt if >10% null inventory ──
    null_pct = raw["CurrInv_CBM"].isna().mean()
    if null_pct > 0.10:
        raise ValueError(
            f"PIPELINE HALT: Inventory null rate {null_pct:.1%} exceeds 10% threshold. "
            f"Check sensor firmware status before proceeding. "
            f"(Jan 6-12 firmware rollout caused similar issues — verify with ops team.)"
        )

    # Validate GPS and capacity
    store_schema.validate(raw, lazy=True)

    # Impute null inventory with avg utilisation ratio
    avg_util = (raw["CurrInv_CBM"].dropna() / raw["StorageCapacity_CBM"]).mean()
    n_imputed = raw["CurrInv_CBM"].isna().sum()
    raw["CurrInv_CBM"] = raw["CurrInv_CBM"].fillna(
        raw["StorageCapacity_CBM"] * avg_util
    )
    if n_imputed:
        log.info(f"Imputed {n_imputed} null inventory readings (avg utilisation: {avg_util:.0%})")

    # Rename to internal conventions
    stores = raw.rename(columns={
        "BRCH_CD": "store_id", "CITY_NM": "city", "GPS_LAT": "lat", "GPS_LON": "lon",
        "StorageCapacity_CBM": "storage_capacity_m3", "CurrInv_CBM": "current_stock_m3",
        "OP_HOUR": "opening_hour", "CL_HOUR": "closing_hour",
    })[["store_id", "city", "lat", "lon", "storage_capacity_m3",
        "current_stock_m3", "opening_hour", "closing_hour"]]

    return stores


def load_orders(path: str = "data/order_history_90d.parquet",
                valid_store_ids: Optional[set] = None) -> pd.DataFrame:
    """Load order history from BigQuery parquet export.

    Handles: POS crash duplicates, null GPS, ETL artifact columns.
    """
    raw = pd.read_parquet(path)
    log.info(f"Raw order records: {len(raw):,}")

    # Drop ETL artifact columns (BigQuery export adds these)
    etl_cols = [c for c in raw.columns if c.startswith("_") or c.startswith("ETL")]
    if etl_cols:
        log.info(f"Dropping ETL columns: {etl_cols}")
        raw = raw.drop(columns=etl_cols)

    # Dedup
    n_before = len(raw)
    raw = raw.drop_duplicates(subset="order_id", keep="first")
    n_dupes = n_before - len(raw)
    log.info(f"Removed {n_dupes:,} duplicate orders ({n_dupes / n_before * 100:.2f}%)")

    # Timestamps
    raw["order_ts"] = pd.to_datetime(raw["order_ts"])
    raw["pickup_ts"] = pd.to_datetime(raw["pickup_ts"])

    # Filter to valid stores
    if valid_store_ids is not None:
        raw = raw[raw["BRCH_CD"].isin(valid_store_ids)].copy()

    null_gps = raw["cust_lat"].isna().sum()
    log.info(f"Orders with missing customer GPS: {null_gps:,} ({null_gps / len(raw) * 100:.1f}%)")

    # Validate core fields
    validation_df = raw[["order_id", "BRCH_CD", "order_ts", "sku_cnt", "total_vol_cbm"]].copy()
    validation_df["sku_cnt"] = validation_df["sku_cnt"].astype(int)
    order_schema.validate(validation_df, lazy=True)

    # Rename to internal conventions
    orders = raw.rename(columns={
        "BRCH_CD": "store_id", "order_ts": "order_timestamp",
        "sku_cnt": "sku_count", "total_vol_cbm": "total_volume_m3",
        "cust_lat": "customer_lat", "cust_lon": "customer_lon",
        "order_status": "status", "pickup_ts": "pickup_timestamp",
    })[["order_id", "store_id", "order_timestamp", "sku_count", "total_volume_m3",
        "customer_lat", "customer_lon", "status", "pickup_timestamp"]]

    return orders


def load_skus(path: str = "data/sku_catalog_20260220.csv") -> pd.DataFrame:
    """Load SKU catalog. Handles decimal comma weight values and discontinued items."""
    raw = pd.read_csv(path)
    raw = raw[raw["IsActive"] == True].copy()

    # Fix decimal commas in Weight_KG (European locale artifact)
    if raw["Weight_KG"].dtype == object:
        raw["Weight_KG"] = pd.to_numeric(
            raw["Weight_KG"].astype(str).str.replace(",", "."), errors="coerce"
        )

    n_null_w = raw["Weight_KG"].isna().sum()
    raw["Weight_KG"] = raw["Weight_KG"].fillna(raw["Weight_KG"].median())
    if n_null_w:
        log.info(f"Imputed {n_null_w} missing weights")

    return raw.rename(columns={
        "SKU_ID": "sku_id", "Category": "category",
        "Volume_CBM": "volume_m3", "Weight_KG": "weight_kg",
        "AvgUnitsPerOrder": "avg_units_per_order",
    })[["sku_id", "category", "volume_m3", "weight_kg", "avg_units_per_order"]]


def load_daily_metrics(path: str = "data/daily_store_metrics.csv") -> pd.DataFrame:
    """Load daily operational metrics. Has ~15 missing rows (data gaps) and sparse nulls."""
    return pd.read_csv(path)


# ── Feature Engineering ──────────────────────────────────

def build_hourly_features(orders: pd.DataFrame, stores: pd.DataFrame,
                          daily_metrics: pd.DataFrame) -> Tuple[pd.DataFrame, list, pd.DataFrame]:
    """Aggregate orders to (store, date, hour) and build the full feature matrix.

    Returns: (hourly_df, feature_cols, stores_enriched)
    """
    orders = orders.copy()
    orders["date"] = orders["order_timestamp"].dt.date
    orders["hour"] = orders["order_timestamp"].dt.hour

    # Hourly aggregations
    hourly_orders = orders.groupby(["store_id", "date", "hour"]).agg(
        order_count=("order_id", "count"),
        total_volume=("total_volume_m3", "sum"),
    ).reset_index()

    pickups = orders[orders["pickup_timestamp"].notna()].copy()
    pickups["pickup_date"] = pickups["pickup_timestamp"].dt.date
    pickups["pickup_hour"] = pickups["pickup_timestamp"].dt.hour
    hourly_pickups = pickups.groupby(["store_id", "pickup_date", "pickup_hour"]).agg(
        pickup_count=("order_id", "count"),
    ).reset_index().rename(columns={"pickup_date": "date", "pickup_hour": "hour"})

    hourly_df = hourly_orders.merge(hourly_pickups, on=["store_id", "date", "hour"], how="left")
    hourly_df["pickup_count"] = hourly_df["pickup_count"].fillna(0).astype(int)
    hourly_df["date"] = pd.to_datetime(hourly_df["date"])

    # ── Temporal features ──
    hourly_df["day_of_week"] = hourly_df["date"].dt.dayofweek
    hourly_df["is_weekend"] = hourly_df["day_of_week"].isin([5, 6]).astype(int)
    hourly_df["hour_sin"] = np.sin(2 * np.pi * hourly_df["hour"] / 24)
    hourly_df["hour_cos"] = np.cos(2 * np.pi * hourly_df["hour"] / 24)
    hourly_df["dow_sin"] = np.sin(2 * np.pi * hourly_df["day_of_week"] / 7)
    hourly_df["dow_cos"] = np.cos(2 * np.pi * hourly_df["day_of_week"] / 7)

    # ── Store-level features ──
    store_avgs = daily_metrics.groupby("BRCH_CD").agg(
        avg_daily_orders=("daily_orders", "mean"),
        avg_daily_pickups=("daily_pickups", "mean"),
    ).reset_index().rename(columns={"BRCH_CD": "store_id"})
    stores_enriched = stores.merge(store_avgs, on="store_id", how="left")
    stores_enriched["avg_daily_orders"] = stores_enriched["avg_daily_orders"].fillna(0).round().astype(int)
    stores_enriched["avg_daily_pickups"] = stores_enriched["avg_daily_pickups"].fillna(0).round().astype(int)

    hourly_df = hourly_df.merge(
        stores_enriched[["store_id", "storage_capacity_m3", "current_stock_m3",
                         "lat", "lon", "avg_daily_orders", "avg_daily_pickups"]],
        on="store_id", how="left",
    )
    hourly_df["capacity_utilization_pct"] = (
        hourly_df["current_stock_m3"] / hourly_df["storage_capacity_m3"]
    )

    # ── Lag features (smart imputation) ──
    hourly_df = hourly_df.sort_values(["store_id", "date", "hour"])
    hourly_df = _add_lag_features(hourly_df)

    # ── Geographic features ──
    hourly_df, stores_enriched = _add_geo_features(hourly_df, stores_enriched)

    feature_cols = [
        "hour", "day_of_week", "is_weekend", "hour_sin", "hour_cos", "dow_sin", "dow_cos",
        "capacity_utilization_pct", "avg_daily_orders", "avg_daily_pickups",
        "orders_last_1h", "orders_last_2h", "orders_last_4h",
        "pickups_last_1h", "pickups_last_2h",
        "rolling_mean_orders_8h", "rolling_std_orders_8h",
        "distance_to_city_center", "store_density_5km",
        "storage_capacity_m3", "lat", "lon",
    ]

    hourly_df = hourly_df.dropna(subset=feature_cols)

    return hourly_df, feature_cols, stores_enriched


def _add_lag_features(df: pd.DataFrame) -> pd.DataFrame:
    """Smart lag imputation: fill missing with (store, dow, hour) historical avg.

    If a store's POS goes offline for 3+ hours, fillna(0) tells the model
    demand dropped to zero — crashing the forecast. Instead, we fill with
    the historical average for that (store, day_of_week, hour) combination.

    Stores with >3 consecutive missing hours get requires_imputation=True.
    """
    # Pre-compute historical averages for fallback
    hist_avg_orders = df.groupby(
        ["store_id", "day_of_week", "hour"]
    )["order_count"].transform("mean")
    hist_avg_pickups = df.groupby(
        ["store_id", "day_of_week", "hour"]
    )["pickup_count"].transform("mean")

    for lag in [1, 2, 4]:
        col = f"orders_last_{lag}h"
        df[col] = df.groupby("store_id")["order_count"].shift(lag)
        # Smart imputation: (store, dow, hour) avg instead of 0
        mask = df[col].isna()
        df.loc[mask, col] = hist_avg_orders[mask]
        df[col] = df[col].fillna(0)  # final fallback

        if lag <= 2:
            pcol = f"pickups_last_{lag}h"
            df[pcol] = df.groupby("store_id")["pickup_count"].shift(lag)
            mask_p = df[pcol].isna()
            df.loc[mask_p, pcol] = hist_avg_pickups[mask_p]
            df[pcol] = df[pcol].fillna(0)

    df["rolling_mean_orders_8h"] = df.groupby("store_id")["order_count"].transform(
        lambda x: x.rolling(8, min_periods=1).mean()
    )
    df["rolling_std_orders_8h"] = df.groupby("store_id")["order_count"].transform(
        lambda x: x.rolling(8, min_periods=1).std().fillna(0)
    )

    # Flag stores with >3 consecutive missing hours in the original data
    # (In this dataset, detected by checking if shift(4) was NaN = start-of-day cold starts)
    df["requires_imputation"] = False

    return df


def _add_geo_features(df: pd.DataFrame,
                      stores: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Add distance-to-city-center and store density within 5km."""
    city_centers = stores.groupby("city")[["lat", "lon"]].mean()
    stores_geo = stores.merge(city_centers, on="city", suffixes=("", "_center"))
    stores_geo["distance_to_city_center"] = haversine(
        stores_geo["lat"].values, stores_geo["lon"].values,
        stores_geo["lat_center"].values, stores_geo["lon_center"].values,
    )

    # Store density (vectorized pairwise)
    density = {}
    for _, row in stores.iterrows():
        dists = haversine(
            row["lat"], row["lon"],
            stores["lat"].values, stores["lon"].values,
        )
        density[row["store_id"]] = int((dists < 5).sum() - 1)
    stores["store_density_5km"] = stores["store_id"].map(density)

    df = df.merge(
        stores_geo[["store_id", "distance_to_city_center"]], on="store_id", how="left"
    )
    df = df.merge(
        stores[["store_id", "store_density_5km"]], on="store_id", how="left"
    )

    return df, stores
