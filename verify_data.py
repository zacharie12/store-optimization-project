"""
verify_data.py — Self-check for synthetic patterns.

Loads the generated data files and notebook, checks for 14+ tells
that would flag the dataset as synthetic to an expert reviewer.
All checks must PASS.
"""
import pandas as pd
import numpy as np
import json


def check_store_master():
    df = pd.read_csv("data/store_master_20260220.csv")
    checks = {}

    # 1. Non-round total count
    n_active = len(df[df["Status"] == "Active"].drop_duplicates(subset="BRCH_CD"))
    checks["store_count_non_round"] = n_active not in [300, 310, 320, 325, 330, 350, 400]

    # 2. Messy column names (should have BRCH_CD not BranchCode)
    checks["messy_column_names"] = "BRCH_CD" in df.columns and "BranchCode" not in df.columns

    # 3. Non-sequential IDs (gaps between branch numbers)
    ids = df["BRCH_CD"].dropna().tolist()
    nums = sorted([int(x.split("-")[1]) for x in ids if "-" in str(x)])
    gaps = sum(1 for i in range(len(nums) - 1) if nums[i + 1] - nums[i] > 1)
    checks["non_sequential_ids"] = gaps > 5

    # 4. Mixed date formats
    dates = df["OPEN_DT"].dropna().astype(str)
    has_slash = dates.str.contains("/").any()
    has_dash = dates.str.contains("-").any()
    checks["mixed_date_formats"] = bool(has_slash and has_dash)

    # 5. Hebrew text present
    all_text = " ".join(df.select_dtypes(include="object").fillna("").values.flatten().astype(str))
    checks["has_hebrew"] = any(0x0590 <= ord(c) <= 0x05FF for c in all_text)

    # 6. Legacy columns present
    checks["has_legacy_columns"] = any(
        "LEGACY" in c or "OLD_" in c or "MIGRATION" in c for c in df.columns
    )

    # 7. Non-round city counts
    active = df[df["Status"] == "Active"].drop_duplicates(subset="BRCH_CD")
    city_counts = active.groupby("CITY_NM").size()
    round_count = sum(1 for v in city_counts.values if v % 5 == 0)
    checks["non_round_city_counts"] = round_count < len(city_counts) * 0.3

    return checks


def check_orders():
    df = pd.read_parquet("data/order_history_12m.parquet")
    checks = {}

    # 1. Bursty duplicates (not uniform across the full date range)
    dupes = df[df.duplicated("order_id", keep=False)]
    if len(dupes) > 0:
        # Reindex against the full date range so days with zero dupes count
        all_dates = pd.date_range(df["order_ts"].dt.date.min(), df["order_ts"].dt.date.max(), freq="D")
        by_day = dupes.groupby(dupes["order_ts"].dt.date).size().reindex(all_dates.date, fill_value=0)
        checks["bursty_duplicates"] = float(by_day.max()) > float(by_day.mean()) * 3
    else:
        checks["bursty_duplicates"] = False

    # 2. Has ETL artifact columns
    checks["has_etl_columns"] = any(
        "ETL" in c or c.startswith("_") for c in df.columns
    )

    # 3. Non-round total count
    checks["order_count_non_round"] = len(df) % 100 != 0

    return checks


def check_skus():
    df = pd.read_csv("data/sku_catalog_20260220.csv")
    checks = {}

    # 1. Non-round count
    n_active = int(df["IsActive"].sum())
    checks["sku_count_non_round"] = n_active not in [1000, 1500, 2000, 2500, 3000]

    # 2. Mixed ID format (multiple prefixes)
    ids = df["SKU_ID"].dropna().tolist()
    prefixes = set(str(x).split("-")[0] for x in ids if "-" in str(x))
    checks["mixed_id_format"] = len(prefixes) > 1

    # 3. Volume distribution is right-skewed (most items small, few large)
    vols = pd.to_numeric(df["Volume_CBM"], errors="coerce").dropna()
    checks["volume_right_skewed"] = float(vols.mean()) > float(vols.median())

    return checks


def check_notebook():
    with open("Store_Optimization_ReasoningRecorder.ipynb") as f:
        nb = json.load(f)

    has_seed = False
    for cell in nb["cells"]:
        if cell["cell_type"] == "code":
            source = "".join(cell["source"])
            if "np.random.seed" in source or "random.seed(" in source:
                has_seed = True
                break

    return {"no_global_random_seed": not has_seed}


if __name__ == "__main__":
    all_checks = {}
    all_checks.update({f"stores.{k}": v for k, v in check_store_master().items()})
    all_checks.update({f"orders.{k}": v for k, v in check_orders().items()})
    all_checks.update({f"skus.{k}": v for k, v in check_skus().items()})
    all_checks.update({f"notebook.{k}": v for k, v in check_notebook().items()})

    print("=" * 60)
    print("  DATA REALISM VERIFICATION")
    print("=" * 60)
    passed = 0
    for name, result in sorted(all_checks.items()):
        symbol = "+" if result else "X"
        status = "PASS" if result else "FAIL"
        print(f"  [{symbol}] {name}: {status}")
        if result:
            passed += 1

    print(f"\n  {passed}/{len(all_checks)} checks passed")
    print("=" * 60)

    if passed == len(all_checks):
        print("  ALL CHECKS PASSED — data looks realistic")
    else:
        print(f"  WARNING: {len(all_checks) - passed} checks failed")
