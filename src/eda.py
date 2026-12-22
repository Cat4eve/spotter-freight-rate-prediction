from __future__ import annotations

import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "eda_outputs"
OUT_DIR.mkdir(exist_ok=True)


def haversine_miles(lat1, lon1, lat2, lon2):
    r_miles = 3958.7613
    lat1_r, lon1_r, lat2_r, lon2_r = map(np.radians, [lat1, lon1, lat2, lon2])
    dlat = lat2_r - lat1_r
    dlon = lon2_r - lon1_r
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1_r) * np.cos(lat2_r) * np.sin(dlon / 2.0) ** 2
    c = 2 * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))
    return r_miles * c


def print_section(title: str) -> None:
    print(f"\n{'=' * 80}\n{title}\n{'=' * 80}")


def inspect_basic(df: pd.DataFrame, name: str) -> None:
    print_section(f"BASIC OVERVIEW: {name}")
    print(f"Shape: {df.shape}")
    print("\nColumns & dtypes:")
    print(df.dtypes)
    print("\nMissing values:")
    missing = df.isna().sum()
    print(missing[missing > 0] if (missing > 0).any() else "None")
    print(f"\nExact duplicate rows: {df.duplicated().sum()}")
    if "load_id" in df.columns:
        print(f"Duplicate load_id: {df['load_id'].duplicated().sum()}")
    non_id_cols = [c for c in df.columns if c != "load_id"]
    print(f"Duplicate rows excluding load_id: {df.duplicated(subset=non_id_cols).sum()}")

    print("\nNumeric summary:")
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    if num_cols:
        print(df[num_cols].describe(percentiles=[0.001, 0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99, 0.999]).T.to_string())

    print("\nCategorical / string columns summary:")
    obj_cols = [c for c in df.columns if c not in num_cols and c != "load_id"]
    for c in obj_cols:
        s = df[c].astype("string")
        vc = s.value_counts(dropna=False)
        print(f"\n- {c}: nunique={s.nunique(dropna=True)}, nulls={s.isna().sum()}")
        print(vc.head(10).to_string())


def inspect_data_quality(df: pd.DataFrame, name: str) -> pd.DataFrame:
    print_section(f"DATA QUALITY AUDIT: {name}")
    d = df.copy()
    d["date_parsed"] = pd.to_datetime(d["date"], errors="coerce")
    print(f"Unparseable dates: {d['date_parsed'].isna().sum()}")
    if d["date_parsed"].notna().any():
        print(f"Date range: {d['date_parsed'].min().date()} to {d['date_parsed'].max().date()}")
        print(f"Unique dates: {d['date_parsed'].nunique()}")
        # Check missing days in range
        all_days = pd.date_range(d["date_parsed"].min(), d["date_parsed"].max(), freq="D")
        missing_days = sorted(set(all_days) - set(d["date_parsed"].dropna().unique()))
        print(f"Missing calendar days in range ({len(missing_days)}): {[x.strftime('%Y-%m-%d') for x in missing_days[:15]]}")

    # String whitespace / casing anomalies
    for col in ["pickup", "delivery", "equipment"]:
        if col in d.columns:
            s = d[col].dropna().astype(str)
            ws = (s != s.str.strip()).sum()
            multi_space = s.str.contains(r"\s{2,}", regex=True).sum()
            print(f"{col}: leading/trailing whitespace={ws}, multi-space={multi_space}")

    # Equipment unique values
    if "equipment" in d.columns:
        print("\nEquipment value counts (exact):")
        print(d["equipment"].value_counts(dropna=False).to_string())

    # Numeric sanity checks
    for col in ["distance", "weight", "market_index", "quote_signal", "posted_rate"]:
        if col in d.columns:
            neg = (d[col] < 0).sum()
            zero = (d[col] == 0).sum()
            print(f"{col}: <0={neg}, ==0={zero}, NaN={d[col].isna().sum()}")

    # Coordinate checks
    if {"pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon"}.issubset(d.columns):
        # Check US-like bounding box and zero/extreme coords
        for prefix in ["pickup", "delivery"]:
            lat = d[f"{prefix}_lat"]
            lon = d[f"{prefix}_lon"]
            out_us = ((lat < 20) | (lat > 55) | (lon < -130) | (lon > -60)).sum()
            print(f"{prefix} coords outside rough contiguous US box [20..55, -130..-60]: {out_us}")

        # City -> coordinate consistency
        for prefix in ["pickup", "delivery"]:
            city_col = prefix
            grp = d.groupby(city_col, dropna=True)[[f"{prefix}_lat", f"{prefix}_lon"]].agg(["nunique", "std", "min", "max"])
            multi_coord_cities = grp[(grp[(f"{prefix}_lat", "nunique")] > 1) | (grp[(f"{prefix}_lon", "nunique")] > 1)]
            print(f"{prefix} cities with >1 distinct (lat, lon): {len(multi_coord_cities)}")
            if len(multi_coord_cities) > 0:
                print(multi_coord_cities.head(10).to_string())

        # Same pickup and delivery city
        same_city = (d["pickup"] == d["delivery"]).sum()
        print(f"pickup == delivery city rows: {same_city}")

        # Haversine vs reported distance
        d["haversine_mi"] = haversine_miles(
            d["pickup_lat"], d["pickup_lon"], d["delivery_lat"], d["delivery_lon"]
        )
        valid_dist = d["haversine_mi"].notna() & d["distance"].notna() & (d["haversine_mi"] > 0)
        ratio = d.loc[valid_dist, "distance"] / d.loc[valid_dist, "haversine_mi"]
        print("\nDistance / Haversine ratio quantiles:")
        print(ratio.quantile([0.0, 0.001, 0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99, 0.999, 1.0]).to_string())
        anomalous_ratio = d.loc[valid_dist & ((ratio < 0.95) | (ratio > 2.0))]
        print(f"Rows with distance/haversine < 0.95 or > 2.0: {len(anomalous_ratio)}")
        if len(anomalous_ratio) > 0:
            cols = ["load_id", "pickup", "delivery", "distance", "haversine_mi", "weight", "equipment", "date"]
            if "posted_rate" in d.columns:
                cols.append("posted_rate")
            print(anomalous_ratio[cols].head(10).to_string())

        # Same lane distance consistency
        lane_dist = d.groupby(["pickup", "delivery"], dropna=True)["distance"].agg(["count", "nunique", "min", "max", "std"])
        var_lane_dist = lane_dist[lane_dist["nunique"] > 1]
        print(f"\nLanes (pickup, delivery) with >1 distinct distance: {len(var_lane_dist)} / {len(lane_dist)}")
        if len(var_lane_dist) > 0:
            print(var_lane_dist.sort_values("std", ascending=False).head(15).to_string())

    if "posted_rate" in d.columns:
        d["rpm"] = d["posted_rate"] / d["distance"].replace(0, np.nan)
        print("\nRate per mile (posted_rate / distance) quantiles:")
        print(d["rpm"].quantile([0.0, 0.001, 0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99, 0.999, 1.0]).to_string())
        print("\nTop 10 highest posted_rate rows:")
        print(d.nlargest(10, "posted_rate")[["load_id", "pickup", "delivery", "distance", "equipment", "weight", "date", "market_index", "quote_signal", "posted_rate", "rpm"]].to_string())
        print("\nTop 10 lowest posted_rate rows:")
        print(d.nsmallest(10, "posted_rate")[["load_id", "pickup", "delivery", "distance", "equipment", "weight", "date", "market_index", "quote_signal", "posted_rate", "rpm"]].to_string())
        print("\nTop 10 highest rpm rows:")
        print(d.nlargest(10, "rpm")[["load_id", "pickup", "delivery", "distance", "equipment", "weight", "date", "market_index", "quote_signal", "posted_rate", "rpm"]].to_string())
        print("\nTop 10 lowest rpm rows:")
        print(d.nsmallest(10, "rpm")[["load_id", "pickup", "delivery", "distance", "equipment", "weight", "date", "market_index", "quote_signal", "posted_rate", "rpm"]].to_string())

    return d


def inspect_relationships_and_shift(train: pd.DataFrame, val: pd.DataFrame, dec: pd.DataFrame) -> None:
    print_section("TRAIN vs VALIDATION vs DECEMBER COMPARISON")

    for col in ["pickup", "delivery", "equipment"]:
        tr_set = set(train[col].dropna().unique())
        va_set = set(val[col].dropna().unique())
        de_set = set(dec[col].dropna().unique()) if col in dec.columns else set()
        print(f"{col}: train={len(tr_set)}, val={len(va_set)}, val-train={va_set - tr_set}, dec-train={de_set - tr_set}")

    tr_lanes = set(zip(train["pickup"], train["delivery"]))
    va_lanes = set(zip(val["pickup"], val["delivery"]))
    de_lanes = set(zip(dec["pickup"], dec["delivery"]))
    print(f"Lanes: train={len(tr_lanes)}, val={len(va_lanes)}, unseen in val={len(va_lanes - tr_lanes)}")
    print(f"December lane in train? {de_lanes.issubset(tr_lanes)}, in val? {de_lanes.issubset(va_lanes)}")

    # Check Lexington -> Fort Wayne in train and val
    lex_fw_tr = train[(train["pickup"] == "Lexington") & (train["delivery"] == "Fort Wayne")]
    lex_fw_va = val[(val["pickup"] == "Lexington") & (val["delivery"] == "Fort Wayne")]
    print(f"\nLexington -> Fort Wayne rows: train={len(lex_fw_tr)}, val={len(lex_fw_va)}")
    if len(lex_fw_tr) > 0:
        print("Train Lexington -> Fort Wayne summary:")
        print(lex_fw_tr[["distance", "equipment", "weight", "market_index", "quote_signal", "posted_rate"]].describe().to_string())
        print(lex_fw_tr.head(10).to_string())
    if len(lex_fw_va) > 0:
        print("Val Lexington -> Fort Wayne summary:")
        print(lex_fw_va[["distance", "equipment", "weight", "market_index", "quote_signal"]].describe().to_string())

    # Check city coords for Lexington and Fort Wayne
    for role, city in [("pickup", "Lexington"), ("delivery", "Fort Wayne")]:
        sub = train[train[role] == city][[f"{role}_lat", f"{role}_lon"]].drop_duplicates()
        print(f"Coords for {role}={city}: {sub.to_dict(orient='records')}")

    # Temporal trends by month
    print("\nTrain monthly stats:")
    train["month"] = train["date_parsed"].dt.to_period("M")
    monthly_tr = train.groupby("month").agg(
        rows=("load_id", "count"),
        mean_rate=("posted_rate", "mean"),
        median_rate=("posted_rate", "median"),
        mean_rpm=("rpm", "mean"),
        mean_dist=("distance", "mean"),
        mean_weight=("weight", "mean"),
        mean_mkt=("market_index", "mean"),
        mean_quote=("quote_signal", "mean"),
    )
    print(monthly_tr.to_string())

    print("\nValidation monthly stats:")
    val["month"] = val["date_parsed"].dt.to_period("M")
    monthly_va = val.groupby("month").agg(
        rows=("load_id", "count"),
        mean_dist=("distance", "mean"),
        mean_weight=("weight", "mean"),
        mean_mkt=("market_index", "mean"),
        mean_quote=("quote_signal", "mean"),
    )
    print(monthly_va.to_string())

    # Equipment breakdown in train
    print("\nTrain stats by equipment:")
    eq_stats = train.groupby("equipment", dropna=False).agg(
        rows=("load_id", "count"),
        mean_rate=("posted_rate", "mean"),
        median_rate=("posted_rate", "median"),
        mean_rpm=("rpm", "mean"),
        mean_dist=("distance", "mean"),
        mean_weight=("weight", "mean"),
    )
    print(eq_stats.to_string())

    # Day of week breakdown in train
    train["dow"] = train["date_parsed"].dt.day_name()
    print("\nTrain stats by day of week:")
    dow_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    dow_stats = train.groupby("dow").agg(
        rows=("load_id", "count"),
        mean_rate=("posted_rate", "mean"),
        mean_rpm=("rpm", "mean"),
        mean_mkt=("market_index", "mean"),
        mean_quote=("quote_signal", "mean"),
    ).reindex(dow_order)
    print(dow_stats.to_string())

    # Correlations with posted_rate and rpm
    num_cols = ["pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon", "distance", "haversine_mi", "weight", "market_index", "quote_signal", "posted_rate", "rpm"]
    print("\nPearson correlation with posted_rate and rpm (train):")
    corr = train[num_cols].corr()[["posted_rate", "rpm"]]
    print(corr.to_string())


def make_eda_plots(train: pd.DataFrame, val: pd.DataFrame) -> None:
    # 1. Target and RPM distributions
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    train["posted_rate"].dropna().hist(bins=60, ax=axes[0], color="#064A56", alpha=0.85)
    axes[0].set_title("posted_rate distribution")
    np.log1p(train["posted_rate"].clip(lower=0)).dropna().hist(bins=60, ax=axes[1], color="#1F7A8C", alpha=0.85)
    axes[1].set_title("log1p(posted_rate) distribution")
    train["rpm"].dropna().clip(upper=train["rpm"].quantile(0.995)).hist(bins=60, ax=axes[2], color="#2A9D8F", alpha=0.85)
    axes[2].set_title("Rate per mile (clipped 99.5%)")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "target_distributions.png", dpi=150)
    plt.close(fig)

    # 2. Daily time series across train and validation
    fig, axes = plt.subplots(3, 1, figsize=(14, 9), sharex=True)
    tr_daily = train.groupby("date_parsed").agg(
        count=("load_id", "count"),
        rpm=("rpm", "mean"),
        mkt=("market_index", "mean"),
        quote=("quote_signal", "mean"),
    )
    va_daily = val.groupby("date_parsed").agg(
        count=("load_id", "count"),
        mkt=("market_index", "mean"),
        quote=("quote_signal", "mean"),
    )
    axes[0].plot(tr_daily.index, tr_daily["rpm"], label="Train mean RPM", color="#064A56")
    axes[0].set_title("Daily Mean Rate per Mile (Train)")
    axes[0].grid(alpha=0.3)

    axes[1].plot(tr_daily.index, tr_daily["mkt"], label="Train market_index", color="#1F7A8C")
    axes[1].plot(va_daily.index, va_daily["mkt"], label="Val market_index", color="#E76F51")
    axes[1].set_title("Daily Mean market_index (Train vs Validation)")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    axes[2].plot(tr_daily.index, tr_daily["quote"], label="Train quote_signal", color="#2A9D8F")
    axes[2].plot(va_daily.index, va_daily["quote"], label="Val quote_signal", color="#E76F51")
    axes[2].set_title("Daily Mean quote_signal (Train vs Validation)")
    axes[2].legend()
    axes[2].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "daily_timeseries.png", dpi=150)
    plt.close(fig)


def main() -> None:
    train_raw = pd.read_csv(ROOT / "train-test.csv")
    val_raw = pd.read_csv(ROOT / "validation.csv")
    dec_raw = pd.read_csv(ROOT / "december-chart-inputs.csv")
    tmpl_raw = pd.read_csv(ROOT / "validation-predictions-template.csv")

    print_section("TEMPLATE CHECK")
    print(f"Template shape: {tmpl_raw.shape}, columns: {list(tmpl_raw.columns)}")
    print(f"Template IDs exact match validation IDs (order included): {(tmpl_raw['load_id'] == val_raw['load_id']).all()}")

    inspect_basic(train_raw, "train-test.csv")
    inspect_basic(val_raw, "validation.csv")
    inspect_basic(dec_raw, "december-chart-inputs.csv")

    train_clean = inspect_data_quality(train_raw, "train-test.csv")
    val_clean = inspect_data_quality(val_raw, "validation.csv")
    inspect_relationships_and_shift(train_clean, val_clean, dec_raw)
    make_eda_plots(train_clean, val_clean)
    print("\nSaved EDA plots to:", OUT_DIR)


if __name__ == "__main__":
    main()
