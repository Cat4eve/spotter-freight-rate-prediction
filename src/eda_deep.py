from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent.parent


def haversine_miles(lat1, lon1, lat2, lon2):
    r_miles = 3958.7613
    lat1_r, lon1_r, lat2_r, lon2_r = map(np.radians, [lat1, lon1, lat2, lon2])
    dlat = lat2_r - lat1_r
    dlon = lon2_r - lon1_r
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1_r) * np.cos(lat2_r) * np.sin(dlon / 2.0) ** 2
    return r_miles * 2 * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def main() -> None:
    tr = pd.read_csv(ROOT / "train-test.csv")
    va = pd.read_csv(ROOT / "validation.csv")
    tr["date_dt"] = pd.to_datetime(tr["date"])
    va["date_dt"] = pd.to_datetime(va["date"])
    tr["rpm"] = tr["posted_rate"] / tr["distance"]
    tr["month"] = tr["date_dt"].dt.to_period("M").astype(str)
    va["month"] = va["date_dt"].dt.to_period("M").astype(str)

    print("=== 1. RPM OUTLIER STRUCTURE ===")
    for lo, hi, label in [
        (0, 1.0, "rpm < 1.0"),
        (1.0, 1.5, "1.0 <= rpm < 1.5"),
        (1.5, 3.6, "1.5 <= rpm <= 3.6"),
        (3.6, 5.0, "3.6 < rpm <= 5.0"),
        (5.0, 100.0, "rpm > 5.0"),
    ]:
        sub = tr[(tr["rpm"] >= lo) & (tr["rpm"] < hi)]
        print(f"{label:20s}: count={len(sub):5d} ({len(sub)/len(tr)*100:5.2f}%), rpm min={sub['rpm'].min() if len(sub) else np.nan:.3f}, max={sub['rpm'].max() if len(sub) else np.nan:.3f}")

    # Check if extreme RPM rows are correlated with negative weight, missing market_index, equipment, or month
    tr["is_low_rpm"] = tr["rpm"] < 1.2
    tr["is_high_rpm"] = tr["rpm"] > 4.0
    print("\nLow/High RPM vs negative weight / missing weight / missing market_index:")
    for flag in ["is_low_rpm", "is_high_rpm"]:
        sub = tr[tr[flag]]
        print(
            f"{flag}: n={len(sub)}, neg_weight={(sub['weight'] < 0).mean():.3f} (overall {(tr['weight'] < 0).mean():.3f}), "
            f"na_weight={sub['weight'].isna().mean():.3f}, na_mkt={sub['market_index'].isna().mean():.3f}"
        )
    print("\nHigh/Low RPM counts by month:")
    print(tr.groupby("month")[["is_low_rpm", "is_high_rpm"]].sum().to_string())

    # Compare outlier posted_rate to lane+equipment median RPM
    normal = tr[(tr["rpm"] >= 1.2) & (tr["rpm"] <= 4.0)]
    eq_med_rpm = normal.groupby("equipment")["rpm"].median()
    print("\nNormal RPM median by equipment:")
    print(eq_med_rpm.to_string())
    for flag, desc in [("is_low_rpm", "Low RPM"), ("is_high_rpm", "High RPM")]:
        sub = tr[tr[flag]].copy()
        sub["expected_rpm"] = sub["equipment"].map(eq_med_rpm)
        sub["ratio_to_eq_med"] = sub["rpm"] / sub["expected_rpm"]
        print(f"\n{desc} ratio to equipment median RPM quantiles:")
        print(sub["ratio_to_eq_med"].quantile([0.05, 0.25, 0.5, 0.75, 0.95]).to_string())

    print("\n=== 2. WEIGHT ANOMALIES ===")
    print(f"Train weight < 0: {(tr['weight'] < 0).sum()} ({(tr['weight'] < 0).mean()*100:.2f}%), range: [{tr.loc[tr['weight']<0, 'weight'].min()}, {tr.loc[tr['weight']<0, 'weight'].max()}]")
    print(f"Val   weight < 0: {(va['weight'] < 0).sum()} ({(va['weight'] < 0).mean()*100:.2f}%), range: [{va.loc[va['weight']<0, 'weight'].min()}, {va.loc[va['weight']<0, 'weight'].max()}]")
    print(f"Train weight == 47500: {(tr['weight'] == 47500).sum()}, weight > 47500: {(tr['weight'] > 47500).sum()}")
    print(f"Val   weight == 47500: {(va['weight'] == 47500).sum()}, weight > 47500: {(va['weight'] > 47500).sum()}")
    print("Train weight < 10000 (but >=0):", ((tr["weight"] >= 0) & (tr["weight"] < 10000)).sum())
    print("Train positive weight quantiles:", tr.loc[tr["weight"] > 0, "weight"].quantile([0.0, 0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99, 1.0]).to_dict())
    print("Train abs(weight) quantiles:", tr["weight"].abs().quantile([0.0, 0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99, 1.0]).to_dict())
    # Check whether negative weight rows have lower posted_rate/rpm or normal-looking positive-weight rpm
    print("Normal-RPM rows mean RPM when weight < 0 vs weight in [10k, 25k) vs [25k, 35k) vs [35k, 47.5k]:")
    nrm = normal.copy()
    nrm["w_bucket"] = pd.cut(nrm["weight"], bins=[-1e9, 0, 20000, 30000, 40000, 1e9])
    print(nrm.groupby("w_bucket", observed=False)["rpm"].agg(["count", "mean", "median"]).to_string())
    print("Same by abs(weight) bucket when weight < 0:")
    neg_nrm = nrm[nrm["weight"] < 0].copy()
    neg_nrm["abs_w_bucket"] = pd.cut(neg_nrm["weight"].abs(), bins=[0, 20000, 30000, 40000, 1e9])
    print(neg_nrm.groupby("abs_w_bucket", observed=False)["rpm"].agg(["count", "mean", "median"]).to_string())

    print("\n=== 3. QUOTE_SIGNAL & MARKET_INDEX INVESTIGATION ===")
    # Check within-month correlation of quote_signal and market_index with rpm (normal rows)
    print("Within-month correlations with rpm (for normal rows 1.2 <= rpm <= 4.0):")
    rows = []
    for m, grp in nrm.groupby("month"):
        rows.append({
            "month": m,
            "n": len(grp),
            "mean_rpm": grp["rpm"].mean(),
            "mean_mkt": grp["market_index"].mean(),
            "mean_quote": grp["quote_signal"].mean(),
            "corr_mkt_rpm": grp["market_index"].corr(grp["rpm"]),
            "corr_quote_rpm": grp["quote_signal"].corr(grp["rpm"]),
            "corr_weight_rpm": grp["weight"].corr(grp["rpm"]),
            "corr_dist_rpm": grp["distance"].corr(grp["rpm"]),
        })
    print(pd.DataFrame(rows).to_string(index=False))

    # Check quote_signal by equipment, city, or date
    print("\nquote_signal mean by equipment in train & val:")
    print("Train:", tr.groupby("equipment")["quote_signal"].agg(["mean", "std"]).to_dict())
    print("Val:  ", va.groupby("equipment")["quote_signal"].agg(["mean", "std"]).to_dict())

    # Check daily exact step-changes in quote_signal
    daily_q = tr.groupby("date_dt")["quote_signal"].agg(["mean", "std"])
    daily_q["diff"] = daily_q["mean"].diff()
    print("\nLargest day-over-day jumps in mean(quote_signal) in train:")
    print(daily_q.reindex(daily_q["diff"].abs().nlargest(12).index).to_string())

    daily_m = tr.groupby("date_dt")["market_index"].agg(["mean", "std"])
    daily_m["diff"] = daily_m["mean"].diff()
    print("\nLargest day-over-day jumps in mean(market_index) in train:")
    print(daily_m.reindex(daily_m["diff"].abs().nlargest(10).index).to_string())

    print("\n=== 4. CITY COORDINATES & NEW CITIES IN VALIDATION ===")
    tr_cities = tr[["pickup", "pickup_lat", "pickup_lon"]].drop_duplicates().rename(
        columns={"pickup": "city", "pickup_lat": "lat", "pickup_lon": "lon"}
    )
    va_cities = va[["pickup", "pickup_lat", "pickup_lon"]].drop_duplicates().rename(
        columns={"pickup": "city", "pickup_lat": "lat", "pickup_lon": "lon"}
    )
    all_cities = pd.concat([tr_cities, va_cities]).drop_duplicates()
    print(f"Total unique cities across train+val: {len(all_cities)}")
    # Check if any two cities have very close coordinates (< 50 miles)
    coords = all_cities.reset_index(drop=True)
    close_pairs = []
    for i in range(len(coords)):
        for j in range(i + 1, len(coords)):
            d = haversine_miles(coords.loc[i, "lat"], coords.loc[i, "lon"], coords.loc[j, "lat"], coords.loc[j, "lon"])
            if d < 60:
                close_pairs.append((coords.loc[i, "city"], coords.loc[j, "city"], round(d, 2)))
    print(f"City pairs < 60 miles apart in lat/lon ({len(close_pairs)}): {close_pairs}")

    new_cities = sorted(set(va_cities["city"]) - set(tr_cities["city"]))
    print(f"\nNew cities in validation ({len(new_cities)}):")
    print(va_cities[va_cities["city"].isin(new_cities)].sort_values("city").to_string(index=False))
    # Count rows in validation involving new cities
    has_new_pu = va["pickup"].isin(new_cities)
    has_new_de = va["delivery"].isin(new_cities)
    print(f"Validation rows with new pickup={has_new_pu.sum()}, new delivery={has_new_de.sum()}, either={(has_new_pu | has_new_de).sum()} / {len(va)}")

    # Check if city coordinates in train vs val match for shared cities
    merged_c = tr_cities.merge(va_cities, on="city", suffixes=("_tr", "_va"))
    diff_c = merged_c[(merged_c["lat_tr"] != merged_c["lat_va"]) | (merged_c["lon_tr"] != merged_c["lon_va"])]
    print(f"Shared cities with differing lat/lon between train and val: {len(diff_c)}")

    # Check city-level mean RPM residuals in train
    print("\n=== 5. DO CITIES OR COORDINATES DRIVE RPM? ===")
    print("Top 10 highest and lowest pickup city mean RPM (normal rows):")
    pu_rpm = nrm.groupby("pickup")["rpm"].agg(["count", "mean", "std"]).sort_values("mean")
    print("Lowest 10 pickups:\n", pu_rpm.head(10).to_string())
    print("Highest 10 pickups:\n", pu_rpm.tail(10).to_string())

    de_rpm = nrm.groupby("delivery")["rpm"].agg(["count", "mean", "std"]).sort_values("mean")
    print("Lowest 10 deliveries:\n", de_rpm.head(10).to_string())
    print("Highest 10 deliveries:\n", de_rpm.tail(10).to_string())


if __name__ == "__main__":
    main()
