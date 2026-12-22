from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    tr = pd.read_csv(ROOT / "train-test.csv")
    va = pd.read_csv(ROOT / "validation.csv")
    tr["date_dt"] = pd.to_datetime(tr["date"])
    va["date_dt"] = pd.to_datetime(va["date"])
    tr["rpm"] = tr["posted_rate"] / tr["distance"]

    nrm = tr[(tr["rpm"] >= 1.4) & (tr["rpm"] <= 3.7)].copy()

    print("=== 1. MARKET_INDEX WITHIN-DAY VARIATION ===")
    tr_mkt_daily_std = tr.groupby("date_dt")["market_index"].std().describe()
    va_mkt_daily_std = va.groupby("date_dt")["market_index"].std().describe()
    print("Train within-day std of market_index:\n", tr_mkt_daily_std.to_string())
    print("Val within-day std of market_index:\n", va_mkt_daily_std.to_string())

    # Check if market_index depends on pickup/delivery/equipment after removing daily mean
    tr["mkt_resid"] = tr["market_index"] - tr.groupby("date_dt")["market_index"].transform("mean")
    print("Market_index residual mean by equipment:")
    print(tr.groupby("equipment")["mkt_resid"].mean().to_string())
    print("Market_index residual mean top/bottom 5 pickups:")
    pu_m = tr.groupby("pickup")["mkt_resid"].mean().sort_values()
    print(pu_m.head(5).to_string())
    print(pu_m.tail(5).to_string())

    print("\n=== 2. DISTANCE vs RPM CURVE (NORMAL ROWS) ===")
    nrm["dist_bin"] = pd.cut(nrm["distance"], bins=[0, 150, 250, 400, 600, 900, 1300, 1800, 2500, 4000])
    print(nrm.groupby("dist_bin", observed=False)["rpm"].agg(["count", "mean", "std", "median"]).to_string())

    print("\n=== 3. WEIGHT (ABS) vs RPM FOR DRY VAN (NORMAL ROWS) ===")
    dv = nrm[nrm["equipment"] == "Dry Van"].copy()
    dv["abs_w"] = dv["weight"].abs()
    dv["w_bin"] = pd.cut(dv["abs_w"], bins=[0, 15000, 25000, 30000, 35000, 40000, 47499, 48000])
    print(dv.groupby("w_bin", observed=False)["rpm"].agg(["count", "mean", "std"]).to_string())

    print("\n=== 4. CHECK HOLIDAY / SEASONAL EFFECTS ON RPM ===")
    # Group by date and subtract equipment/distance baseline roughly via simple OLS or group
    # Quick check around US holidays in 2025: Memorial Day (May 26), July 4, Labor Day (Sep 1)
    for hol, d_str in [("Memorial Day", "2025-05-26"), ("July 4th", "2025-07-04"), ("Labor Day", "2025-09-01")]:
        c = pd.Timestamp(d_str)
        win = nrm[(nrm["date_dt"] >= c - pd.Timedelta(days=4)) & (nrm["date_dt"] <= c + pd.Timedelta(days=4))]
        print(f"\nAround {hol} ({d_str}):")
        print(win.groupby("date_dt").agg(
            n=("load_id", "count"),
            mean_rpm=("rpm", "mean"),
            mean_mkt=("market_index", "mean"),
            mean_dist=("distance", "mean"),
        ).round(4).to_string())

    print("\n=== 5. CHECK IF MISSINGNESS IN WEIGHT / MARKET_INDEX IS RANDOM OR STRUCTURED ===")
    tr["na_w"] = tr["weight"].isna()
    tr["na_m"] = tr["market_index"].isna()
    va["na_w"] = va["weight"].isna()
    va["na_m"] = va["market_index"].isna()
    print("Train missingness by month:")
    print(tr.groupby(tr["date_dt"].dt.to_period("M"))[["na_w", "na_m"]].mean().round(4).to_string())
    print("Val missingness by month:")
    print(va.groupby(va["date_dt"].dt.to_period("M"))[["na_w", "na_m"]].mean().round(4).to_string())

    print("\n=== 6. CHECK DECEMBER LANE (LEXINGTON -> FORT WAYNE) IN DETAIL ===")
    dec_lane = nrm[(nrm["pickup"] == "Lexington") & (nrm["delivery"] == "Fort Wayne") & (nrm["equipment"] == "Dry Van")]
    print(f"Train Dry Van Lexington -> Fort Wayne rows: {len(dec_lane)}")
    print(dec_lane[["date", "distance", "weight", "market_index", "posted_rate", "rpm"]].to_string(index=False))


if __name__ == "__main__":
    main()
