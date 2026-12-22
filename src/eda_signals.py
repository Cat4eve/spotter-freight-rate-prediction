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
    tr["month"] = tr["date_dt"].dt.to_period("M").astype(str)
    va["month"] = va["date_dt"].dt.to_period("M").astype(str)

    nrm = tr[(tr["rpm"] >= 1.4) & (tr["rpm"] <= 3.7)].copy()

    print("=== 1. QUOTE_SIGNAL BY MONTH IN TRAIN & VALIDATION ===")
    for name, df in [("TRAIN (normal rpm)", nrm), ("VALIDATION", va)]:
        print(f"\n--- {name} ---")
        rows = []
        for m, g in df.groupby("month"):
            d = {
                "month": m,
                "n": len(g),
                "q_mean": g["quote_signal"].mean(),
                "q_std": g["quote_signal"].std(),
                "corr_q_dist": g["quote_signal"].corr(g["distance"]),
                "corr_q_wgt": g["quote_signal"].corr(g["weight"].abs()),
                "corr_q_mkt": g["quote_signal"].corr(g["market_index"]),
                "q_dry": g.loc[g["equipment"] == "Dry Van", "quote_signal"].mean(),
                "q_reefer": g.loc[g["equipment"] == "Reefer", "quote_signal"].mean(),
            }
            if "rpm" in g.columns:
                d["rpm_mean"] = g["rpm"].mean()
                d["sum_q_rpm"] = (g["quote_signal"] + g["rpm"]).mean()
                d["std_q_plus_rpm"] = (g["quote_signal"] + g["rpm"]).std()
                d["std_q_minus_rpm"] = (g["quote_signal"] - g["rpm"]).std()
            rows.append(d)
        print(pd.DataFrame(rows).round(4).to_string(index=False))

    print("\n=== 2. QUOTE_SIGNAL ON OUTLIER RPM ROWS ===")
    outliers = tr[(tr["rpm"] < 1.4) | (tr["rpm"] > 3.7)].copy()
    print(f"Outlier count: {len(outliers)}")
    # Compare quote_signal on Jan-Mar/Jun/Sep outliers vs normal
    pos_months = ["2025-01", "2025-02", "2025-03", "2025-06", "2025-09"]
    sub_out = outliers[outliers["month"].isin(pos_months)]
    print("Outliers in positive-corr months (head 15):")
    print(sub_out[["load_id", "month", "distance", "equipment", "rpm", "quote_signal"]].head(15).to_string(index=False))

    print("\n=== 3. MARKET_INDEX JUMP AROUND 2025-04-16 AND 2025-07-25 ===")
    for center in ["2025-04-16", "2025-07-25"]:
        c = pd.Timestamp(center)
        win = nrm[(nrm["date_dt"] >= c - pd.Timedelta(days=5)) & (nrm["date_dt"] <= c + pd.Timedelta(days=5))]
        daily = win.groupby("date_dt").agg(
            n=("load_id", "count"),
            mean_rpm=("rpm", "mean"),
            mean_mkt=("market_index", "mean"),
            mean_q=("quote_signal", "mean"),
            mean_dist=("distance", "mean"),
        )
        print(f"\nWindow around {center}:")
        print(daily.round(4).to_string())

    print("\n=== 4. CHECK RPM REGIME AROUND APR 16 - JUL 24 vs REST ===")
    nrm["is_mkt_bump"] = (nrm["date_dt"] >= "2025-04-16") & (nrm["date_dt"] <= "2025-07-24")
    print(nrm.groupby("is_mkt_bump").agg(
        n=("load_id", "count"),
        mean_rpm=("rpm", "mean"),
        mean_mkt=("market_index", "mean"),
    ).to_string())

    print("\n=== 5. CHECK IF RPM HAS DAY-OF-YEAR / HOLIDAY SPIKES ===")
    daily_all = nrm.groupby("date_dt").agg(
        n=("load_id", "count"),
        mean_rpm=("rpm", "mean"),
        mean_mkt=("market_index", "mean"),
        mean_dist=("distance", "mean"),
    )
    # Residualize rpm against distance/equipment roughly
    nrm["eq_base"] = nrm["equipment"].map({"Dry Van": 0.0, "Flatbed": 0.17, "Reefer": 0.27})
    print("Top 15 highest daily mean_rpm dates:")
    print(daily_all.nlargest(15, "mean_rpm").round(4).to_string())
    print("Bottom 15 lowest daily mean_rpm dates:")
    print(daily_all.nsmallest(15, "mean_rpm").round(4).to_string())

    print("\n=== 6. HOW MUCH VARIANCE IN RPM IS EXPLAINED WITHOUT QUOTE_SIGNAL? ===")
    # Check lane-level RPM repeatability
    lane_eq = nrm.groupby(["pickup", "delivery", "equipment"])["rpm"].agg(["count", "mean", "std"])
    print("Within (pickup, delivery, equipment) std of rpm (for count >= 5):")
    sub_le = lane_eq[lane_eq["count"] >= 5]
    print(sub_le["std"].describe().to_string())


if __name__ == "__main__":
    main()
