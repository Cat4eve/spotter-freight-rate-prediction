from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error, r2_score, root_mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from cleaning import (
    CLEAN_RPM_MAX,
    CLEAN_RPM_MIN,
    clean_features,
    filter_target_outliers,
    fit_cleaning_params,
)


ROOT = Path(__file__).resolve().parent.parent


@dataclass
class SplitFold:
    name: str
    train_idx: np.ndarray
    val_idx: np.ndarray


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, distance: np.ndarray) -> Dict[str, float]:
    y_pred_pos = np.clip(y_pred, 1.0, None)
    return {
        "n": int(len(y_true)),
        "mae": float(mean_absolute_error(y_true, y_pred_pos)),
        "rmse": float(root_mean_squared_error(y_true, y_pred_pos)),
        "mape_pct": float(mean_absolute_percentage_error(y_true, y_pred_pos) * 100.0),
        "r2": float(r2_score(y_true, y_pred_pos)),
        "rpm_mae": float(mean_absolute_error(y_true / distance, y_pred_pos / distance)),
    }


def evaluate_predictions(
    val_raw: pd.DataFrame,
    y_pred: np.ndarray,
) -> Dict[str, Dict[str, float]]:
    """Report metrics on both clean pricing rows and full raw validation rows."""
    y_true = val_raw["posted_rate"].to_numpy()
    dist = val_raw["distance"].to_numpy()
    rpm = y_true / dist
    clean_mask = (rpm >= CLEAN_RPM_MIN) & (rpm <= CLEAN_RPM_MAX)

    return {
        "clean": compute_metrics(y_true[clean_mask], y_pred[clean_mask], dist[clean_mask]),
        "raw_all": compute_metrics(y_true, y_pred, dist),
    }


def get_primary_holdout_split(df: pd.DataFrame) -> SplitFold:
    """Last 61 days (Sep-Oct 2025) matching the 61-day Nov-Dec validation horizon."""
    dt = pd.to_datetime(df["date"])
    train_mask = dt < "2025-09-01"
    val_mask = dt >= "2025-09-01"
    return SplitFold(
        name="Holdout_SepOct_61d",
        train_idx=np.flatnonzero(train_mask),
        val_idx=np.flatnonzero(val_mask),
    )


def get_expanding_temporal_folds(df: pd.DataFrame) -> List[SplitFold]:
    """3-fold expanding-window CV with 2-month validation blocks."""
    dt = pd.to_datetime(df["date"])
    windows = [
        ("Fold1_MayJun", "2025-05-01", "2025-07-01"),
        ("Fold2_JulAug", "2025-07-01", "2025-09-01"),
        ("Fold3_SepOct", "2025-09-01", "2025-11-01"),
    ]
    folds: List[SplitFold] = []
    for name, val_start, val_end in windows:
        tr_mask = dt < val_start
        va_mask = (dt >= val_start) & (dt < val_end)
        folds.append(SplitFold(name=name, train_idx=np.flatnonzero(tr_mask), val_idx=np.flatnonzero(va_mask)))
    return folds


def get_unseen_city_temporal_split(
    df: pd.DataFrame,
    n_holdout_cities: int = 8,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[str]]:
    """
    Temporal + spatial cold-start split:
    Holds out `n_holdout_cities` cities completely from the Jan-Aug training set,
    then partitions the Sep-Oct validation set into seen-city loads and unseen-city loads.
    """
    rng = np.random.default_rng(seed)
    cities = sorted(df["pickup"].astype(str).str.strip().unique())
    holdout_cities = sorted(rng.choice(cities, size=n_holdout_cities, replace=False).tolist())
    holdout_set = set(holdout_cities)

    dt = pd.to_datetime(df["date"])
    touches_holdout = df["pickup"].isin(holdout_set) | df["delivery"].isin(holdout_set)

    train_idx = np.flatnonzero((dt < "2025-09-01") & (~touches_holdout))
    val_seen_idx = np.flatnonzero((dt >= "2025-09-01") & (~touches_holdout))
    val_unseen_idx = np.flatnonzero((dt >= "2025-09-01") & touches_holdout)
    return train_idx, val_seen_idx, val_unseen_idx, holdout_cities


def build_simple_baseline() -> Pipeline:
    """Simple linear baseline predicting posted_rate from core tabular features."""
    num_cols = ["distance", "weight", "market_index", "pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon"]
    cat_cols = ["equipment"]
    pre = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
        ]
    )
    return Pipeline([("pre", pre), ("model", Ridge(alpha=1.0))])


def run_baseline_benchmark(df: pd.DataFrame) -> None:
    print("=== CLEANING AUDIT ON FULL train-test.csv ===")
    params_all = fit_cleaning_params(df)
    _, audit_all = clean_features(df, params_all)
    clean_all, out_all = filter_target_outliers(df)
    print(f"Cleaning params (full train): weight_median={params_all.weight_median:.1f}, mkt_median={params_all.market_index_median:.5f}")
    print(f"Feature cleaning audit: {audit_all}")
    print(f"Target outlier filter: kept {len(clean_all)} / {len(df)} ({len(clean_all)/len(df)*100:.2f}%), removed {len(out_all)} ({len(out_all)/len(df)*100:.2f}%)")

    feature_cols = ["distance", "weight", "market_index", "pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon", "equipment"]

    print("\n=== EXPANDING-WINDOW TEMPORAL CV (SIMPLE RIDGE BASELINE) ===")
    folds = get_expanding_temporal_folds(df)
    fold_clean_maes: List[float] = []
    fold_clean_rmses: List[float] = []
    for fold in folds:
        tr_raw = df.iloc[fold.train_idx].copy()
        va_raw = df.iloc[fold.val_idx].copy()

        params = fit_cleaning_params(tr_raw)
        tr_feat, _ = clean_features(tr_raw, params)
        va_feat, _ = clean_features(va_raw, params)
        tr_clean, tr_out = filter_target_outliers(tr_feat)

        model = build_simple_baseline()
        model.fit(tr_clean[feature_cols], tr_clean["posted_rate"])
        preds = model.predict(va_feat[feature_cols])

        res = evaluate_predictions(va_raw, preds)
        fold_clean_maes.append(res["clean"]["mae"])
        fold_clean_rmses.append(res["clean"]["rmse"])
        print(
            f"{fold.name:15s} | tr_clean={len(tr_clean):5d} (dropped {len(tr_out):3d}) | va={len(va_raw):4d} | "
            f"CLEAN MAE=${res['clean']['mae']:6.2f}, RMSE=${res['clean']['rmse']:6.2f}, MAPE={res['clean']['mape_pct']:5.2f}%, R2={res['clean']['r2']:.4f} | "
            f"RAW MAE=${res['raw_all']['mae']:6.2f}, RMSE=${res['raw_all']['rmse']:7.2f}"
        )
    print(f"Mean Expanding CV Clean MAE=${np.mean(fold_clean_maes):.2f}, Clean RMSE=${np.mean(fold_clean_rmses):.2f}")

    print("\n=== UNSEEN-CITY COLD-START + TEMPORAL DIAGNOSTIC (SIMPLE RIDGE BASELINE) ===")
    tr_idx, va_seen_idx, va_unseen_idx, held_out = get_unseen_city_temporal_split(df)
    print(f"Held-out cities (8): {held_out}")
    tr_raw = df.iloc[tr_idx].copy()
    va_seen_raw = df.iloc[va_seen_idx].copy()
    va_unseen_raw = df.iloc[va_unseen_idx].copy()

    params = fit_cleaning_params(tr_raw)
    tr_feat, _ = clean_features(tr_raw, params)
    va_seen_feat, _ = clean_features(va_seen_raw, params)
    va_unseen_feat, _ = clean_features(va_unseen_raw, params)
    tr_clean, _ = filter_target_outliers(tr_feat)

    model = build_simple_baseline()
    model.fit(tr_clean[feature_cols], tr_clean["posted_rate"])

    res_seen = evaluate_predictions(va_seen_raw, model.predict(va_seen_feat[feature_cols]))
    res_unseen = evaluate_predictions(va_unseen_raw, model.predict(va_unseen_feat[feature_cols]))
    # validation.csv has 1447/12000 = 12.06% unseen-city rows and 87.94% seen-city rows
    w_unseen = 1447 / 12000
    w_seen = 1.0 - w_unseen
    comp_mae = w_seen * res_seen["clean"]["mae"] + w_unseen * res_unseen["clean"]["mae"]
    comp_rmse = np.sqrt(w_seen * (res_seen["clean"]["rmse"] ** 2) + w_unseen * (res_unseen["clean"]["rmse"] ** 2))
    print(f"Seen cities   (n={len(va_seen_raw):4d}): CLEAN MAE=${res_seen['clean']['mae']:6.2f}, RMSE=${res_seen['clean']['rmse']:6.2f}, MAPE={res_seen['clean']['mape_pct']:5.2f}%")
    print(f"Unseen cities (n={len(va_unseen_raw):4d}): CLEAN MAE=${res_unseen['clean']['mae']:6.2f}, RMSE=${res_unseen['clean']['rmse']:6.2f}, MAPE={res_unseen['clean']['mape_pct']:5.2f}%")
    print(f"Val-weighted (87.9% seen / 12.1% unseen): CLEAN MAE=${comp_mae:6.2f}, RMSE=${comp_rmse:6.2f}")


if __name__ == "__main__":
    raw_train = pd.read_csv(ROOT / "train-test.csv")
    run_baseline_benchmark(raw_train)
