from __future__ import annotations

from pathlib import Path
from typing import List

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

from cleaning import clean_features, filter_target_outliers, fit_cleaning_params
from features import (
    BASE_FEATURES,
    CALENDAR_FEATURES,
    attach_missing_coords,
    build_city_coord_lookup,
    engineer_features,
)
from validation import evaluate_predictions, get_expanding_temporal_folds, get_unseen_city_temporal_split


ROOT = Path(__file__).resolve().parent.parent


def add_oof_city_te(tr_feat: pd.DataFrame, va_feat: pd.DataFrame, target_resid: np.ndarray, smooth: float = 20.0):
    """Add leakage-free OOF smoothed pickup/delivery target encoding on detrended residuals."""
    tr_out = tr_feat.copy()
    va_out = va_feat.copy()
    global_mean = float(np.mean(target_resid))

    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    for col in ["pickup", "delivery"]:
        oof = np.full(len(tr_out), global_mean, dtype=float)
        tmp = pd.DataFrame({"cat": tr_out[col].to_numpy(), "y": target_resid})
        for tr_i, va_i in kf.split(tmp):
            g = tmp.iloc[tr_i].groupby("cat")["y"].agg(["count", "mean"])
            enc = (g["count"] * g["mean"] + smooth * global_mean) / (g["count"] + smooth)
            oof[va_i] = tmp.iloc[va_i]["cat"].map(enc).fillna(global_mean).to_numpy()
        tr_out[f"{col}_te"] = oof

        g_full = tmp.groupby("cat")["y"].agg(["count", "mean"])
        enc_full = (g_full["count"] * g_full["mean"] + smooth * global_mean) / (g_full["count"] + smooth)
        va_out[f"{col}_te"] = va_out[col].map(enc_full).fillna(global_mean).to_numpy()

    return tr_out, va_out


def fit_predict_pipeline(
    tr_feat: pd.DataFrame,
    va_feat: pd.DataFrame,
    feature_cols: List[str],
    weight_pow: float = 0.0,
    mode: str = "cat_city",
) -> np.ndarray:
    y_tr = tr_feat["posted_rate"].to_numpy() / tr_feat["distance"].to_numpy()
    sw = (tr_feat["distance"].to_numpy() ** weight_pow) if weight_pow > 0 else None

    s1_cols = feature_cols + ["days_since_start"]
    scaler = StandardScaler()
    X1_tr = scaler.fit_transform(tr_feat[s1_cols])
    X1_va = scaler.transform(va_feat[s1_cols])
    ridge = Ridge(alpha=10.0).fit(X1_tr, y_tr, sample_weight=sw)
    s1_tr = ridge.predict(X1_tr)
    s1_va = ridge.predict(X1_va)
    y_resid = y_tr - s1_tr

    if mode == "cat_city":
        cols = feature_cols + ["pickup", "delivery"]
        m = CatBoostRegressor(
            iterations=1100,
            learning_rate=0.045,
            depth=6,
            l2_leaf_reg=3.0,
            random_seed=42,
            verbose=0,
            thread_count=4,
            allow_writing_files=False,
        )
        m.fit(tr_feat[cols], y_resid, cat_features=["pickup", "delivery"], sample_weight=sw)
        pred_rpm = s1_va + m.predict(va_feat[cols])
    elif mode == "lgb_te":
        tr_te, va_te = add_oof_city_te(tr_feat, va_feat, y_resid)
        cols = feature_cols + ["pickup_te", "delivery_te"]
        m = LGBMRegressor(
            n_estimators=750,
            learning_rate=0.035,
            num_leaves=63,
            min_child_samples=25,
            colsample_bytree=0.85,
            subsample=0.85,
            subsample_freq=1,
            reg_alpha=0.5,
            reg_lambda=1.5,
            random_state=42,
            n_jobs=4,
            verbose=-1,
        )
        m.fit(tr_te[cols], y_resid, sample_weight=sw)
        pred_rpm = s1_va + m.predict(va_te[cols])
    elif mode == "xgb_te":
        tr_te, va_te = add_oof_city_te(tr_feat, va_feat, y_resid)
        cols = feature_cols + ["pickup_te", "delivery_te"]
        m = XGBRegressor(
            n_estimators=750,
            learning_rate=0.035,
            max_depth=6,
            min_child_weight=10,
            subsample=0.85,
            colsample_bytree=0.85,
            reg_alpha=0.5,
            reg_lambda=2.0,
            tree_method="hist",
            random_state=42,
            n_jobs=4,
        )
        m.fit(tr_te[cols], y_resid, sample_weight=sw)
        pred_rpm = s1_va + m.predict(va_te[cols])
    elif mode == "blend_te":
        # 0.50 CatBoost(city cats) + 0.25 LGBM(city TE) + 0.25 XGB(city TE)
        p_cat = fit_predict_pipeline(tr_feat, va_feat, feature_cols, weight_pow=weight_pow, mode="cat_city")
        p_lgb = fit_predict_pipeline(tr_feat, va_feat, feature_cols, weight_pow=weight_pow, mode="lgb_te")
        p_xgb = fit_predict_pipeline(tr_feat, va_feat, feature_cols, weight_pow=weight_pow, mode="xgb_te")
        return 0.50 * p_cat + 0.25 * p_lgb + 0.25 * p_xgb
    else:
        raise ValueError(mode)

    return pred_rpm * va_feat["distance"].to_numpy()


def eval_cv(df: pd.DataFrame, feature_cols: List[str], label: str, weight_pow: float, mode: str) -> None:
    folds = get_expanding_temporal_folds(df)
    maes, rmses = [], []
    parts = []
    for fold in folds:
        tr_raw = df.iloc[fold.train_idx].copy()
        va_raw = df.iloc[fold.val_idx].copy()
        params = fit_cleaning_params(tr_raw)
        tr_c, _ = clean_features(tr_raw, params)
        va_c, _ = clean_features(va_raw, params)
        tr_clean, _ = filter_target_outliers(tr_c)
        tr_f = engineer_features(tr_clean)
        va_f = engineer_features(va_c)
        preds = fit_predict_pipeline(tr_f, va_f, feature_cols, weight_pow=weight_pow, mode=mode)
        c = evaluate_predictions(va_raw, preds)["clean"]
        maes.append(c["mae"])
        rmses.append(c["rmse"])
        parts.append(f"{fold.name[-6:]}:${c['mae']:.2f}/${c['rmse']:.2f}")
    print(f"{label:38s} | Mean MAE=${np.mean(maes):5.2f}, RMSE=${np.mean(rmses):5.2f} | " + " | ".join(parts), flush=True)


def eval_unseen(df: pd.DataFrame, feature_cols: List[str], label: str, weight_pow: float, mode: str) -> None:
    tr_idx, va_seen_idx, va_unseen_idx, _ = get_unseen_city_temporal_split(df)
    tr_raw = df.iloc[tr_idx].copy()
    va_seen_raw = df.iloc[va_seen_idx].copy()
    va_unseen_raw = df.iloc[va_unseen_idx].copy()
    va_both_raw = pd.concat([va_seen_raw, va_unseen_raw], ignore_index=True)

    params = fit_cleaning_params(tr_raw)
    tr_c, _ = clean_features(tr_raw, params)
    va_c, _ = clean_features(va_both_raw, params)
    tr_clean, _ = filter_target_outliers(tr_c)
    tr_f = engineer_features(tr_clean)
    va_f = engineer_features(va_c)

    preds = fit_predict_pipeline(tr_f, va_f, feature_cols, weight_pow=weight_pow, mode=mode)
    n_seen = len(va_seen_raw)
    r_seen = evaluate_predictions(va_seen_raw, preds[:n_seen])["clean"]
    r_unseen = evaluate_predictions(va_unseen_raw, preds[n_seen:])["clean"]
    w_unseen = 1447 / 12000
    w_seen = 1.0 - w_unseen
    c_mae = w_seen * r_seen["mae"] + w_unseen * r_unseen["mae"]
    c_rmse = np.sqrt(w_seen * (r_seen["rmse"] ** 2) + w_unseen * (r_unseen["rmse"] ** 2))
    print(
        f"{label:34s} | Seen ${r_seen['mae']:.2f}/${r_seen['rmse']:.2f} | "
        f"Unseen ${r_unseen['mae']:.2f}/${r_unseen['rmse']:.2f} | "
        f"Weighted ${c_mae:.2f}/${c_rmse:.2f}",
        flush=True,
    )


def main() -> None:
    df = pd.read_csv(ROOT / "train-test.csv")
    feature_cols = BASE_FEATURES + CALENDAR_FEATURES

    print("=== WEIGHT POWER & ENSEMBLE TUNING (EXPANDING CV) ===", flush=True)
    eval_cv(df, feature_cols, "CatBoost city (sw=none)", weight_pow=0.0, mode="cat_city")
    eval_cv(df, feature_cols, "CatBoost city (sw=sqrt(dist))", weight_pow=0.5, mode="cat_city")
    eval_cv(df, feature_cols, "CatBoost city (sw=dist)", weight_pow=1.0, mode="cat_city")
    eval_cv(df, feature_cols, "Blend CAT+LGB_TE+XGB_TE (sw=0.5)", weight_pow=0.5, mode="blend_te")

    print("\n=== UNSEEN-CITY DIAGNOSTIC ===", flush=True)
    eval_unseen(df, feature_cols, "CatBoost city (sw=0.5)", weight_pow=0.5, mode="cat_city")
    eval_unseen(df, feature_cols, "Blend CAT+LGB_TE+XGB_TE (sw=0.5)", weight_pow=0.5, mode="blend_te")

    print("\n=== DECEMBER 2025 CURVE CHECK (FULL TRAIN) ===", flush=True)
    va_raw = pd.read_csv(ROOT / "validation.csv")
    dec_raw = pd.read_csv(ROOT / "december-chart-inputs.csv")
    params = fit_cleaning_params(df)
    tr_c, _ = clean_features(df, params)
    va_c, _ = clean_features(va_raw, params)
    tr_clean, _ = filter_target_outliers(tr_c)

    coords = build_city_coord_lookup(pd.concat([tr_c, va_c], ignore_index=True))
    dec_a = attach_missing_coords(dec_raw.copy(), coords)
    dec_a["date_dt"] = pd.to_datetime(dec_a["date"])
    # Option A: daily mean market_index from validation.csv
    dec_mkt_daily = va_c.groupby("date_dt")["market_index"].mean()
    dec_a["market_index"] = dec_a["date_dt"].map(dec_mkt_daily)
    dec_a, _ = clean_features(dec_a, params)

    # Option B: calendar-predicted market_index from Nov+Oct or train-only weekly cycle
    dec_b = attach_missing_coords(dec_raw.copy(), coords)
    dec_b["date_dt"] = pd.to_datetime(dec_b["date"])
    # Fit dow mean of market_index on Oct 2025 (without peeking at validation.csv)
    oct_dow_mkt = tr_c[tr_c["date_dt"] >= "2025-10-01"].groupby(tr_c["date_dt"].dt.dayofweek)["market_index"].mean()
    dec_b["market_index"] = dec_b["date_dt"].dt.dayofweek.map(oct_dow_mkt)
    dec_b, _ = clean_features(dec_b, params)

    tr_f = engineer_features(tr_clean)
    dec_fa = engineer_features(dec_a)
    dec_fb = engineer_features(dec_b)

    pred_a = fit_predict_pipeline(tr_f, dec_fa, feature_cols, weight_pow=0.5, mode="blend_te")
    pred_b = fit_predict_pipeline(tr_f, dec_fb, feature_cols, weight_pow=0.5, mode="blend_te")

    comp = pd.DataFrame({
        "date": dec_raw["date"],
        "dow": pd.to_datetime(dec_raw["date"]).dt.day_name().str[:3],
        "mkt_val": dec_a["market_index"].round(4),
        "mkt_oct_dow": dec_b["market_index"].round(4),
        "pred_with_val_mkt": np.round(pred_a, 2),
        "pred_with_oct_dow_mkt": np.round(pred_b, 2),
        "diff": np.round(pred_a - pred_b, 2),
    })
    print(comp.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
