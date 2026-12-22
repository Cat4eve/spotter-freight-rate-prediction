from __future__ import annotations

from pathlib import Path
from typing import Callable, Dict, List

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import HuberRegressor, Ridge
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

from cleaning import clean_features, filter_target_outliers, fit_cleaning_params
from features import (
    BASE_FEATURES,
    CALENDAR_FEATURES,
    SEASONAL_HARMONICS,
    engineer_features,
)
from validation import (
    evaluate_predictions,
    get_expanding_temporal_folds,
    get_unseen_city_temporal_split,
)


ROOT = Path(__file__).resolve().parent.parent


def prepare_fold(tr_raw: pd.DataFrame, va_raw: pd.DataFrame):
    params = fit_cleaning_params(tr_raw)
    tr_c, _ = clean_features(tr_raw, params)
    va_c, _ = clean_features(va_raw, params)
    tr_clean, _ = filter_target_outliers(tr_c)
    tr_feat = engineer_features(tr_clean)
    va_feat = engineer_features(va_c)
    return tr_feat, va_feat


def run_cv_experiment(
    df: pd.DataFrame,
    name: str,
    fit_predict_fn: Callable[[pd.DataFrame, pd.DataFrame], np.ndarray],
) -> Dict[str, float]:
    folds = get_expanding_temporal_folds(df)
    clean_maes, clean_rmses, clean_mapes = [], [], []
    per_fold = []
    for fold in folds:
        tr_raw = df.iloc[fold.train_idx].copy()
        va_raw = df.iloc[fold.val_idx].copy()
        tr_feat, va_feat = prepare_fold(tr_raw, va_raw)
        preds = fit_predict_fn(tr_feat, va_feat)
        res = evaluate_predictions(va_raw, preds)
        c = res["clean"]
        clean_maes.append(c["mae"])
        clean_rmses.append(c["rmse"])
        clean_mapes.append(c["mape_pct"])
        per_fold.append(f"{fold.name[-6:]}:${c['mae']:.2f}/${c['rmse']:.2f}")
    mean_mae = float(np.mean(clean_maes))
    mean_rmse = float(np.mean(clean_rmses))
    mean_mape = float(np.mean(clean_mapes))
    print(f"{name:42s} | Mean Clean MAE=${mean_mae:6.2f}, RMSE=${mean_rmse:6.2f}, MAPE={mean_mape:4.2f}% | " + " | ".join(per_fold), flush=True)
    return {"mae": mean_mae, "rmse": mean_rmse, "mape": mean_mape}


def make_lgbm(feature_cols: List[str], target_mode: str = "rpm", use_trend_stage1: bool = False, **kwargs):
    params = dict(
        n_estimators=700,
        learning_rate=0.04,
        num_leaves=63,
        min_child_samples=25,
        subsample_for_bin=50000,
        colsample_bytree=0.85,
        subsample=0.85,
        subsample_freq=1,
        reg_alpha=0.5,
        reg_lambda=1.0,
        random_state=42,
        n_jobs=4,
        verbose=-1,
    )
    params.update(kwargs)

    def _fn(tr_feat: pd.DataFrame, va_feat: pd.DataFrame) -> np.ndarray:
        if target_mode == "rate":
            y_tr = tr_feat["posted_rate"].to_numpy()
        elif target_mode == "log_rpm":
            y_tr = np.log(tr_feat["posted_rate"].to_numpy() / tr_feat["distance"].to_numpy())
        else:
            y_tr = tr_feat["posted_rate"].to_numpy() / tr_feat["distance"].to_numpy()

        if use_trend_stage1:
            # Stage 1: Linear ridge with continuous days_since_start + base/calendar features
            s1_cols = feature_cols + ["days_since_start"]
            scaler = StandardScaler()
            X1_tr = scaler.fit_transform(tr_feat[s1_cols])
            X1_va = scaler.transform(va_feat[s1_cols])
            ridge = Ridge(alpha=10.0)
            ridge.fit(X1_tr, y_tr)
            s1_tr = ridge.predict(X1_tr)
            s1_va = ridge.predict(X1_va)
            y_resid = y_tr - s1_tr

            model = LGBMRegressor(**params)
            model.fit(tr_feat[feature_cols], y_resid)
            pred = s1_va + model.predict(va_feat[feature_cols])
        else:
            model = LGBMRegressor(**params)
            model.fit(tr_feat[feature_cols], y_tr)
            pred = model.predict(va_feat[feature_cols])

        if target_mode == "rate":
            return pred
        if target_mode == "log_rpm":
            return np.exp(pred) * va_feat["distance"].to_numpy()
        return pred * va_feat["distance"].to_numpy()

    return _fn


def make_xgb(feature_cols: List[str], use_trend_stage1: bool = True):
    def _fn(tr_feat: pd.DataFrame, va_feat: pd.DataFrame) -> np.ndarray:
        y_tr = tr_feat["posted_rate"].to_numpy() / tr_feat["distance"].to_numpy()
        if use_trend_stage1:
            s1_cols = feature_cols + ["days_since_start"]
            scaler = StandardScaler()
            X1_tr = scaler.fit_transform(tr_feat[s1_cols])
            X1_va = scaler.transform(va_feat[s1_cols])
            ridge = Ridge(alpha=10.0).fit(X1_tr, y_tr)
            y_fit = y_tr - ridge.predict(X1_tr)
            s1_va = ridge.predict(X1_va)
        else:
            y_fit = y_tr
            s1_va = 0.0

        model = XGBRegressor(
            n_estimators=700,
            learning_rate=0.04,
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
        model.fit(tr_feat[feature_cols], y_fit)
        pred_rpm = s1_va + model.predict(va_feat[feature_cols])
        return pred_rpm * va_feat["distance"].to_numpy()

    return _fn


def make_catboost(feature_cols: List[str], use_trend_stage1: bool = True, with_city_cats: bool = False):
    def _fn(tr_feat: pd.DataFrame, va_feat: pd.DataFrame) -> np.ndarray:
        y_tr = tr_feat["posted_rate"].to_numpy() / tr_feat["distance"].to_numpy()
        if use_trend_stage1:
            s1_cols = feature_cols + ["days_since_start"]
            scaler = StandardScaler()
            X1_tr = scaler.fit_transform(tr_feat[s1_cols])
            X1_va = scaler.transform(va_feat[s1_cols])
            ridge = Ridge(alpha=10.0).fit(X1_tr, y_tr)
            y_fit = y_tr - ridge.predict(X1_tr)
            s1_va = ridge.predict(X1_va)
        else:
            y_fit = y_tr
            s1_va = 0.0

        cols = list(feature_cols)
        cat_cols = []
        if with_city_cats:
            cols = cols + ["pickup", "delivery"]
            cat_cols = ["pickup", "delivery"]

        model = CatBoostRegressor(
            iterations=900,
            learning_rate=0.05,
            depth=6,
            l2_leaf_reg=3.0,
            random_seed=42,
            verbose=0,
            thread_count=4,
            allow_writing_files=False,
        )
        model.fit(tr_feat[cols], y_fit, cat_features=cat_cols)
        pred_rpm = s1_va + model.predict(va_feat[cols])
        return pred_rpm * va_feat["distance"].to_numpy()

    return _fn


def make_hgbr(feature_cols: List[str], use_trend_stage1: bool = True):
    def _fn(tr_feat: pd.DataFrame, va_feat: pd.DataFrame) -> np.ndarray:
        y_tr = tr_feat["posted_rate"].to_numpy() / tr_feat["distance"].to_numpy()
        s1_cols = feature_cols + ["days_since_start"]
        scaler = StandardScaler()
        X1_tr = scaler.fit_transform(tr_feat[s1_cols])
        X1_va = scaler.transform(va_feat[s1_cols])
        ridge = Ridge(alpha=10.0).fit(X1_tr, y_tr)
        y_fit = y_tr - ridge.predict(X1_tr) if use_trend_stage1 else y_tr
        s1_va = ridge.predict(X1_va) if use_trend_stage1 else 0.0

        model = HistGradientBoostingRegressor(
            max_iter=500,
            learning_rate=0.04,
            max_leaf_nodes=63,
            min_samples_leaf=25,
            l2_regularization=1.0,
            random_state=42,
        )
        model.fit(tr_feat[feature_cols], y_fit)
        pred_rpm = s1_va + model.predict(va_feat[feature_cols])
        return pred_rpm * va_feat["distance"].to_numpy()

    return _fn


def make_ridge_fe(feature_cols: List[str], include_trend: bool = True):
    def _fn(tr_feat: pd.DataFrame, va_feat: pd.DataFrame) -> np.ndarray:
        cols = feature_cols + (["days_since_start"] if include_trend else [])
        y_tr = tr_feat["posted_rate"].to_numpy() / tr_feat["distance"].to_numpy()
        scaler = StandardScaler()
        X_tr = scaler.fit_transform(tr_feat[cols])
        X_va = scaler.transform(va_feat[cols])
        model = Ridge(alpha=10.0).fit(X_tr, y_tr)
        return model.predict(X_va) * va_feat["distance"].to_numpy()

    return _fn


def make_ensemble(feature_cols: List[str], with_city_cats: bool = False):
    lgb_fn = make_lgbm(feature_cols, target_mode="rpm", use_trend_stage1=True)
    xgb_fn = make_xgb(feature_cols, use_trend_stage1=True)
    cat_fn = make_catboost(feature_cols, use_trend_stage1=True, with_city_cats=with_city_cats)

    def _fn(tr_feat: pd.DataFrame, va_feat: pd.DataFrame) -> np.ndarray:
        p1 = lgb_fn(tr_feat, va_feat)
        p2 = xgb_fn(tr_feat, va_feat)
        p3 = cat_fn(tr_feat, va_feat)
        return (p1 + p2 + p3) / 3.0

    return _fn


def evaluate_unseen_city(df: pd.DataFrame, name: str, fit_predict_fn) -> None:
    tr_idx, va_seen_idx, va_unseen_idx, _ = get_unseen_city_temporal_split(df)
    tr_raw = df.iloc[tr_idx].copy()
    va_seen_raw = df.iloc[va_seen_idx].copy()
    va_unseen_raw = df.iloc[va_unseen_idx].copy()

    tr_feat, va_seen_feat = prepare_fold(tr_raw, va_seen_raw)
    _, va_unseen_feat = prepare_fold(tr_raw, va_unseen_raw)

    # Fit once on tr_feat by combining val? Call separately only if stateless, faster to call once on concat
    va_both_raw = pd.concat([va_seen_raw, va_unseen_raw], ignore_index=True)
    tr_feat, va_both_feat = prepare_fold(tr_raw, va_both_raw)
    preds = fit_predict_fn(tr_feat, va_both_feat)

    n_seen = len(va_seen_raw)
    res_seen = evaluate_predictions(va_seen_raw, preds[:n_seen])["clean"]
    res_unseen = evaluate_predictions(va_unseen_raw, preds[n_seen:])["clean"]
    w_unseen = 1447 / 12000
    w_seen = 1.0 - w_unseen
    comp_mae = w_seen * res_seen["mae"] + w_unseen * res_unseen["mae"]
    comp_rmse = np.sqrt(w_seen * (res_seen["rmse"] ** 2) + w_unseen * (res_unseen["rmse"] ** 2))
    print(
        f"{name:36s} | Seen MAE=${res_seen['mae']:5.2f}/RMSE=${res_seen['rmse']:5.2f} | "
        f"Unseen MAE=${res_unseen['mae']:5.2f}/RMSE=${res_unseen['rmse']:5.2f} | "
        f"Weighted MAE=${comp_mae:5.2f}/RMSE=${comp_rmse:5.2f}",
        flush=True,
    )


def main() -> None:
    df = pd.read_csv(ROOT / "train-test.csv")
    base_cal = BASE_FEATURES + CALENDAR_FEATURES
    base_cal_harm = base_cal + SEASONAL_HARMONICS

    print("=== 1. TARGET FORMULATION & FEATURE ABLATIONS (LightGBM) ===")
    run_cv_experiment(df, "LGBM BASE only (rpm)", make_lgbm(BASE_FEATURES, target_mode="rpm", use_trend_stage1=False))
    run_cv_experiment(df, "LGBM BASE+CAL (rate direct)", make_lgbm(base_cal, target_mode="rate", use_trend_stage1=False))
    run_cv_experiment(df, "LGBM BASE+CAL (rpm)", make_lgbm(base_cal, target_mode="rpm", use_trend_stage1=False))
    run_cv_experiment(df, "LGBM BASE+CAL (log_rpm)", make_lgbm(base_cal, target_mode="log_rpm", use_trend_stage1=False))
    run_cv_experiment(df, "LGBM BASE+CAL + Harmonics (rpm)", make_lgbm(base_cal_harm, target_mode="rpm", use_trend_stage1=False))
    run_cv_experiment(df, "LGBM BASE+CAL + RidgeTrendStage1 (rpm)", make_lgbm(base_cal, target_mode="rpm", use_trend_stage1=True))

    print("\n=== 2. MODEL FAMILY COMPARISON (BASE+CAL + RidgeTrendStage1, rpm) ===")
    run_cv_experiment(df, "Ridge (BASE+CAL+trend)", make_ridge_fe(base_cal, include_trend=True))
    run_cv_experiment(df, "HGBR (TrendStage1 + BASE+CAL)", make_hgbr(base_cal, use_trend_stage1=True))
    run_cv_experiment(df, "LightGBM (TrendStage1 + BASE+CAL)", make_lgbm(base_cal, target_mode="rpm", use_trend_stage1=True))
    run_cv_experiment(df, "XGBoost (TrendStage1 + BASE+CAL)", make_xgb(base_cal, use_trend_stage1=True))
    run_cv_experiment(df, "CatBoost (TrendStage1 + BASE+CAL)", make_catboost(base_cal, use_trend_stage1=True, with_city_cats=False))
    run_cv_experiment(df, "CatBoost + CityCats (TrendStage1)", make_catboost(base_cal, use_trend_stage1=True, with_city_cats=True))
    run_cv_experiment(df, "Ensemble LGB+XGB+CAT (no city cats)", make_ensemble(base_cal, with_city_cats=False))
    run_cv_experiment(df, "Ensemble LGB+XGB+CAT (+CAT city cats)", make_ensemble(base_cal, with_city_cats=True))

    print("\n=== 3. UNSEEN-CITY COLD-START + TEMPORAL DIAGNOSTIC ===")
    evaluate_unseen_city(df, "LGBM (TrendStage1 + BASE+CAL)", make_lgbm(base_cal, target_mode="rpm", use_trend_stage1=True))
    evaluate_unseen_city(df, "XGBoost (TrendStage1 + BASE+CAL)", make_xgb(base_cal, use_trend_stage1=True))
    evaluate_unseen_city(df, "CatBoost (no city cats)", make_catboost(base_cal, use_trend_stage1=True, with_city_cats=False))
    evaluate_unseen_city(df, "CatBoost (+city cats)", make_catboost(base_cal, use_trend_stage1=True, with_city_cats=True))
    evaluate_unseen_city(df, "Ensemble LGB+XGB+CAT (no city)", make_ensemble(base_cal, with_city_cats=False))
    evaluate_unseen_city(df, "Ensemble LGB+XGB+CAT (+CAT city)", make_ensemble(base_cal, with_city_cats=True))


if __name__ == "__main__":
    main()
