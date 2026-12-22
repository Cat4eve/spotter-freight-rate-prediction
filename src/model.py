from __future__ import annotations

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from cleaning import clean_features, filter_target_outliers, fit_cleaning_params
from features import BASE_FEATURES, CALENDAR_FEATURES, engineer_features


TREE_FEATURES = BASE_FEATURES + CALENDAR_FEATURES
TREND_FEATURES = TREE_FEATURES + ["days_since_start"]
CITY_FEATURES = ["pickup", "delivery"]


class FreightRateModel:
    """Fit a calendar trend and then model its load-level residuals in dollars per mile."""

    def __init__(self, threads: int = 4) -> None:
        self.trend = make_pipeline(StandardScaler(), Ridge(alpha=10.0))
        self.residual = CatBoostRegressor(
            iterations=1100,
            learning_rate=0.045,
            depth=6,
            l2_leaf_reg=3.0,
            random_seed=42,
            thread_count=threads,
            verbose=False,
            allow_writing_files=False,
        )

    def fit(self, raw: pd.DataFrame) -> FreightRateModel:
        self.cleaning_params = fit_cleaning_params(raw)
        cleaned, self.cleaning_audit = clean_features(raw, self.cleaning_params)
        kept, excluded = filter_target_outliers(cleaned)
        self.cleaning_audit["excluded_target_rows"] = len(excluded)
        features = engineer_features(kept)
        distance = features["distance"].to_numpy()
        target = features["posted_rate"].to_numpy() / distance
        weights = np.sqrt(distance)

        trend_inputs = features[TREND_FEATURES]
        self.trend.fit(trend_inputs, target, ridge__sample_weight=weights)
        self.residual.fit(
            features[TREE_FEATURES + CITY_FEATURES],
            target - self.trend.predict(trend_inputs),
            cat_features=CITY_FEATURES,
            sample_weight=weights,
        )
        return self

    def predict(self, raw: pd.DataFrame) -> np.ndarray:
        cleaned, _ = clean_features(raw, self.cleaning_params)
        features = engineer_features(cleaned)
        rpm = self.trend.predict(features[TREND_FEATURES])
        rpm += self.residual.predict(features[TREE_FEATURES + CITY_FEATURES])
        return np.maximum(rpm * features["distance"].to_numpy(), 1.0)
