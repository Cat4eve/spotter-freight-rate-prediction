from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np
import pandas as pd


CLEAN_RPM_MIN = 1.4
CLEAN_RPM_MAX = 3.8


@dataclass
class CleaningParams:
    """Parameters learned strictly from the training fold for leakage-free cleaning."""

    weight_median: float
    market_index_median: float


def fit_cleaning_params(train_df: pd.DataFrame) -> CleaningParams:
    """Compute imputation statistics strictly from a training dataframe."""
    abs_weight = train_df["weight"].abs()
    weight_median = float(abs_weight.median())
    market_index_median = float(train_df["market_index"].median())
    return CleaningParams(
        weight_median=weight_median,
        market_index_median=market_index_median,
    )


def clean_features(
    df: pd.DataFrame,
    params: CleaningParams,
    drop_quote_signal: bool = True,
) -> Tuple[pd.DataFrame, Dict[str, int]]:
    """
    Apply deterministic, leakage-free data cleaning rules to feature columns.

    Rules:
    1. Strip whitespace on string columns and parse `date` to `date_dt`.
    2. Record `weight_was_negative` and `weight_was_missing`; fix sign-flipped
       negative weights via `abs(weight)` and impute missing values with the
       training-fold median `weight`.
    3. Record `market_index_was_missing`; impute missing `market_index` using the
       same-date mean of observed values in the current batch, falling back to
       the training-fold median.
    4. Optionally drop `quote_signal`. Its relationship with the target reverses
       in several development months. Its usual distance and equipment patterns
       disappear in August and in the unlabeled November–December batch.
    """
    out = df.copy()
    audit: Dict[str, int] = {"rows": len(out)}

    for col in ["pickup", "delivery", "equipment"]:
        if col in out.columns:
            out[col] = out[col].astype(str).str.strip()

    out["date_dt"] = pd.to_datetime(out["date"])

    # Weight cleaning
    neg_mask = out["weight"] < 0
    na_w_mask = out["weight"].isna()
    audit["weight_negative_fixed"] = int(neg_mask.sum())
    audit["weight_missing_imputed"] = int(na_w_mask.sum())

    out["weight_was_negative"] = neg_mask.astype(np.int8)
    out["weight_was_missing"] = na_w_mask.astype(np.int8)
    out["weight"] = out["weight"].abs().fillna(params.weight_median)

    # Market index cleaning (if present, e.g., absent in december-chart-inputs.csv)
    if "market_index" in out.columns:
        na_m_mask = out["market_index"].isna()
        audit["market_index_missing_imputed"] = int(na_m_mask.sum())
        out["market_index_was_missing"] = na_m_mask.astype(np.int8)
        daily_mkt = out.groupby("date_dt")["market_index"].transform("mean")
        out["market_index"] = out["market_index"].fillna(daily_mkt).fillna(params.market_index_median)
    else:
        audit["market_index_missing_imputed"] = 0

    if drop_quote_signal and "quote_signal" in out.columns:
        out = out.drop(columns=["quote_signal"])
        audit["quote_signal_dropped"] = 1
    else:
        audit["quote_signal_dropped"] = 0

    return out, audit


def filter_target_outliers(
    train_df: pd.DataFrame,
    rpm_min: float = CLEAN_RPM_MIN,
    rpm_max: float = CLEAN_RPM_MAX,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Separate clean training rows from extreme corrupted `posted_rate` outliers.

    EDA showed a clean bimodal gap in `posted_rate / distance`:
    - Normal loads fall in [1.576, 3.572] $/mile (98.59% of train rows).
    - Corrupted labels fall below 1.253 $/mile or above 4.058 $/mile (1.41%).
    """
    rpm = train_df["posted_rate"] / train_df["distance"]
    clean_mask = (rpm >= rpm_min) & (rpm <= rpm_max)
    return train_df.loc[clean_mask].copy(), train_df.loc[~clean_mask].copy()
