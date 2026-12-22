from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
import pandas as pd


REF_DATE = pd.Timestamp("2025-01-01")
EQUIPMENT_CATEGORIES = ["Dry Van", "Flatbed", "Reefer"]


def haversine_miles(lat1: np.ndarray, lon1: np.ndarray, lat2: np.ndarray, lon2: np.ndarray) -> np.ndarray:
    r_miles = 3958.7613
    lat1_r, lon1_r, lat2_r, lon2_r = map(np.radians, [lat1, lon1, lat2, lon2])
    dlat = lat2_r - lat1_r
    dlon = lon2_r - lon1_r
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1_r) * np.cos(lat2_r) * np.sin(dlon / 2.0) ** 2
    return r_miles * 2.0 * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def build_city_coord_lookup(df: pd.DataFrame) -> Dict[str, Tuple[float, float]]:
    """Look up coordinates by city using the first complete pair in the reference data."""
    pu = df[["pickup", "pickup_lat", "pickup_lon"]].rename(
        columns={"pickup": "city", "pickup_lat": "lat", "pickup_lon": "lon"}
    )
    de = df[["delivery", "delivery_lat", "delivery_lon"]].rename(
        columns={"delivery": "city", "delivery_lat": "lat", "delivery_lon": "lon"}
    )
    both = pd.concat([pu, de], ignore_index=True).dropna()
    both["city"] = both["city"].str.strip()
    both = both.drop_duplicates(subset=["city"])
    return {
        str(row["city"]).strip(): (float(row["lat"]), float(row["lon"]))
        for _, row in both.iterrows()
    }


def attach_missing_coords(
    df: pd.DataFrame,
    city_coords: Dict[str, Tuple[float, float]],
) -> pd.DataFrame:
    """Populate pickup/delivery lat/lon when absent (e.g., december-chart-inputs.csv)."""
    out = df.copy()
    for role in ("pickup", "delivery"):
        cities = out[role].str.strip()
        for index, axis in enumerate(("lat", "lon")):
            col = f"{role}_{axis}"
            lookup = {city: coords[index] for city, coords in city_coords.items()}
            fallback = cities.map(lookup)
            out[col] = out[col].fillna(fallback) if col in out else fallback
        missing = out[[f"{role}_lat", f"{role}_lon"]].isna().any(axis=1)
        if missing.any():
            raise ValueError(f"Missing {role} coordinates for {sorted(cities[missing].unique())}")
    return out


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create domain, spatial, and calendar features from cleaned dataframe.
    Requires `date_dt`, `distance`, `weight`, `market_index`, `equipment`,
    and coordinate columns.
    """
    out = df.copy()

    # Load & distance features
    dist = out["distance"].astype(float).clip(lower=1.0)
    out["log_distance"] = np.log(dist)
    out["inv_distance"] = 1.0 / dist
    out["sqrt_distance"] = np.sqrt(dist)
    out["weight_k"] = out["weight"].astype(float) / 1000.0
    out["log_weight"] = np.log1p(out["weight"].astype(float).clip(lower=0.0))
    out["weight_per_mile"] = out["weight"].astype(float) / dist
    out["market_index_sq"] = out["market_index"].astype(float) ** 2

    # Equipment ordinal/one-hot friendly columns
    eq_map = {name: i for i, name in enumerate(EQUIPMENT_CATEGORIES)}
    out["equipment_code"] = out["equipment"].map(eq_map).fillna(-1).astype(int)
    for name in EQUIPMENT_CATEGORIES:
        slug = name.lower().replace(" ", "_")
        out[f"eq_{slug}"] = (out["equipment"] == name).astype(np.int8)

    # Spatial features
    plat = out["pickup_lat"].astype(float)
    plon = out["pickup_lon"].astype(float)
    dlat_c = out["delivery_lat"].astype(float)
    dlon_c = out["delivery_lon"].astype(float)

    hav = haversine_miles(plat.to_numpy(), plon.to_numpy(), dlat_c.to_numpy(), dlon_c.to_numpy())
    out["haversine_mi"] = hav
    out["circuity_ratio"] = dist / np.maximum(hav, 10.0)
    out["detour_miles"] = dist - hav

    out["dlat"] = dlat_c - plat
    out["dlon"] = dlon_c - plon
    out["abs_dlat"] = out["dlat"].abs()
    out["abs_dlon"] = out["dlon"].abs()
    out["mid_lat"] = 0.5 * (plat + dlat_c)
    out["mid_lon"] = 0.5 * (plon + dlon_c)

    # Rotated coordinates help axis-aligned trees capture diagonal geographic regions
    out["pickup_diag_sum"] = plat + plon
    out["pickup_diag_diff"] = plat - plon
    out["delivery_diag_sum"] = dlat_c + dlon_c
    out["delivery_diag_diff"] = dlat_c - dlon_c

    # Directional bearing
    lat1_r, lon1_r, lat2_r, lon2_r = map(np.radians, [plat, plon, dlat_c, dlon_c])
    dlon_r = lon2_r - lon1_r
    y_b = np.sin(dlon_r) * np.cos(lat2_r)
    x_b = np.cos(lat1_r) * np.sin(lat2_r) - np.sin(lat1_r) * np.cos(lat2_r) * np.cos(dlon_r)
    bearing = np.arctan2(y_b, x_b)
    out["bearing_sin"] = np.sin(bearing)
    out["bearing_cos"] = np.cos(bearing)

    # Calendar & temporal features
    dt = pd.to_datetime(out["date_dt"])
    out["days_since_start"] = (dt - REF_DATE).dt.days.astype(float)

    dow = dt.dt.dayofweek.astype(float)
    out["dow"] = dow
    out["is_weekend"] = (dow >= 5).astype(np.int8)
    out["dow_sin"] = np.sin(2.0 * np.pi * dow / 7.0)
    out["dow_cos"] = np.cos(2.0 * np.pi * dow / 7.0)

    dom = dt.dt.day.astype(float)
    dim = dt.dt.days_in_month.astype(float)
    out["day_of_month"] = dom
    out["days_to_month_end"] = dim - dom
    out["dom_progress"] = (dom - 1.0) / np.maximum(dim - 1.0, 1.0)

    # Quarter cycle features (captures Q1/Q2/Q3/Q4 end-of-quarter surges)
    q_start = dt.dt.to_period("Q").dt.start_time
    q_end = dt.dt.to_period("Q").dt.end_time.dt.normalize()
    q_len = (q_end - q_start).dt.days.astype(float)
    doq = (dt - q_start).dt.days.astype(float)
    days_to_q_end = (q_end - dt).dt.days.astype(float)
    q_prog = doq / np.maximum(q_len, 1.0)

    out["day_of_quarter"] = doq
    out["days_to_quarter_end"] = days_to_q_end
    out["quarter_progress"] = q_prog
    out["quarter_progress_sq"] = q_prog ** 2
    out["quarter_ramp_exp15"] = np.exp(-days_to_q_end / 15.0)
    out["quarter_ramp_exp25"] = np.exp(-days_to_q_end / 25.0)
    out["is_quarter_end_month"] = (dt.dt.month % 3 == 0).astype(np.int8)

    # Annual seasonality harmonics
    doy = dt.dt.dayofyear.astype(float)
    out["doy_sin"] = np.sin(2.0 * np.pi * doy / 365.0)
    out["doy_cos"] = np.cos(2.0 * np.pi * doy / 365.0)
    out["doy_sin2"] = np.sin(4.0 * np.pi * doy / 365.0)
    out["doy_cos2"] = np.cos(4.0 * np.pi * doy / 365.0)

    return out


BASE_FEATURES: List[str] = [
    "distance",
    "log_distance",
    "inv_distance",
    "sqrt_distance",
    "weight",
    "weight_k",
    "log_weight",
    "weight_per_mile",
    "weight_was_negative",
    "weight_was_missing",
    "market_index",
    "market_index_sq",
    "market_index_was_missing",
    "equipment_code",
    "eq_dry_van",
    "eq_flatbed",
    "eq_reefer",
    "pickup_lat",
    "pickup_lon",
    "delivery_lat",
    "delivery_lon",
    "haversine_mi",
    "circuity_ratio",
    "detour_miles",
    "dlat",
    "dlon",
    "abs_dlat",
    "abs_dlon",
    "mid_lat",
    "mid_lon",
    "pickup_diag_sum",
    "pickup_diag_diff",
    "delivery_diag_sum",
    "delivery_diag_diff",
    "bearing_sin",
    "bearing_cos",
]

CALENDAR_FEATURES: List[str] = [
    "dow",
    "is_weekend",
    "dow_sin",
    "dow_cos",
    "day_of_month",
    "days_to_month_end",
    "dom_progress",
    "day_of_quarter",
    "days_to_quarter_end",
    "quarter_progress",
    "quarter_progress_sq",
    "quarter_ramp_exp15",
    "quarter_ramp_exp25",
    "is_quarter_end_month",
]

SEASONAL_HARMONICS: List[str] = [
    "doy_sin",
    "doy_cos",
    "doy_sin2",
    "doy_cos2",
]
