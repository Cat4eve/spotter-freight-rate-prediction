from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from cleaning import clean_features, filter_target_outliers, fit_cleaning_params
from features import attach_missing_coords, build_city_coord_lookup
from model import FreightRateModel
from validation import (
    ROOT,
    build_simple_baseline,
    evaluate_predictions,
    get_expanding_temporal_folds,
    get_unseen_city_temporal_split,
)


def daily_market_index(loads: pd.DataFrame) -> pd.Series:
    return loads.groupby(pd.to_datetime(loads["date"]))["market_index"].mean()


def report_metrics(name: str, results: dict) -> None:
    clean = results["clean"]
    raw = results["raw_all"]
    print(
        f"{name} | clean MAE ${clean['mae']:.2f} / RMSE ${clean['rmse']:.2f} | "
        f"all rows MAE ${raw['mae']:.2f} / RMSE ${raw['rmse']:.2f}",
        flush=True,
    )


def benchmark(train: pd.DataFrame, threads: int) -> dict:
    folds = []
    for fold in get_expanding_temporal_folds(train):
        tr, val = train.iloc[fold.train_idx], train.iloc[fold.val_idx]
        params = fit_cleaning_params(tr)
        tr_clean, _ = clean_features(tr, params)
        val_clean, _ = clean_features(val, params)
        kept, _ = filter_target_outliers(tr_clean)
        baseline = build_simple_baseline().fit(kept, kept["posted_rate"])
        model = FreightRateModel(threads).fit(tr)
        row = {
            "name": fold.name,
            "train_through": tr["date"].max(),
            "validation_start": val["date"].min(),
            "validation_end": val["date"].max(),
            "training_rows": len(tr),
            "training_rows_kept": len(kept),
            "baseline": evaluate_predictions(val, baseline.predict(val_clean)),
            "model": evaluate_predictions(val, model.predict(val)),
        }
        report_metrics(f"{fold.name} Ridge baseline", row["baseline"])
        report_metrics(f"{fold.name} final model", row["model"])
        folds.append(row)

    # Reuse the last temporal fold to test the date-only market lookup used for December.
    market_by_date = daily_market_index(val)
    proxy_val = val.assign(market_index=pd.to_datetime(val["date"]).map(market_by_date))
    market_proxy = evaluate_predictions(val, model.predict(proxy_val))
    report_metrics("Sep–Oct with date-level market proxy", market_proxy)

    tr_idx, seen_idx, unseen_idx, cities = get_unseen_city_temporal_split(train)
    model = FreightRateModel(threads).fit(train.iloc[tr_idx])
    # Predict across the full date batch so both slices have the same market input context.
    holdout = train.iloc[np.concatenate([seen_idx, unseen_idx])]
    seen, unseen = np.split(model.predict(holdout), [len(seen_idx)])
    cold_start = {
        "held_out_cities": cities,
        "seen": evaluate_predictions(train.iloc[seen_idx], seen),
        "unseen": evaluate_predictions(train.iloc[unseen_idx], unseen),
    }
    report_metrics("City stress test / known cities", cold_start["seen"])
    report_metrics("City stress test / unseen cities", cold_start["unseen"])
    return {"folds": folds, "market_proxy": market_proxy, "cold_start": cold_start}


def fill_validation_template(
    template: pd.DataFrame, loads: pd.DataFrame, predicted_rate: np.ndarray
) -> pd.DataFrame:
    source_ids, template_ids = loads["load_id"], template["load_id"]
    for ids in (source_ids, template_ids):
        if ids.isna().any() or not ids.is_unique:
            raise ValueError("Validation data and template must each have unique, nonempty load IDs")
    if set(source_ids) != set(template_ids):
        raise ValueError("Validation data and template must contain the same load IDs")

    rates_by_id = pd.Series(predicted_rate, index=source_ids)
    return template.assign(predicted_rate=template_ids.map(rates_by_id))


def main() -> None:
    parser = argparse.ArgumentParser(description="Backtest the model and generate the assessment outputs.")
    parser.add_argument("--data-dir", type=Path, default=ROOT, help="Folder with the four input CSVs")
    parser.add_argument("--output-dir", type=Path, default=ROOT, help="Folder for predictions and scorer results")
    parser.add_argument("--threads", type=int, default=4, help="CatBoost CPU threads")
    args = parser.parse_args()

    if args.threads < 1:
        parser.error("--threads must be at least 1")

    train = pd.read_csv(args.data_dir / "train-test.csv")
    validation = pd.read_csv(args.data_dir / "validation.csv")
    template = pd.read_csv(args.data_dir / "validation-predictions-template.csv")
    december = pd.read_csv(args.data_dir / "december-chart-inputs.csv")

    metrics = benchmark(train, args.threads)
    model = FreightRateModel(args.threads).fit(train)
    validation_predictions = fill_validation_template(template, validation, model.predict(validation))

    coords = build_city_coord_lookup(train)
    december_inputs = attach_missing_coords(december, coords)
    december_inputs["market_index"] = pd.to_datetime(december["date"]).map(daily_market_index(validation))
    december_predictions = december.assign(predicted_rate=model.predict(december_inputs))

    cities = set(coords)
    new_cities = sorted((set(validation["pickup"].str.strip()) | set(validation["delivery"].str.strip())) - cities)
    new_city_loads = (
        validation["pickup"].str.strip().isin(new_cities) | validation["delivery"].str.strip().isin(new_cities)
    ).sum()
    metrics["training_audit"] = model.cleaning_audit
    metrics["submission"] = {
        "validation_rows": len(validation_predictions),
        "validation_rows_with_new_city": int(new_city_loads),
        "new_cities": new_cities,
        "december_rows": len(december_predictions),
        "december_dates_with_market_proxy": int(december_inputs["market_index"].notna().sum()),
    }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    validation_path = args.output_dir / "validation_predictions.csv"
    december_path = args.output_dir / "december_predictions.csv"
    results = args.output_dir / "scorer_results"
    validation_predictions.to_csv(validation_path, index=False, float_format="%.2f")
    december_predictions.to_csv(december_path, index=False, float_format="%.2f")
    subprocess.run(
        [
            sys.executable, str(ROOT / "score.py"),
            "--predictions", str(validation_path),
            "--december-predictions", str(december_path),
            "--output-dir", str(results),
        ],
        check=True,
    )
    (results / "validation_metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
