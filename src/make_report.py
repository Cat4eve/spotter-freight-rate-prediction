from __future__ import annotations

import argparse
import json
from pathlib import Path
from textwrap import fill

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.figure import Figure


ROOT = Path(__file__).resolve().parents[1]
INK = "#173840"
MUTED = "#52656A"
TEAL = "#064A56"
LINE = "#DCE7E8"


def page(title: str, subtitle: str, number: int) -> Figure:
    fig = plt.figure(figsize=(8.5, 11), facecolor="white")
    fig.text(0.085, 0.946, title, fontsize=26, fontweight="bold", color=TEAL)
    fig.text(0.085, 0.911, subtitle, fontsize=11, color=MUTED)
    fig.add_artist(plt.Line2D([0.085, 0.915], [0.882, 0.882], transform=fig.transFigure, color=LINE))
    fig.text(0.085, 0.036, "Spotter freight rate assessment", fontsize=8, color=MUTED)
    fig.text(0.915, 0.036, str(number), fontsize=8, color=MUTED, ha="right")
    return fig


def section(fig: Figure, y: float, title: str, body: str) -> None:
    fig.text(0.085, y, title, fontsize=13, fontweight="bold", color=TEAL, va="top")
    fig.text(0.085, y - 0.032, fill(body, width=93), fontsize=10.4, color=INK,
             va="top", linespacing=1.42, parse_math=False)


def money(value: float) -> str:
    return f"${value:,.2f}"


def validation_page(metrics: dict) -> Figure:
    audit = metrics["training_audit"]
    folds = metrics["folds"]
    fig = page("Freight rate prediction", "Model development and temporal validation", 1)
    section(
        fig, 0.852, "Development data and split",
        f"The labeled data contains {audit['rows']:,} loads from January through October 2025. "
        "Each backtest trains on earlier dates and tests the next two calendar months, matching the "
        "November–December scoring horizon. Cleaning statistics and models are fitted again for "
        "each window. September–October is the closest rehearsal for final scoring.",
    )
    section(
        fig, 0.729, "Data quality and feature choices",
        f"I corrected {audit['weight_negative_fixed']:,} negative weights with absolute values "
        f"and imputed {audit['weight_missing_imputed']:,} missing weights with the training median. "
        f"I filled {audit['market_index_missing_imputed']:,} missing market values with the same-day "
        f"mean or training median. I excluded {audit['excluded_target_rows']:,} extreme training labels "
        "outside $1.40–$3.80 per mile. Shorter loads cost more per mile. The near-target quote signal "
        "flipped direction across months and lost its relationship with distance in November–December, "
        "so I excluded it.",
    )
    section(
        fig, 0.578, "Model selection",
        "Ridge estimates the rate per mile with an explicit time trend that can extend beyond October. "
        "CatBoost learns its residuals from nonlinear distance, equipment, location and calendar features. "
        "Square-root distance weights give longer hauls more influence. In exploratory backtests this "
        "configuration edged out the CatBoost, LightGBM and XGBoost blend on both clean MAE and RMSE.",
    )
    fig.text(0.085, 0.427, "Backtest results in USD per load", fontsize=13, fontweight="bold", color=TEAL)
    ax = fig.add_axes((0.085, 0.215, 0.83, 0.19))
    ax.axis("off")
    rows = []
    for fold in folds:
        start = pd.Timestamp(fold["validation_start"]).strftime("%b")
        end = pd.Timestamp(fold["validation_end"]).strftime("%b")
        rows.append([
            f"{start}–{end}", f"{fold['model']['raw_all']['n']:,}",
            money(fold["baseline"]["clean"]["mae"]), money(fold["model"]["clean"]["mae"]),
            money(fold["model"]["clean"]["rmse"]), money(fold["model"]["raw_all"]["mae"]),
            money(fold["model"]["raw_all"]["rmse"]),
        ])
    keys = [("baseline", "clean", "mae"), ("model", "clean", "mae"), ("model", "clean", "rmse"),
            ("model", "raw_all", "mae"), ("model", "raw_all", "rmse")]
    rows.append(["Fold mean", "—"] + [money(sum(f[a][b][c] for f in folds) / len(folds)) for a, b, c in keys])
    table = ax.table(
        cellText=rows,
        colLabels=["Test fold", "Loads", "Baseline\nclean MAE", "Model\nclean MAE",
                   "Model\nclean RMSE", "Model\nall-row MAE", "Model\nall-row RMSE"],
        cellLoc="center", colWidths=[0.146, 0.1, 0.15, 0.145, 0.15, 0.15, 0.159], bbox=[0, 0, 1, 1],
    )
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    for (row, _), cell in table.get_celld().items():
        cell.set_edgecolor("white")
        cell.set_facecolor(TEAL if row == 0 else "#E5F1F2" if row == len(rows) else "#F3F7F7")
        cell.set_text_props(color="white" if row == 0 else INK,
                            fontweight="bold" if row in (0, len(rows)) else "normal")
    section(
        fig, 0.185, "How to read the metrics",
        "Clean metrics use the stated rate-per-mile range on held-out labels. All-row metrics retain "
        "every held-out load. Extreme labels heavily affect RMSE. The table shows development "
        "backtests used for model selection. Spotter computes the final score from its hidden labels.",
    )
    return fig


def december_page(metrics: dict, output: Path) -> Figure:
    submission = metrics["submission"]
    seen = metrics["cold_start"]["seen"]
    unseen = metrics["cold_start"]["unseen"]
    proxy = metrics["market_proxy"]["clean"]
    fig = page("December lane forecast", "Lexington to Fort Wayne  ·  360 miles  ·  Dry Van  ·  32,000 lb", 2)
    ax = fig.add_axes((0.075, 0.52, 0.85, 0.34))
    ax.imshow(plt.imread(output / "scorer_results" / "candidate_december.png"))
    ax.axis("off")

    section(
        fig, 0.5, "Building the fixed-lane forecast",
        "I refit on January–October and predicted every November–December load. The December chart "
        "uses the same model, training coordinates for the fixed lane and the mean market index for "
        "each date from the supplied unlabeled batch. The date drives the weekly market pattern and "
        "quarter-end rise. In September–October, replacing load-level market values with their daily "
        f"means gave a clean MAE of {money(proxy['mae'])}. The original inputs gave "
        f"{money(metrics['folds'][-1]['model']['clean']['mae'])}.",
    )
    section(
        fig, 0.326, "Generalization to unseen cities",
        f"{submission['validation_rows_with_new_city']:,} of the {submission['validation_rows']:,} "
        "scoring loads touch a city absent from training. I removed eight cities from January–August "
        "and predicted September–October. Clean MAE was "
        f"{money(seen['clean']['mae'])} for known-city loads ({seen['raw_all']['n']:,} total) and "
        f"{money(unseen['clean']['mae'])} for loads touching a held-out city ({unseen['raw_all']['n']:,} total). "
        "Coordinates and route geometry provide a fallback for new city names.",
    )
    section(
        fig, 0.172, "Forecast limitations",
        "There is one year of data and no labeled November or December. The quarter-end effect is "
        "inferred from earlier quarters, and the weekly shape relies on market observations for the "
        "dates in the supplied batch. The December series contains point predictions for one lane.",
    )
    return fig


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the PDF report from the scorer chart and backtest results.")
    parser.add_argument("--output-dir", type=Path, default=ROOT, help="Folder with the completed assessment outputs")
    args = parser.parse_args()
    metrics_path = args.output_dir / "scorer_results" / "validation_metrics.json"
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    path = args.output_dir / "freight_rate_report.pdf"
    with PdfPages(path, metadata={"Title": "Spotter Freight Rate Prediction", "Subject": "Model validation and December forecast"}) as pdf:
        for fig in (validation_page(metrics), december_page(metrics, args.output_dir)):
            pdf.savefig(fig)
            plt.close(fig)
    print(f"Created report: {path}")


if __name__ == "__main__":
    main()
