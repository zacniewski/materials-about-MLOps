"""Export MLflow runs and the selected champion to a JSON report."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

import mlflow

METRICS = ("roc_auc", "f1", "accuracy")
PARAMS = ("n_estimators", "max_depth", "min_samples_split")


def build_report(experiment_name: str, runs: list[dict[str, Any]]) -> dict[str, Any]:
    """Build a stable, serializable report from normalized run records."""
    ranked = sorted(
        runs,
        key=lambda run: float(run.get("metrics", {}).get("roc_auc") or 0.0),
        reverse=True,
    )
    return {
        "experiment": experiment_name,
        "run_count": len(ranked),
        "champion_run_id": ranked[0]["run_id"] if ranked else None,
        "selection_metric": "roc_auc",
        "runs": ranked,
    }


def collect_runs(experiment_name: str, tracking_uri: str) -> list[dict[str, Any]]:
    mlflow.set_tracking_uri(tracking_uri)
    experiment = mlflow.get_experiment_by_name(experiment_name)
    if experiment is None:
        raise SystemExit(f"Eksperyment {experiment_name!r} nie istnieje w MLflow.")
    frame = mlflow.search_runs(
        experiment_ids=[experiment.experiment_id],
        order_by=["metrics.roc_auc DESC"],
        max_results=1000,
    )
    records = []
    for _, row in frame.iterrows():
        records.append(
            {
                "run_id": str(row["run_id"]),
                "metrics": {
                    metric: float(row[f"metrics.{metric}"])
                    for metric in METRICS
                    if f"metrics.{metric}" in row and row[f"metrics.{metric}"] is not None
                },
                "params": {
                    param: str(row[f"params.{param}"])
                    for param in PARAMS
                    if f"params.{param}" in row and row[f"params.{param}"] is not None
                },
            }
        )
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", default="churn-baseline")
    parser.add_argument(
        "--tracking-uri",
        default=os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000"),
    )
    parser.add_argument("--output", type=Path, default=Path("reports/experiments.json"))
    parser.add_argument("--min-runs", type=int, default=3)
    args = parser.parse_args()
    if args.min_runs < 1:
        parser.error("--min-runs musi być większe od zera")

    report = build_report(args.experiment, collect_runs(args.experiment, args.tracking_uri))
    if report["run_count"] < args.min_runs:
        raise SystemExit(
            f"Znaleziono {report['run_count']} runów; wymagane minimum: {args.min_runs}. "
            "Uruchomcie kolejne eksperymenty MLflow."
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(
        f"Zapisano {report['run_count']} runów do {args.output}; "
        f"champion={report['champion_run_id']}"
    )


if __name__ == "__main__":
    main()