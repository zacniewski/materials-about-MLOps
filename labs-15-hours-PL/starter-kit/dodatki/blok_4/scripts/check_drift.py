"""Compare a batch with the training reference and write a JSON report."""

import argparse
import json
from pathlib import Path

import pandas as pd
import yaml

from src.monitoring.drift import compare_frames


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, default=Path("data/processed/train.parquet"))
    parser.add_argument("--current", type=Path, required=True)
    parser.add_argument("--report", type=Path, default=Path("reports/drift/drift_report.json"))
    parser.add_argument("--params", type=Path, default=Path("params.yaml"))
    args = parser.parse_args()
    features = yaml.safe_load(args.params.read_text(encoding="utf-8"))["features"]
    report = compare_frames(pd.read_parquet(args.reference), pd.read_parquet(args.current), features)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Drifted features: {', '.join(report['drifted_features']) or 'none'}")
    print(f"High-drift gate: {'FAIL' if report['overall_drift'] else 'PASS'}")
    print(f"Report: {args.report}")
    if report["overall_drift"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()