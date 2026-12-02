"""Create a deterministic current batch with none, mild, or severe drift."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def simulate(frame: pd.DataFrame, severity: str, seed: int = 42) -> pd.DataFrame:
    """Return a modified copy; never overwrite the reference dataset."""
    if severity not in {"none", "mild", "severe"}:
        raise ValueError("severity must be 'none', 'mild', or 'severe'")
    result = frame.copy()
    if severity == "none":
        return result
    rng = np.random.default_rng(seed)
    if severity == "mild":
        result["age"] = (result["age"] + 5).clip(18, 100)
        result["income"] *= 1.25
        result["balance"] *= 1.25
    else:
        result["age"] = (result["age"] + 25).clip(18, 100)
        result["income"] *= 2.5
        result["balance"] *= 2.5
        result["tenure_months"] = (result["tenure_months"] + 60).clip(0, 600)
    result["income"] *= 1 + rng.normal(0, 0.01, len(result))
    result["income_per_age"] = result["income"] / result["age"]
    result["balance_per_product"] = result["balance"] / result["num_products"]
    result["is_long_tenure"] = (result["tenure_months"] > 24).astype(int)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--severity", choices=["none", "mild", "severe"], default="severe")
    parser.add_argument("--input", type=Path, default=Path("data/processed/test.parquet"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    output = args.output or Path(f"reports/drift/current_{args.severity}.parquet")
    frame = pd.read_parquet(args.input)
    simulated = simulate(frame, args.severity, args.seed)
    output.parent.mkdir(parents=True, exist_ok=True)
    simulated.to_parquet(output, index=False)
    print(f"Created {args.severity} batch: {output} ({len(simulated):,} rows)")


if __name__ == "__main__":
    main()