"""Small PSI/KS drift checks for the course dataset."""

import numpy as np
import pandas as pd
from scipy import stats


def population_stability_index(reference, current, bins: int = 10) -> float:
    """Calculate PSI using quantile bins defined only by the reference sample."""
    reference = np.asarray(reference, dtype=float)
    current = np.asarray(current, dtype=float)
    if reference.size == 0 or current.size == 0:
        raise ValueError("Reference and current samples must contain finite values.")
    if not np.isfinite(reference).all() or not np.isfinite(current).all():
        raise ValueError("Reference and current samples must contain finite values.")
    if bins < 2:
        raise ValueError("bins must be at least 2")
    if np.ptp(reference) == 0:
        return 0.0 if np.all(current == reference[0]) else 1.0

    edges = np.unique(np.quantile(reference, np.linspace(0, 1, bins + 1)))
    edges[0] = -np.inf
    edges[-1] = np.inf
    ref_counts = np.histogram(reference, bins=edges)[0].astype(float)
    cur_counts = np.histogram(current, bins=edges)[0].astype(float)
    ref_share = (ref_counts + 1e-6) / (ref_counts.sum() + 1e-6 * len(ref_counts))
    cur_share = (cur_counts + 1e-6) / (cur_counts.sum() + 1e-6 * len(cur_counts))
    return float(np.sum((cur_share - ref_share) * np.log(cur_share / ref_share)))


def compare_feature(reference, current, feature: str) -> dict:
    reference = np.asarray(reference, dtype=float)
    current = np.asarray(current, dtype=float)
    if reference.size == 0 or current.size == 0:
        raise ValueError(f"Feature {feature!r} has no finite samples.")
    if not np.isfinite(reference).all() or not np.isfinite(current).all():
        raise ValueError(f"Feature {feature!r} contains non-finite samples.")
    psi = population_stability_index(reference, current)
    ks = stats.ks_2samp(reference, current)
    severity = "high" if psi >= 0.2 else "medium" if psi >= 0.1 else "none"
    return {
        "feature": feature,
        "psi": float(psi),
        "ks_statistic": float(ks.statistic),
        "ks_pvalue": float(ks.pvalue),
        "severity": severity,
        "drift_detected": severity != "none",
    }


def compare_frames(reference: pd.DataFrame, current: pd.DataFrame, features: list[str]) -> dict:
    if not features:
        raise ValueError("At least one feature is required.")
    missing = sorted(set(features) - set(reference.columns) | (set(features) - set(current.columns)))
    if missing:
        raise ValueError(f"Missing feature columns: {', '.join(missing)}")
    results = [
        compare_feature(reference[name], current[name], name)
        for name in features
    ]
    drifted = [item["feature"] for item in results if item["drift_detected"]]
    return {
        "n_reference_samples": len(reference),
        "n_current_samples": len(current),
        "overall_drift": any(item["severity"] == "high" for item in results),
        "drifted_features": drifted,
        "features": results,
    }