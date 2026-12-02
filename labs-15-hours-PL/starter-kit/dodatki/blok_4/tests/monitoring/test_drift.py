"""Tests for PSI and KS drift checks."""

import numpy as np
import pandas as pd
import pytest

from scripts.simulate_drift import simulate
from src.monitoring.drift import (
    compare_feature,
    compare_frames,
    population_stability_index,
)


def test_identical_samples_have_zero_psi_and_no_drift():
    sample = np.arange(100, dtype=float)
    assert population_stability_index(sample, sample) == pytest.approx(0.0)
    assert compare_feature(sample, sample, "x")["severity"] == "none"


def test_separated_samples_are_high_drift():
    result = compare_feature(np.arange(100), np.arange(100) + 100, "x")
    assert result["severity"] == "high"
    assert result["drift_detected"]


def test_empty_samples_and_missing_columns_are_rejected():
    with pytest.raises(ValueError, match="finite values"):
        population_stability_index([], [1])
    with pytest.raises(ValueError, match="finite values"):
        population_stability_index([1, np.nan], [1, 2])
    with pytest.raises(ValueError, match="Missing feature columns"):
        compare_frames(pd.DataFrame({"x": [1]}), pd.DataFrame({"y": [1]}), ["x"])
    with pytest.raises(ValueError, match="At least one feature"):
        compare_frames(pd.DataFrame({"x": [1]}), pd.DataFrame({"x": [1]}), [])


def test_simulation_does_not_modify_input_and_severe_batch_drifts():
    original = pd.DataFrame(
        {
            "age": np.linspace(20, 70, 100),
            "income": np.linspace(20_000, 100_000, 100),
            "balance": np.linspace(100, 10_000, 100),
            "num_products": np.full(100, 2),
            "tenure_months": np.arange(100),
            "income_per_age": np.linspace(1_000, 1_500, 100),
            "balance_per_product": np.linspace(50, 5_000, 100),
            "is_long_tenure": np.ones(100),
        }
    )
    before = original.copy()
    changed = simulate(original, "severe")
    assert changed is not original
    pd.testing.assert_frame_equal(original, before)
    pd.testing.assert_frame_equal(changed, simulate(original, "severe"))
    report = compare_frames(original, changed, list(original.columns))
    assert report["overall_drift"]


def test_unknown_drift_severity_is_rejected():
    with pytest.raises(ValueError, match="severity must be"):
        simulate(pd.DataFrame({"age": [42]}), "extreme")