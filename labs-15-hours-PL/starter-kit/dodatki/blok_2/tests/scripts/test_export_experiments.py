from scripts.export_experiments import build_report


def test_build_report_selects_highest_roc_auc_run() -> None:
    report = build_report(
        "churn-baseline",
        [
            {"run_id": "low", "metrics": {"roc_auc": 0.71}},
            {"run_id": "high", "metrics": {"roc_auc": 0.82}},
        ],
    )

    assert report["champion_run_id"] == "high"
    assert report["run_count"] == 2
    assert [run["run_id"] for run in report["runs"]] == ["high", "low"]


def test_build_report_handles_empty_runs() -> None:
    report = build_report("empty", [])

    assert report["run_count"] == 0
    assert report["champion_run_id"] is None