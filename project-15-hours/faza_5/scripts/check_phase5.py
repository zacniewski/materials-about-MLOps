"""Check CI, KFP and final-summary deliverables for phase 5."""

from pathlib import Path

REQUIRED = [
    Path(".github/workflows/ci.yml"),
    Path("scripts/ci_local.sh"),
    Path("pipeline/churn_pipeline.py"),
    Path("pipeline/churn_pipeline.yaml"),
    Path("tests/test_kfp_pipeline.py"),
    Path("PODSUMOWANIE_PROJEKTU.md"),
]


def main() -> None:
    missing = [path for path in REQUIRED if not path.is_file()]
    for path in REQUIRED:
        print(f"{'[OK]' if path.is_file() else '[MISSING]'} {path}")
    if missing:
        raise SystemExit(f"Brakuje {len(missing)} elementów fazy 5.")
    summary = Path("PODSUMOWANIE_PROJEKTU.md").read_text(encoding="utf-8").strip()
    if len(summary) < 100:
        raise SystemExit("Uzupełnijcie PODSUMOWANIE_PROJEKTU.md dowodami i ograniczeniami.")
    if "[nazwa zespołu]" in summary.lower() or any(
        line.strip().startswith("-") and line.strip().endswith(":")
        for line in summary.splitlines()
    ):
        raise SystemExit("Uzupełnijcie puste pola i nazwę zespołu w podsumowaniu.")
    pipeline = Path("pipeline/churn_pipeline.yaml").read_text(encoding="utf-8")
    if "mlops-course-local-demo" not in pipeline:
        raise SystemExit("Skompilowany YAML nie zawiera oczekiwanego pipeline'u KFP.")
    print("FAZA 5: PASS — CI, KFP i podsumowanie są gotowe.")


if __name__ == "__main__":
    main()