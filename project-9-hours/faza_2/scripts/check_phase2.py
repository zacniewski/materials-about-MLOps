"""Check that the project has the phase 2 validation and API deliverables."""

from pathlib import Path

REQUIRED = [
    Path("models/churn_model.pkl"),
    Path("reports/validation.json"),
    Path("reports/evaluation_metrics.json"),
    Path("src/serving/api.py"),
    Path("tests/api/test_api.py"),
]


def main() -> None:
    missing = [path for path in REQUIRED if not path.is_file()]
    for path in REQUIRED:
        print(f"{'[OK]' if path.is_file() else '[MISSING]'} {path}")
    if missing:
        raise SystemExit(f"Brakuje {len(missing)} elementów. Wykonajcie checklistę bloku 2.")
    source = Path("src/serving/api.py").read_text(encoding="utf-8")
    endpoints = ["/health", "/predict", "/predict/batch", "/metrics"]
    absent = [endpoint for endpoint in endpoints if endpoint not in source]
    if absent:
        raise SystemExit(f"API nie zawiera endpointów: {', '.join(absent)}")
    print("FAZA 2: PASS — walidacja, model i API są w repozytorium.")


if __name__ == "__main__":
    main()