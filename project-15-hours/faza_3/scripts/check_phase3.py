"""Check local API contract and container deliverables for phase 3."""

from pathlib import Path

REQUIRED = [
    Path("src/serving/api.py"),
    Path("tests/api/test_api.py"),
    Path("Dockerfile"),
    Path(".dockerignore"),
    Path("models/churn_model.pkl"),
]


def main() -> None:
    missing = [path for path in REQUIRED if not path.is_file()]
    for path in REQUIRED:
        print(f"{'[OK]' if path.is_file() else '[MISSING]'} {path}")
    if missing:
        raise SystemExit(f"Brakuje {len(missing)} elementów fazy 3.")
    source = Path("src/serving/api.py").read_text(encoding="utf-8")
    absent = [route for route in ("/health", "/predict", "/predict/batch", "/metrics") if route not in source]
    if absent:
        raise SystemExit(f"API nie zawiera endpointów: {', '.join(absent)}")
    print("FAZA 3: PASS — API, testy i konfiguracja kontenera są gotowe.")


if __name__ == "__main__":
    main()