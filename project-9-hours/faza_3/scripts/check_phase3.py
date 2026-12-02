"""Check final project deliverables and the deliberate severe-drift report."""

import json
from pathlib import Path

REQUIRED = [
    Path("src/monitoring/drift.py"),
    Path("tests/monitoring/test_drift.py"),
    Path("scripts/ci_local.sh"),
    Path(".github/workflows/ci.yml"),
    Path("reports/drift/severe.json"),
    Path("PODSUMOWANIE_PROJEKTU.md"),
]


def main() -> None:
    missing = [path for path in REQUIRED if not path.is_file()]
    for path in REQUIRED:
        print(f"{'[OK]' if path.is_file() else '[MISSING]'} {path}")
    if missing:
        raise SystemExit(f"Brakuje {len(missing)} elementów. Wykonajcie checklistę bloku 3.")
    report = json.loads(Path("reports/drift/severe.json").read_text(encoding="utf-8"))
    if report.get("overall_drift") is not True:
        raise SystemExit("Raport severe.json powinien mieć overall_drift: true.")
    if not Path("PODSUMOWANIE_PROJEKTU.md").read_text(encoding="utf-8").strip():
        raise SystemExit("PODSUMOWANIE_PROJEKTU.md jest pusty.")
    print("FAZA 3: PASS — raport dryfu, CI i podsumowanie są gotowe.")


if __name__ == "__main__":
    main()