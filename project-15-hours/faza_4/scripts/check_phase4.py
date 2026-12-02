"""Check monitoring reports and the retraining runbook for phase 4."""

import json
from pathlib import Path

REQUIRED = [
    Path("src/monitoring/drift.py"),
    Path("tests/monitoring/test_drift.py"),
    Path("reports/drift/none.json"),
    Path("reports/drift/severe.json"),
    Path("RUNBOOK.md"),
]


def main() -> None:
    missing = [path for path in REQUIRED if not path.is_file()]
    for path in REQUIRED:
        print(f"{'[OK]' if path.is_file() else '[MISSING]'} {path}")
    if missing:
        raise SystemExit(f"Brakuje {len(missing)} elementów fazy 4.")
    none_report = json.loads(Path("reports/drift/none.json").read_text(encoding="utf-8"))
    severe_report = json.loads(Path("reports/drift/severe.json").read_text(encoding="utf-8"))
    if none_report.get("overall_drift") is True:
        raise SystemExit("Raport none.json nie powinien wskazywać overall_drift: true.")
    if severe_report.get("overall_drift") is not True:
        raise SystemExit("Raport severe.json powinien wskazywać overall_drift: true.")
    runbook = Path("RUNBOOK.md").read_text(encoding="utf-8").lower()
    required_topics = ("właściciel", "etykiet", "retraining", "rollback")
    absent = [topic for topic in required_topics if topic not in runbook]
    if absent:
        raise SystemExit(f"RUNBOOK.md nie opisuje: {', '.join(absent)}.")
    empty_fields = [
        line.strip()
        for line in runbook.splitlines()
        if line.strip().startswith("-") and line.strip().endswith(":")
    ]
    if empty_fields:
        raise SystemExit("Uzupełnijcie puste pola w RUNBOOK.md przed zaliczeniem.")
    print("FAZA 4: PASS — raporty monitoringu i runbook są gotowe.")


if __name__ == "__main__":
    main()