"""Check data validation and MLflow champion deliverables for phase 2."""

import json
from pathlib import Path

REQUIRED = [
    Path("reports/validation.json"),
    Path("reports/experiments.json"),
    Path("scripts/export_experiments.py"),
]


def main() -> None:
    missing = [path for path in REQUIRED if not path.is_file()]
    for path in REQUIRED:
        print(f"{'[OK]' if path.is_file() else '[MISSING]'} {path}")
    if missing:
        raise SystemExit(f"Brakuje {len(missing)} elementów fazy 2.")

    validation = json.loads(Path("reports/validation.json").read_text(encoding="utf-8"))
    experiments = json.loads(Path("reports/experiments.json").read_text(encoding="utf-8"))
    if validation.get("passed") is not True:
        raise SystemExit("Raport walidacji nie ma passed: true.")
    runs = experiments.get("runs", [])
    champion = experiments.get("champion_run_id")
    run_ids = {run.get("run_id") for run in runs}
    if len(runs) < 3 or experiments.get("run_count", 0) < 3:
        raise SystemExit("Raport eksperymentów musi zawierać co najmniej 3 runy.")
    if not champion or champion not in run_ids:
        raise SystemExit("champion_run_id musi wskazywać jeden z wyeksportowanych runów.")
    if experiments.get("selection_metric") != "roc_auc":
        raise SystemExit("Champion ma być wybrany według roc_auc.")
    print("FAZA 2: PASS — walidacja i porównanie eksperymentów są gotowe.")


if __name__ == "__main__":
    main()