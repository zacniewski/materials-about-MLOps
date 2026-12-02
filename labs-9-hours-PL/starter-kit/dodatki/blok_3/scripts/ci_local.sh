#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."
echo "[1/6] Lint"
ruff check .
echo "[2/6] Generate deterministic data"
python scripts/generate_data.py
echo "[3/6] Reproduce DVC pipeline"
dvc repro
echo "[4/6] Run tests"
pytest -q
echo "[5/6] Check phase 1 quality gate when available"
if [[ -f scripts/check_phase1.py ]]; then
    python scripts/check_phase1.py
else
    echo "Phase 1 project quality gate not found; skipping this project-only check."
fi
echo "[6/6] Smoke-test drift monitoring"
python scripts/simulate_drift.py --severity none
python -m scripts.check_drift --current reports/drift/current_none.parquet --report reports/drift/local_ci_report.json
echo "CI checks passed."