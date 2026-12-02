#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."
echo "[1/7] Lint"
ruff check .
echo "[2/7] Generate deterministic data"
python scripts/generate_data.py
echo "[3/7] Reproduce DVC pipeline"
dvc repro
echo "[4/7] Run tests"
pytest -q
echo "[5/7] Check phase 1 quality gate"
if [[ -f scripts/check_phase1.py ]]; then
    python scripts/check_phase1.py
else
    echo "Project-only quality gate not found; skipping this project-only check."
fi
echo "[6/7] Smoke-test drift monitoring"
python scripts/simulate_drift.py --severity none
python -m scripts.check_drift --current reports/drift/current_none.parquet --report reports/drift/local_ci_report.json
echo "[7/7] Compile KFP pipeline"
python pipeline/churn_pipeline.py --output /tmp/churn_pipeline.yaml
echo "CI checks passed."