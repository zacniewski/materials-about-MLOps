# Blok 2 — ściągawka projektu

Główny plan: [`BLOK_2_projekt.md`](BLOK_2_projekt.md). Polecenia wykonujcie z repo zespołu i aktywnym venv.

## Wymagania punktu startowego

```bash
cd ~/mlops/projekt-ZESPOL
source ~/mlops/materials-about-MLOps/.venv/bin/activate
dvc repro
pytest tests/data -q
python scripts/check_phase1.py
```

## Trzy lub więcej eksperymentów

Terminal A:

```bash
mlflow server --backend-store-uri sqlite:///mlflow.db --artifacts-destination ./mlartifacts --host 127.0.0.1 --port 5000
```

Terminal B:

```bash
export MLFLOW_TRACKING_URI=http://127.0.0.1:5000
python -m scripts.run_experiments
python -m scripts.compare_experiments --top 4
```

Pełny sweep uruchamia cztery konfiguracje, a `--quick` tylko dwie. Dla minimum fazy 2 użyjcie pełnego wariantu.

## Raport championa

```bash
COURSE_REPO=~/mlops/materials-about-MLOps
cp -r "$COURSE_REPO/labs-15-hours-PL/starter-kit/dodatki/blok_2/." .
pytest tests/scripts/test_export_experiments.py -q
python -m scripts.export_experiments --min-runs 3
python -c 'import json; r=json.load(open("reports/experiments.json")); print(r["run_count"], r["champion_run_id"], r["selection_metric"])'
python scripts/check_phase2.py
```

Rejestracja: wstawcie ID championa z raportu/rankingu, nie dosłowny tekst `RUN_ID`:

```bash
python -m scripts.registry_aliases ID_Z_RAPORTU --name churn-random-forest --alias candidate
```

## IQR i prywatność

```bash
python -c 'import pandas as pd; from src.data.anomaly_detection import IQRAnomalyDetector; f=pd.read_parquet("data/processed/train.parquet"); d=IQRAnomalyDetector().fit(f, ["age", "income", "balance"]); flags=d.predict(f); print(f"anomalies={int(flags.sum())}/{len(flags)}")'
```

Traktujcie IQR jako wskazówkę do sprawdzenia danych. Do Gita trafiają raporty techniczne i karta, nie prywatne dane, model, `mlflow.db` ani `mlartifacts/`.

| Objaw | Naprawa |
|---|---|
| Eksperyment nie istnieje | Uruchomcie najpierw `run_experiments`, sprawdźcie nazwę `churn-baseline` i URI serwera. |
| Eksport zgłasza mniej niż 3 | Wykonajcie pełny sweep bez `--quick`; wymagane są zakończone runy z ROC-AUC. |
| Check phase2 zgłasza brak walidacji | `dvc repro`, sprawdźcie `reports/validation.json` oraz klucz `passed`. |
| MLflow server nie startuje | W aktywnym kursowym venv sprawdźcie `python -m pip show sqlalchemy`; wymagane `sqlalchemy<2.1`. |

Zamknijcie serwer `Ctrl+C` po eksporcie i rejestracji championa.