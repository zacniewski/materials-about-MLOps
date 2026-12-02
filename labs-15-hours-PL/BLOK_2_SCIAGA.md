# Blok 2 — ściągawka laboratorium

Plan minutowy: [`BLOK_2_laboratorium.md`](BLOK_2_laboratorium.md). Komendy wykonujcie z głównego katalogu kopii startera przy aktywnym kursowym venv.

## Walidacja i DVC

```bash
pytest tests/data -q
python -m scripts.validate_data --input data/processed/train.parquet --report reports/validation.json
```

Do istniejącego `dvc.yaml` przenieście sam stage `validate` z `dvc_lab03_validate.yaml` pod obecny `stages:` i dopiszcie `reports/validation.json` do `deps` etapu `train`. Następnie:

```bash
dvc repro
dvc dag
cat reports/validation.json
```

Nie wklejajcie drugiego nagłówka `stages:`. W projekcie phase 1 ten etap jest już częścią `dvc.yaml`.

## Great Expectations i IQR

```bash
python scripts/validate_gx.py --input data/processed/train.parquet
python -c 'import pandas as pd; from src.data.anomaly_detection import IQRAnomalyDetector; f=pd.read_parquet("data/processed/train.parquet"); d=IQRAnomalyDetector().fit(f, ["age", "income", "balance"]); flags=d.predict(f); print(f"anomalies={int(flags.sum())}/{len(flags)}")'
```

Liczba anomalnych wierszy zależy od danych; IQR sygnalizuje obserwacje poza zakresem, a nie dowodzi, że są błędne.

## Eksperymenty, champion i raport

W terminalu A:

```bash
mlflow server --backend-store-uri sqlite:///mlflow.db --artifacts-destination ./mlartifacts --host 127.0.0.1 --port 5000
```

W terminalu B:

```bash
export MLFLOW_TRACKING_URI=http://127.0.0.1:5000
python -m scripts.run_experiments
python -m scripts.compare_experiments --top 4
```

Wybierzcie istniejący `RUN_ID` z rankingu i wstawcie go zamiast placeholdera:

```bash
python -m scripts.registry_aliases RUN_ID --name churn-random-forest --alias candidate
COURSE_REPO=~/mlops/materials-about-MLOps
cp -r "$COURSE_REPO/labs-15-hours-PL/starter-kit/dodatki/blok_2/." .
pytest tests/scripts/test_export_experiments.py -q
python -m scripts.export_experiments --min-runs 3
```

Raport trafia do `reports/experiments.json` i zawiera runy uporządkowane malejąco po ROC-AUC, `champion_run_id` oraz parametry/metryki. Raport nie przenosi modelu ani nie zastępuje testu na holdout.

## Szybka diagnostyka

| Objaw | Co sprawdzić |
|---|---|
| `dvc repro` rusza trening mimo błędnej walidacji | `validate` musi być przed `train`, a raport walidacji ma być jego zależnością. |
| MLflow nie łączy się | Serwer w drugim terminalu, URI `127.0.0.1:5000`, właściwy venv; jeśli SQLAlchemy >2.0.x, zastosuj ograniczenie `sqlalchemy<2.1` z instrukcji środowiska. |
| Brak 3 runów w JSON | Pełny sweep, brak `--quick`, właściwy eksperyment `churn-baseline`. |
| Registry odrzuca alias | Sprawdźcie ID runu, tracking URI i czy registry używa lokalnego backendu obsługiwanego przez MLflow. |

Zatrzymanie: `Ctrl+C` w terminalu serwera. MLflow słucha tylko lokalnie i nie powinien być wystawiany do sieci.