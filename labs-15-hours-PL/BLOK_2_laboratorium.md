# Blok 2 — laboratorium (180 min)

## Cel

Rozwinąć pipeline z bloku 1 o **jawną walidację danych, bramkę DVC, kontrolę anomalii, offline feature store i powtarzalne porównanie eksperymentów MLflow**. Kod jest przygotowany: edytujecie tylko konfigurację DVC zgodnie z checklistą, uruchamiacie komendy i wyjaśniacie dowody.

Pracujcie w `~/mlops/mlops-project`, w VM Ubuntu 24.04 i aktywnym venv. W projekcie zespołu użyjcie osobnego repo. Jeśli `dvc repro` z bloku 1 nie przechodzi, najpierw naprawcie baseline.

## Checklista 180 min

| Minuty | Zadanie | Komenda / jak użyć | Oczekiwany wynik |
|---:|---|---|---|
| 0–10 | Potwierdźcie katalog, venv i baseline. | `pwd`; `source ~/mlops/materials-about-MLOps/.venv/bin/activate`; `dvc repro` | Znajdujecie się w kopii laboratorium; pipeline odtwarza dane i model. |
| 10–25 | Uruchomcie testy i walidację batcha. | `pytest tests/data -q`; `python -m scripts.validate_data --input data/processed/train.parquet --report reports/validation.json` | Testy przechodzą, raport kończy się `passed: true` i zawiera nazwy sprawdzonych reguł. |
| 25–40 | Przejrzyjcie test negatywny. | `pytest tests/data/test_validation.py -q`; otwórzcie `test_invalid_age_fails_report` | Przykładowy wiek poza zakresem oblewa regułę; surowy zbiór nie został zmieniony. |
| 40–60 | Dodajcie `validate` jako stage DVC przed treningiem. | Scalcie stage `validate` z `dvc_lab03_validate.yaml` pod istniejącym `stages:` w `dvc.yaml`, dodajcie `reports/validation.json` do `deps` etapu `train`; `dvc repro`; `dvc dag` | DAG pokazuje `preprocess → validate → train`; błędna walidacja zatrzymuje dalszy trening. Nie dodawajcie drugiego klucza `stages:`. |
| 60–75 | Użyjcie Great Expectations jako drugiej, małej demonstracji. | `python scripts/validate_gx.py --input data/processed/train.parquet` | Expectation braku wartości `churn` przechodzi; narzędzie nie zastępuje testów i walidacji domenowej. |
| 75–90 | Sprawdźcie IQR na dwóch cechach. | Komenda z sekcji „IQR” w [`BLOK_2_SCIAGA.md`](BLOK_2_SCIAGA.md) | Powstaje liczba wierszy oznaczonych jako anomalne; zespół umie wyjaśnić, że próg jest heurystyką, nie etykietą błędu. |
| 90–105 | Odczytajcie cechy z offline feature store. | Wykonajcie przykład z `README.md`, sekcja „Laboratorium 3” | `customer_features_v1` zawiera ID i wyliczone `income_per_age`; ten sam wzór musi być użyty przy treningu i predykcji. |
| 105–115 | Uruchomcie MLflow server w osobnym terminalu. | `mlflow server --backend-store-uri sqlite:///mlflow.db --artifacts-destination ./mlartifacts --host 127.0.0.1 --port 5000` | Serwer nasłuchuje tylko na `127.0.0.1`; UI otwiera się w VM. |
| 115–140 | Wykonajcie pełny sweep, a nie tylko szybki wariant. | W terminalu roboczym: `export MLFLOW_TRACKING_URI=http://127.0.0.1:5000`; `python -m scripts.run_experiments`; `python -m scripts.compare_experiments --top 4` | Cztery runy mają parametry i ROC-AUC z 3-fold CV; najwyższy wynik jest na górze rankingu. |
| 140–155 | Zarejestrujcie championa i zapiszcie decyzję. | `python -m scripts.registry_aliases RUN_ID --name churn-random-forest --alias candidate` (podmieńcie `RUN_ID`) | W MLflow Model Registry widzicie wersję wskazanego runu z aliasem `candidate`. |
| 155–172 | Wyeksportujcie porównanie i sprawdźcie raport. | Skopiujcie skrypt z ściągawki; `python -m scripts.export_experiments --min-runs 3`; `python -c 'import json; r=json.load(open("reports/experiments.json")); print(r["run_count"], r["champion_run_id"])'` | Raport JSON ma co najmniej 3 runy, wybraną metrykę `roc_auc` oraz `champion_run_id`. |
| 172–180 | Zapiszcie uzasadnienie i zamknijcie serwer. | Wpiszcie do notatek metrykę, champion ID, trade-off i ograniczenie; `Ctrl+C` w terminalu serwera | Zespół potrafi obronić wybór, a MLflow server jest zatrzymany. |

## Kryteria wyjścia

- [ ] `dvc repro` kończy się sukcesem, a DAG zawiera walidację przed treningiem.
- [ ] Testy danych i co najmniej jedna walidacja batcha przechodzą; test negatywny pokazuje oczekiwane odrzucenie.
- [ ] Feature store zbudowano lub zespół potrafi wyjaśnić wspólną definicję cech.
- [ ] W MLflow są ≥3 runy; zapisano uzasadniony run ID championa i raport `reports/experiments.json`.

## Rozszerzenia dla szybszych zespołów

- Porównajcie ranking `roc_auc` z `f1`; nie wybierajcie modelu wyłącznie po accuracy przy niezbalansowanym targetcie.
- Uruchomcie `python scripts/validate_gx.py` na innej kolumnie, po wcześniejszym sprawdzeniu jej typu i braków.
- Dla własnego zbioru wykonajcie tylko inspekcję i mapę kolumn; kodowanie nowego schematu zostawcie na czas między blokami.

## Typowe potknięcia

- **DVC nie widzi etapu walidacji:** sprawdźcie, czy nie utworzyliście drugiego `stages:` i czy `reports/validation.json` jest zależnością treningu.
- **MLflow zwraca za mało runów:** usuńcie `--quick`; minimum to trzy, standardowy sweep wykonuje cztery konfiguracje.
- **Eksport zgłasza minimum runów:** upewnijcie się, że klient ma `MLFLOW_TRACKING_URI` i że eksperyment ma runy w statusie zakończonym.
- **`experiments.json` wybiera run bez ROC-AUC:** sprawdźcie, czy eksport dotyczy `churn-baseline` i czy wybrane runy miały metrykę `roc_auc`.

Pełniejsze opisy: [`lab_03_walidacja_danych.md`](lab_03_walidacja_danych.md), [`lab_02_mlflow_tracking.md`](lab_02_mlflow_tracking.md).