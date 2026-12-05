# Blok 2 — ściągawka projektu

Plan minutowy jest w [`BLOK_2_projekt.md`](BLOK_2_projekt.md). Wykonujcie te kroki w repo zespołu, nie w repozytorium kursu.

> **Powiązane laboratoria:** [Lab 3 — walidacja danych](../../labs-9-hours-PL/lab_03_walidacja_danych.md) i [Lab 4 — REST API i serwowanie](../../labs-9-hours-PL/lab_04_rest_api_serwowanie.md) — pełne opisy tematów laboratoryjnych; kroki projektu znajdują się w [`BLOK_2_projekt.md`](BLOK_2_projekt.md).

## Kontrola przed komendami

```bash
pwd                              # ~/mlops/projekt-ZESPOL
source ~/mlops/materials-about-MLOps/.venv/bin/activate
test -f models/churn_model.pkl && echo "model OK"
```

## Instalacja rozszerzenia i testy

```bash
COURSE_REPO=~/mlops/materials-about-MLOps
cp -r "$COURSE_REPO/labs-9-hours-PL/starter-kit/dodatki/blok_2/." .
cp "$COURSE_REPO/project-9-hours/faza_2/scripts/check_phase2.py" scripts/
pytest tests/api -q
python scripts/check_phase2.py
```

Testy API oczekują modelu testowego tymczasowego. Rzeczywisty API ładuje `models/churn_model.pkl` raz przy starcie, nie przy każdym żądaniu.

## Smoke test

W terminalu A, z katalogu repo:

```bash
uvicorn src.serving.api:app --host 127.0.0.1 --port 8000
```

W terminalu B:

```bash
curl -i http://127.0.0.1:8000/health
curl -sS -X POST http://127.0.0.1:8000/predict \
  -H 'Content-Type: application/json' \
  -d '{"customer_id":1,"age":42,"income":60000,"tenure_months":36,"num_products":2,"has_credit_card":1,"is_active":1,"balance":12000,"num_transactions_30d":18}'
curl -sS -X POST http://127.0.0.1:8000/predict/batch \
  -H 'Content-Type: application/json' \
  -d '{"records":[{"customer_id":1,"age":42,"income":60000,"tenure_months":36,"num_products":2,"has_credit_card":1,"is_active":1,"balance":12000,"num_transactions_30d":18}]}'
curl -sS http://127.0.0.1:8000/metrics
```

Odpowiedź predykcji zależy od wytrenowanego modelu, więc sprawdzajcie typ i zakres, nie konkretną liczbę. W README dopiszcie, że serwis demo nie ma uwierzytelniania, logowania użytkowników ani gwarancji produkcyjnej.

## Mapa plików i czego nie commitować

| Plik | Rola | Git |
|---|---|---|
| `src/serving/api.py` | API, kontrakt wejścia, pochodne cechy, metryki | tak |
| `tests/api/test_api.py` | testy zdrowia, predykcji, batch i walidacji | tak |
| `Dockerfile`, `.dockerignore` | opcjonalny obraz lokalny | tak |
| `models/churn_model.pkl` | wyjście DVC | nie |
| `data/`, `mlflow.db`, `mlruns/` | dane lokalne i tracking | nie |

## Typowe błędy

| Objaw | Przyczyna / naprawa |
|---|---|
| API 503 | Model nie istnieje / nie jest czytelny: `dvc repro`, potem restart Uvicorna. |
| `422 Unprocessable Entity` | Brak pola, zły typ lub ograniczenie Pydantic (np. `age < 18`). |
| Błąd liczby cech lub `feature names` | API musi tworzyć tę samą listę i kolejność cech co `params.yaml` / `train.py`; dopasujcie też testy. |
| Dwa procesy korzystają z 8000 | Zatrzymajcie pierwszy proces; nie uruchamiajcie dwóch serwerów jednocześnie. |
| `check_phase2.py` nie widzi pliku | Uruchomcie go z repo projektu i sprawdźcie, czy skopiowano kontroler oraz dodatki. |

W razie blokady przez 10 minut: pokażcie prowadzącemu `pwd`, pełny błąd i `git status --short`. Serwer zatrzymuje `Ctrl+C`.