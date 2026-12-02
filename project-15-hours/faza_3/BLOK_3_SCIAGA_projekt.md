# Blok 3 — ściągawka projektu

Plan: [`BLOK_3_projekt.md`](BLOK_3_projekt.md). Wykonujcie polecenia z repo zespołu.

## Kopia dodatku i API

```bash
cd ~/mlops/projekt-ZESPOL
source ~/mlops/materials-about-MLOps/.venv/bin/activate
dvc repro
COURSE_REPO=~/mlops/materials-about-MLOps
cp -r "$COURSE_REPO/labs-15-hours-PL/starter-kit/dodatki/blok_3/." .
pytest tests/api -q
```

## Smoke test

Terminal A:

```bash
uvicorn src.serving.api:app --host 127.0.0.1 --port 8000
```

Terminal B:

```bash
curl -i http://127.0.0.1:8000/health
curl -sS -X POST http://127.0.0.1:8000/predict \
  -H 'Content-Type: application/json' \
  -d '{"customer_id":1,"age":42,"income":60000,"tenure_months":36,"num_products":2,"has_credit_card":1,"is_active":1,"balance":12000,"num_transactions_30d":18}'
curl -sS http://127.0.0.1:8000/metrics
```

Sprawdźcie: health HTTP 200; prawdopodobieństwo `0..1`; klasa `0`/`1`; `age: 10` zwraca 422. Konkretna wartość zależy od wytrenowanego modelu. API domyślnie ładuje `models/churn_model.pkl` z DVC, a nie automatycznie alias championa z MLflow — opiszcie to w README.

## Docker i kontrola

```bash
docker build -t zespol-api .
docker run --rm --name zespol-api -p 127.0.0.1:8000:8000 zespol-api
```

W drugim terminalu sprawdźcie `/health`, potem zatrzymajcie kontener `Ctrl+C`.

```bash
python scripts/check_phase3.py
git status --short
```

| Problem | Naprawa |
|---|---|
| 503 na health | `dvc repro`; sprawdźcie `models/churn_model.pkl` i bieżący katalog. |
| 422 dla poprawnego JSON | Sprawdźcie wymagane pola, typy i zakresy Pydantic. |
| Inna liczba cech | Porównajcie API, `params.yaml`, `src/data/preprocess.py`; testy muszą odzwierciedlać kontrakt. |
| Docker bez dostępu do modelu | Uruchomcie pipeline przed buildem; nie dodawajcie modelu do Git. |

API jest lokalnym demo bez auth; nie wystawiajcie go do Internetu.