# Blok 3 — ściągawka laboratorium

Otwórzcie plan [`BLOK_3_laboratorium.md`](BLOK_3_laboratorium.md) obok terminala. Komendy uruchamiajcie z głównego katalogu repo i z aktywnym venv.

## Kopia dodatku i testy

```bash
COURSE_REPO=~/mlops/materials-about-MLOps
cp -r "$COURSE_REPO/labs-15-hours-PL/starter-kit/dodatki/blok_3/." .
pytest tests/api -q
```

## Smoke test API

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
curl -sS -X POST http://127.0.0.1:8000/predict/batch \
  -H 'Content-Type: application/json' \
  -d '{"records":[{"customer_id":1,"age":42,"income":60000,"tenure_months":36,"num_products":2,"has_credit_card":1,"is_active":1,"balance":12000,"num_transactions_30d":18}]}'
curl -fsS http://127.0.0.1:8000/metrics | awk '/^prediction_requests_total / {print}'
```

Wiek `10` powinien zwrócić `422 Unprocessable Entity`. Wartość predykcji zależy od modelu, więc sprawdzajcie typ i zakres, nie konkretną liczbę.

## Docker

Po zatrzymaniu Uvicorna:

```bash
docker build -t churn-api .
docker run --rm --name churn-api -p 127.0.0.1:8000:8000 churn-api
```

Port hosta jest lokalny; nie zastępujcie `127.0.0.1` przez `0.0.0.0`. Kontener zatrzymuje `Ctrl+C`.

## Diagnostyka

| Objaw | Naprawa |
|---|---|
| Health 503 | `dvc repro`, sprawdź `models/churn_model.pkl`, restartuj serwer po zmianie modelu. |
| `Connection refused` | Uvicorn/kontener nie działa lub użyto innego portu. |
| 422 dla poprawnego przykładu | Sprawdź, czy API nie zmieniło kontraktu oraz czy cały JSON został wysłany. |
| Brak `fastapi` lub `uvicorn` | Aktywuj kursowy venv i zainstaluj `requirements.txt`. |
| Docker build nie pobiera obrazu | Pozostań przy lokalnym Uvicornie i zgłoś problem z siecią; nie zmieniaj wymagań zaliczenia testów API. |

API jest demonstracją bez uwierzytelniania. Nie wysyłajcie rzeczywistych danych osobowych ani nie ładujcie nieznanych plików pickle/joblib.