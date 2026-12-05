# Blok 2 — ściągawka laboratorium

Plan czasu jest w [`BLOK_2_laboratorium.md`](BLOK_2_laboratorium.md). Wszystkie komendy uruchamiajcie w katalogu kopii startera z aktywnym venv.

> **Powiązane laboratoria:** [Lab 3 — walidacja danych](lab_03_walidacja_danych.md) i [Lab 4 — REST API i serwowanie](lab_04_rest_api_serwowanie.md) — pełne opisy tematów; kolejność pracy określa plan bloku.

## Szybkie kontrole

```bash
pwd
test -f models/churn_model.pkl && echo "Model jest gotowy"
dvc status
```

Jeśli walidacja ma być osobnym etapem w kopii laboratoryjnej, otwórzcie `dvc_lab03_validate.yaml` i dołączcie jego blok `validate:` w `dvc.yaml` pod `stages:`. Następnie dodajcie `reports/validation.json` do `deps` etapu `train` — inaczej DVC nie wie, że trening musi czekać na wynik walidacji. Nie wklejajcie drugiego nagłówka `stages:`. W kopii projektu faza 1 ta zależność jest już ustawiona.

## Skopiowanie dodatków API

Z katalogu głównego kopii roboczej:

```bash
COURSE_REPO=~/mlops/materials-about-MLOps
cp -r "$COURSE_REPO/labs-9-hours-PL/starter-kit/dodatki/blok_2/." .
pytest tests/api -q
```

Testy tworzą mały model tymczasowy, dlatego nie zmieniają `models/churn_model.pkl`. Do prawdziwego API potrzebny jest model z `dvc repro`.

## Smoke test — terminal A i B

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

Oczekiwane: health HTTP 200; JSON predykcji ma `customer_id`, `churn_probability` z przedziału 0–1 i `churn_prediction` 0/1; w metrykach pojawi się `prediction_requests_total`. Nie porównujcie konkretnej wartości prawdopodobieństwa między różnymi modelami.

Niepoprawne żądanie powinno zwrócić 422:

```bash
curl -i -X POST http://127.0.0.1:8000/predict \
  -H 'Content-Type: application/json' \
  -d '{"customer_id":1,"age":10,"income":60000,"tenure_months":36,"num_products":2,"has_credit_card":1,"is_active":1,"balance":12000,"num_transactions_30d":18}'
```

## Docker — opcjonalnie

Z katalogu projektu, gdzie istnieje model:

```bash
docker build -t churn-api .
docker run --rm --name churn-api -p 127.0.0.1:8000:8000 churn-api
```

W drugim terminalu sprawdźcie `curl -i http://127.0.0.1:8000/health`, a potem zatrzymajcie kontener przez `Ctrl+C`. Kontener nasłuchuje wewnątrz na `0.0.0.0`, ale port hosta jest wystawiony wyłącznie na lokalne loopback `127.0.0.1`.

## Najczęstsze błędy

| Objaw | Naprawa |
|---|---|
| `/health` zwraca 503 | Uruchom `dvc repro`; sprawdź `pwd` i obecność `models/churn_model.pkl`. |
| `Connection refused` | Uvicorn nie działa albo klient używa złego portu; sprawdź terminal A. |
| HTTP 422 | Żądanie nie ma wymaganych pól lub wartość jest poza dozwolonym zakresem; sprawdź JSON i przykład wyżej. |
| `ModuleNotFoundError: fastapi` | Aktywuj kursowy venv i wykonaj `python -m pip install -r requirements.txt`. |
| Docker nie widzi `models/churn_model.pkl` | Upewnij się, że obraz budujesz z katalogu projektu i `.dockerignore` nie wyklucza katalogu `models/`. |

**Bezpieczeństwo:** API jest edukacyjnym demo bez autoryzacji. Nie wystawiajcie portu do sieci ani nie ładujcie do niego nieznanych modeli pickle/joblib.