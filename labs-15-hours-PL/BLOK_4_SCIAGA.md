# Blok 4 — ściągawka laboratorium

Plan: [`BLOK_4_laboratorium.md`](BLOK_4_laboratorium.md). Komendy wykonujcie z katalogu głównego projektu.

## Symulacja driftu

```bash
COURSE_REPO=~/mlops/materials-about-MLOps
cp -r "$COURSE_REPO/labs-15-hours-PL/starter-kit/dodatki/blok_4/." .
python scripts/simulate_drift.py --severity none
python -m scripts.check_drift --current reports/drift/current_none.parquet --report reports/drift/none.json
python scripts/simulate_drift.py --severity mild
python -m scripts.check_drift --current reports/drift/current_mild.parquet --report reports/drift/mild.json
python scripts/simulate_drift.py --severity severe
python -m scripts.check_drift --current reports/drift/current_severe.parquet --report reports/drift/severe.json
```

`none` powinno przejść. `mild` także może przekroczyć próg i zwrócić kod `1`; `severe` celowo alarmuje. W obu przypadkach checker zapisuje JSON — sprawdźcie raport i nie traktujcie sygnału jako crash ani automatycznego polecenia retrainingu.

## API i dashboard lokalny

```bash
docker compose config
docker compose up --build -d
docker compose ps
curl -fsS http://127.0.0.1:8000/health
curl -fsS -X POST http://127.0.0.1:8000/predict \
  -H 'Content-Type: application/json' \
  -d '{"customer_id":1,"age":42,"income":60000,"tenure_months":36,"num_products":2,"has_credit_card":1,"is_active":1,"balance":12000,"num_transactions_30d":18}'
```

- Prometheus: `http://127.0.0.1:9090/targets`; query `prediction_requests_total`.
- Grafana: `http://127.0.0.1:3000`, login `admin`, hasło demonstracyjne `student-demo-only`.
- Źródło Grafana (URL kontenera): `http://prometheus:9090`.
- Zamknięcie: `docker compose down`.

Porty Compose są przypięte do `127.0.0.1`. Hasło jest tylko do jednorazowego lokalnego demo — nigdy nie używajcie go w prawdziwej usłudze.

## Jak podjąć decyzję

Dryf jest sygnałem do diagnozy. Najpierw potwierdźcie schemat, zakresy, braki i źródło danych; następnie sprawdźcie etykiety oraz metrykę jakości, jeśli są dostępne. Retraining rozważajcie tylko z walidacją kandydata, zgodą właściciela modelu i planem rollbacku; nie uruchamiajcie treningu automatycznie po samym PSI/KS.

| Objaw | Co sprawdzić |
|---|---|
| `none` zwraca kod 1 | Spójny baseline i wyjściowy plik `reports/drift/current_none.parquet`. |
| Target Prometheus DOWN | `docker compose logs api prometheus`, nazwę usługi `api`, ścieżkę `/metrics`. |
| Dashboard pusty | Wyślijcie kilka predykcji, sprawdźcie target UP i nazwę metryki w API. |
| Grafana odrzuca hasło | Użyjcie danych demonstracyjnych z Compose; nie umieszczajcie produkcyjnych sekretów w repo. |
| Docker niedostępny | Pokażcie raporty JSON i `curl http://127.0.0.1:8000/metrics` z API uruchomionego przez Uvicorn. |