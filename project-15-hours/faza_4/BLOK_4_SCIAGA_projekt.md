# Blok 4 — ściągawka projektu

Plan fazy: [`BLOK_4_projekt.md`](BLOK_4_projekt.md). Wszystkie kroki wykonujcie z `~/mlops/projekt-ZESPOL`.

## Instalacja monitoringu i testy

```bash
COURSE_REPO=~/mlops/materials-about-MLOps
cp -r "$COURSE_REPO/labs-15-hours-PL/starter-kit/dodatki/blok_4/." .
cp "$COURSE_REPO/project-15-hours/faza_4/scripts/check_phase4.py" scripts/
pytest tests/monitoring -q
```

## Raporty dryfu

```bash
python scripts/simulate_drift.py --severity none
python -m scripts.check_drift --current reports/drift/current_none.parquet --report reports/drift/none.json
python scripts/simulate_drift.py --severity severe
python -m scripts.check_drift --current reports/drift/current_severe.parquet --report reports/drift/severe.json
```

Ostatnia komenda powinna zwrócić kod 1 — raport jest jednak zapisywany. Sprawdźcie `overall_drift` w obu plikach. Nie zmieniajcie progu tylko po to, by uzyskać zielony wynik.

## Monitoring API

```bash
docker compose config
docker compose up --build -d
docker compose ps
curl -fsS http://127.0.0.1:8000/health
curl -fsS -X POST http://127.0.0.1:8000/predict \
  -H 'Content-Type: application/json' \
  -d '{"customer_id":1,"age":42,"income":60000,"tenure_months":36,"num_products":2,"has_credit_card":1,"is_active":1,"balance":12000,"num_transactions_30d":18}'
```

Prometheus: `http://127.0.0.1:9090/targets`; query `prediction_requests_total`. Grafana: `http://127.0.0.1:3000`, login `admin`, hasło `student-demo-only`; datasource `http://prometheus:9090`. Zamknijcie usługi: `docker compose down`.

## Runbook i kontrola

Skopiujcie wzór bezpośrednio z repozytorium kursu, uzupełnijcie pola, potem:

```bash
COURSE_REPO=~/mlops/materials-about-MLOps
cp "$COURSE_REPO/project-15-hours/faza_4/RUNBOOK_TEMPLATE.md" RUNBOOK.md
python scripts/check_phase4.py
git status --short
```

`RUNBOOK.md` musi odpowiedzieć: kto jest właścicielem decyzji, co sprawdzić w danych/etykietach, jaki dowód jakości wymaga retrainingu, kto akceptuje kandydata i jak wrócić do poprzedniego modelu.

| Problem | Naprawa |
|---|---|
| Raport none alarmuje | Potwierdźcie zgodność danych treningowych i generatora z tym samym DVC baseline. |
| Severe zwraca 0 | Upewnijcie się, że checker dostał `current_severe.parquet` oraz zapisał właściwy raport. |
| Prometheus target DOWN | `docker compose logs api prometheus`; target ma być `api:8000`. |
| Docker lub obrazy niedostępne | Użyjcie Uvicorna lokalnie, wykonajcie raporty i opiszcie ograniczenie w runbooku. |

Nie commitujcie surowych danych/modelu. Porty API, Prometheus i Grafana są tylko lokalne.