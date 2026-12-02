# Blok 4 — laboratorium (180 min)

## Cel

Rozpoznać różnicę między błędem jakości danych, dryfem rozkładu i spadkiem jakości modelu; skonfigurować lokalne scrape metryk API przez Prometheus/Grafana; zapisać ostrożną decyzję o retrainingu. Progi PSI/KS w ćwiczeniu są przykładowe, a nie uniwersalne.

## Checklista 180 min

| Minuty | Zadanie | Komenda / jak użyć | Oczekiwany wynik |
|---:|---|---|---|
| 0–10 | Odtwórzcie model i potwierdźcie punkt odniesienia. | `dvc repro`; sprawdźcie `data/processed/train.parquet` i `models/churn_model.pkl` | Baseline train/test pochodzi z bieżącego DVC pipeline'u. |
| 10–20 | Skopiujcie dodatek monitoringu. | `COURSE_REPO=~/mlops/materials-about-MLOps`; `cp -r "$COURSE_REPO/labs-15-hours-PL/starter-kit/dodatki/blok_4/." .` | Są PSI/KS, symulator, checker, `docker-compose.yml` i `monitoring/prometheus.yml`. |
| 20–35 | Sprawdźcie próbkę bez zmiany rozkładu. | `python scripts/simulate_drift.py --severity none`; `python -m scripts.check_drift --current reports/drift/current_none.parquet --report reports/drift/none.json` | Gate kończy się powodzeniem; JSON zawiera porównane cechy, PSI/KS i liczebności. |
| 35–50 | Zobaczcie zmianę łagodną. | `python scripts/simulate_drift.py --severity mild`; potem checker na `current_mild.parquet` z raportem `mild.json` | Mild może przekroczyć próg i zwrócić kod 1 — raport nadal się zapisuje; wyjaśnijcie, dlaczego sam alarm nie uzasadnia retrainingu. |
| 50–70 | Sprawdźcie scenariusz severe. | `python scripts/simulate_drift.py --severity severe`; uruchomcie checker i zaakceptujcie oczekiwany kod wyjścia `1` | Raport `severe.json` ma `overall_drift: true`; to celowy FAIL bramki, nie uszkodzenie pipeline'u. |
| 70–85 | Przetłumaczcie raport na działanie. | Porównajcie `psi`, `ks_pvalue`, `severity` w JSON; wypełnijcie notatkę „sprawdź dane → sprawdź etykiety/jakość → decyzja” | Uzasadniona rekomendacja; nie włączacie automatycznego retrainingu na sam dryf. |
| 85–100 | Sprawdźcie API i wymagania stacku. | `test -f Dockerfile`; `test -f models/churn_model.pkl`; `docker compose config` | Compose poprawnie parsuje usługi `api`, `prometheus`, `grafana`. |
| 100–115 | Uruchomcie stack. | `docker compose up --build -d`; `docker compose ps` | Trzy usługi działają; porty hosta dostępne tylko na `127.0.0.1`. |
| 115–135 | Wygenerujcie requesty i sprawdźcie Prometheus. | Wysyłajcie przykładowy POST z ściągi; otwórzcie `http://127.0.0.1:9090/targets` | Target `churn-api` ma stan `UP`, licznik requestów rośnie. |
| 135–155 | Dodajcie źródło danych i prosty panel Grafana. | Otwórzcie `http://127.0.0.1:3000`, login `admin`, hasło z Compose; źródło Prometheus: `http://prometheus:9090`; zapytanie `prediction_requests_total` | Panel pokazuje licznik requestów; Grafana i Prometheus nie są wystawione do sieci. |
| 155–170 | Przygotujcie decyzję retrainingu z warunkami akceptacji. | Zapiszcie warunek: potwierdzone problemy danych/metryki + dostępne etykiety + test jakości kandydata + rollback | Runbook odróżnia alarm od zgody na trening/wdrożenie; jest właściciel decyzji. |
| 170–180 | Zatrzymajcie stack i zachowajcie dowody. | `docker compose down`; sprawdźcie `git status --short` | Usługi są zatrzymane; nie commitujecie danych, modeli ani volume/cache. |

## Kryteria wyjścia

- [ ] `none` przechodzi, `severe` daje raport `overall_drift: true` i oczekiwany kod 1.
- [ ] Zespół potrafi wytłumaczyć ograniczenia PSI/KS i nie utożsamia dryfu z automatyczną potrzebą retrainingu.
- [ ] Endpoint `/metrics` i — gdy Docker/obrazy są dostępne — Prometheus target zostały sprawdzone.
- [ ] Runbook wskazuje właściciela, działania diagnostyczne, kryteria ponownego treningu i rollback.

## Jeśli coś nie działa

- **`none` nie przechodzi:** upewnijcie się, że train/test i symulacja pochodzą z tego samego `dvc repro`.
- **Prometheus target DOWN:** `docker compose logs api prometheus`; target w `monitoring/prometheus.yml` musi być `api:8000`.
- **Grafana nie może pobrać danych:** źródło danych w kontenerze używa `http://prometheus:9090`, nie `127.0.0.1`.
- **Docker nie pobiera obrazów:** zakończcie część kontenerową i pokażcie lokalny raport dryfu oraz `/metrics`; zgłoście problem z siecią.

Szczegóły idei monitoringu: [`lab_05_monitoring_dryft.md`](lab_05_monitoring_dryft.md).