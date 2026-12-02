# Blok 4 — projekt, faza 4 (180 min)

## Cel

Dodać do repo zespołu monitoring dryfu i metryk API oraz konkretny runbook do podejmowania decyzji. Zespoły mają swobodę wyboru: mogą uruchomić Compose i zbudować panel lub, gdy VM nie ma dostępu do obrazów, oprzeć się na raportach i lokalnym `/metrics`.

## Checklista 180 min

| Minuty | Zadanie | Komenda / jak użyć | Oczekiwany wynik |
|---:|---|---|---|
| 0–10 | Odtwórzcie pipeline i przypomnijcie sobie model/API. | `dvc repro`; `test -f models/churn_model.pkl`; `git status --short` | Są bieżące dane, model i kod API z fazy 3. |
| 10–25 | Skopiujcie kod monitoringu i konfigurację Compose. | `COURSE_REPO=~/mlops/materials-about-MLOps`; `cp -r "$COURSE_REPO/labs-15-hours-PL/starter-kit/dodatki/blok_4/." .` | Są detektor PSI/KS, symulator, checker, testy, Compose i config Prometheus. |
| 25–40 | Uruchomcie testy monitoringu. | `pytest tests/monitoring -q` | Testy podstawowych metryk, danych pustych i brzegowych przechodzą. |
| 40–55 | Uruchomcie scenariusz bez dryfu. | `python scripts/simulate_drift.py --severity none`; `python -m scripts.check_drift --current reports/drift/current_none.parquet --report reports/drift/none.json` | Gate przechodzi i zapisuje JSON `none.json`. |
| 55–70 | Sprawdźcie severe i zinterpretujcie raport. | Uruchomcie severe oraz checker z `--report reports/drift/severe.json`; oczekiwany kod checker'a to `1` | `overall_drift: true`; zidentyfikowane cechy i poziom zmiany są w raporcie. |
| 70–90 | Skonfigurujcie Compose, zależnie od możliwości VM. | `docker compose config`; gdy działa Docker: `docker compose up --build -d` | Config jest poprawny; trzy usługi lokalne uruchamiają się, jeśli obrazy są dostępne. |
| 90–110 | Sprawdźcie metryki API i scrape. | Wyślijcie żądania z ściągi; Prometheus `/targets` na 9090; query `prediction_requests_total` | Target `churn-api` jest UP; request counter rośnie po predykcjach. |
| 110–130 | Zbudujcie własny panel lub zanotujcie wynik PromQL. | Grafana na 3000, URL datasource `http://prometheus:9090`; query `prediction_requests_total` | Panel/wynik pokazuje aktywność usługi, a nie treść żądań. |
| 130–150 | Wypełnijcie runbook. | `cp "$COURSE_REPO/project-15-hours/faza_4/RUNBOOK_TEMPLATE.md" RUNBOOK.md`; ustalcie właściciela, diagnostykę, etykiety, retraining i rollback | Alarm prowadzi do weryfikacji; sam dryf nie uruchamia retrainingu. |
| 150–165 | Przejrzyjcie kryteria decyzji zespołu. | Zdefiniujcie próg eskalacji i warunek akceptacji modelu-kandydata; uwzględnijcie dostępność etykiet | Decyzja o retrainingu opiera się na danych/jakości, a nie na jednym progu PSI. |
| 165–175 | Zatrzymajcie Compose i uruchomcie checker. | `docker compose down` (jeśli uruchomiony); `python scripts/check_phase4.py` | Checker widzi raporty none/severe i runbook. |
| 175–180 | Zapiszcie zmianę i zaplanujcie CI/KFP. | `git status --short`; commit kodu i runbooka po inspekcji | Żaden model, rekord danych ani sekret nie trafia do Git. |

## Kryteria gotowości

- [ ] Raport `none` przechodzi, `severe` pokazuje `overall_drift: true`.
- [ ] Testy monitoringu przechodzą, a zespół objaśnia PSI/KS i ograniczenia progu.
- [ ] `/metrics` sprawdzono; Compose/Grafana uruchomiono albo odnotowano brak Dockera/sieci.
- [ ] `RUNBOOK.md` ma właściciela, działania diagnostyczne, wymaganie etykiet, warunek retrainingu i rollback.
- [ ] `python scripts/check_phase4.py` kończy się PASS.

## Przed blokiem 5

- [ ] Repo ma raporty lokalnie i commit kodu/runbooka; raporty mogą być gitignored, ale mają być odtwarzalne.
- [ ] Przygotujcie remote GitHub, jeśli chcecie zobaczyć workflow Actions; lokalny CI pozostaje podstawą.
- [ ] Zanotujcie jedną ryzykowną zmianę kodu, którą CI powinien wykryć.