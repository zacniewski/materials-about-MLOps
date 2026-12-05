# Blok 2 — projekt (180 min)

> **Powiązane laboratoria:** [Lab 3 — walidacja danych](../../labs-9-hours-PL/lab_03_walidacja_danych.md) i [Lab 4 — REST API i serwowanie](../../labs-9-hours-PL/lab_04_rest_api_serwowanie.md) — pełne opisy tematów laboratoryjnych; zadania projektowe wykonujcie według tego pliku.

## Cel

Rozszerzyć baseline zespołu o **jawną walidację danych i lokalne API**, nie rozpoczynając jeszcze monitoringu ani automatycznego wdrażania. Projekt jest kontynuacją repozytorium z fazy 1, nie nową kopią.

Pracujcie w `~/mlops/projekt-ZESPOL`, w tej samej VM i venv. Właściciel repo wykonuje komendy, osoba od jakości sprawdza wyniki, notujący aktualizuje README i kartę projektu. Dla ścieżki A demo churn powinno przejść bez zmian kodu; przy własnym schemacie dopasujcie API ostrożnie albo pokażcie demo na modelu churn i opiszcie adaptację jako zadanie.

## Checklista na 3 godziny

| Minuty | Zadanie | Komenda / jak użyć | Oczekiwany wynik |
|---:|---|---|---|
| 0–10 | Sprawdźcie punkt startowy. | `pwd`; `git status --short`; `dvc repro` | Baseline fazy 1 odtwarza model, walidację i ewaluację. |
| 10–30 | Przeczytajcie raport jakości danych i bramkę. | `cat reports/validation.json`; `cat reports/evaluation_metrics.json`; `python scripts/check_phase1.py` | Walidacja `passed: true`; quality gate fazy 1 = PASS. |
| 30–45 | Uruchomcie testy danych i modelu. | `pytest tests/data tests/model -q` | Testy przechodzą; zespół wskazuje, które reguły zatrzymują błędne dane. |
| 45–60 | Skopiujcie dodatek API do repo projektu. | `COURSE_REPO=~/mlops/materials-about-MLOps`; `cp -r "$COURSE_REPO/labs-9-hours-PL/starter-kit/dodatki/blok_2/." .` | W repo są `src/serving/api.py`, `tests/api/test_api.py`, `Dockerfile`, `.dockerignore`. |
| 60–80 | Przejrzyjcie mapowanie pól i sprawdźcie testy. | Otwórzcie `src/serving/api.py`, porównajcie kolejność cech z `params.yaml`; `pytest tests/api -q` | Wszystkie testy API przechodzą; pochodne cechy API zgodne są z `preprocess.py`. |
| 80–100 | Uruchomcie serwer i health check. | `uvicorn src.serving.api:app --host 127.0.0.1 --port 8000` (terminal A), w B `curl -i http://127.0.0.1:8000/health` | HTTP 200 i `model_loaded: true`. |
| 100–120 | Sprawdźcie predykcję i walidację żądania. | Użyjcie przykładów z [`BLOK_2_SCIAGA_projekt.md`](BLOK_2_SCIAGA_projekt.md) | Predykcja ma zakres 0–1, nieprawidłowy wiek daje 422. |
| 120–135 | Sprawdźcie batch i metryki Prometheus. | `curl` do `/predict/batch`, potem `curl http://127.0.0.1:8000/metrics` | Batch zwraca rekordy, licznik predykcji wzrasta. |
| 135–150 | Uruchomcie kontrolę kompletności fazy 2. | Skopiujcie `check_phase2.py` z katalogu źródłowego opisanym pod tabelą; `python scripts/check_phase2.py` | `FAZA 2: PASS`. |
| 150–165 | Opcjonalny Docker, tylko jeśli macie działający Docker. | `docker build -t churn-api .`; uruchomcie z `-p 127.0.0.1:8000:8000` | `/health` działa również w kontenerze. Pomijajcie bez wpływu na minimum. |
| 165–175 | Opiszcie uruchomienie i ograniczenia. | Aktualizujcie README zespołu: zależności, komenda startu, port, przykładowe JSON, brak auth | Nowy członek zespołu wie, jak uruchomić testy i lokalne API. |
| 175–180 | Zatrzymajcie serwer i sprawdźcie Git. | `Ctrl+C`; `git status --short` | Serwer zatrzymany; do Gita nie trafiły dane, model, `mlflow.db` ani sekrety. |

### Krok 1 — pliki dodatku i kontrolera

```bash
COURSE_REPO=~/mlops/materials-about-MLOps
cp -r "$COURSE_REPO/labs-9-hours-PL/starter-kit/dodatki/blok_2/." .
cp "$COURSE_REPO/project-9-hours/faza_2/scripts/check_phase2.py" scripts/
pytest tests/api -q
python scripts/check_phase2.py
```

Uruchomcie kontroler po testach, ale dopiero po upewnieniu się, że `reports/validation.json` i `reports/evaluation_metrics.json` są świeże po `dvc repro`.

## Kryteria gotowości

- [ ] DVC i testy fazy 1 nadal przechodzą.
- [ ] Testy API przechodzą, a `/health`, `/predict`, `/predict/batch`, `/metrics` zostały sprawdzone.
- [ ] README opisuje endpointy i fakt, że API nie ma uwierzytelniania i jest lokalne.
- [ ] `python scripts/check_phase2.py` daje PASS; konteneryzacja jest opcjonalna.

## Gdy coś nie działa

- `health` 503: model nie istnieje albo nie dało się go załadować; sprawdźcie model z `dvc repro`, ścieżkę i terminal Uvicorna.
- API odrzuca poprawne dane: kolejność/nazwy cech muszą odpowiadać `params.yaml`; pochodne `income_per_age`, `balance_per_product` i `is_long_tenure` muszą być liczone identycznie jak w preprocessingu.
- `check_phase2.py` zgłasza brak raportu: najpierw `dvc repro`; nie twórzcie ręcznie pustych raportów.
- Port 8000 zajęty: zatrzymajcie poprzedni proces lub użyjcie 8001 i zmieńcie komendy testowe.

## Przed blokiem 3

- [ ] Zacommitujcie kod API i testy po sprawdzeniu `git status`; nie commitujcie modelu ani danych.
- [ ] Każdy członek zespołu odtworzył `dvc repro` i testy, a przynajmniej właściciel repo pokazał działający smoke test.
- [ ] Zanotujcie baseline API, zakres cech i ograniczenia. Monitoring w bloku 3 porówna późniejsze dane z treningowymi.