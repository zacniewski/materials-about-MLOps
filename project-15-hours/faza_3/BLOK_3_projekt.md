# Blok 3 — projekt, faza 3 (180 min)

## Cel

Wystawić baseline zespołu przez stabilny kontrakt API, uruchomić testy i przygotować lokalny obraz. Zdecydujcie, które pola są publicznym wejściem API, jakie zakresy są dopuszczalne i co zwracacie przy błędzie; nie dodawajcie danych osobowych do logów.

## Checklista 180 min

| Minuty | Zadanie | Komenda / jak użyć | Oczekiwany wynik |
|---:|---|---|---|
| 0–10 | Sprawdźcie, że pracujecie w repo zespołu i model jest świeży. | `pwd`; `dvc repro`; `git status --short` | Model istnieje; nie pracujecie w repo kursu. |
| 10–25 | Skopiujcie API i testy do repo projektu. | `COURSE_REPO=~/mlops/materials-about-MLOps`; `cp -r "$COURSE_REPO/labs-15-hours-PL/starter-kit/dodatki/blok_3/." .` | API, testy, Dockerfile i `.dockerignore` są w repo. |
| 25–45 | Uruchomcie testy kontraktu. | `pytest tests/api -q` | Testy przechodzą dla health, predykcji, batcha, metryk i błędnego żądania. |
| 45–65 | Zdecydujcie o kontrakcie i porównajcie cechy. | Sprawdźcie Pydantic request/response w `src/serving/api.py`; porównajcie z `params.yaml` i `preprocess.py` | Zapisane są wejścia, zakresy, jednostki i pochodne cechy; nie ma rozjazdu kolejności. |
| 65–80 | Uruchomcie serwer lokalnie. | Terminal A: `uvicorn src.serving.api:app --host 127.0.0.1 --port 8000` | `/health` zwraca `model_loaded: true`. |
| 80–105 | Wykonajcie smoke testy pojedyncze i batch. | Polecenia z [`BLOK_3_SCIAGA_projekt.md`](BLOK_3_SCIAGA_projekt.md) | Predykcja ma zakres 0–1; niepoprawne wejście daje 422; `/metrics` liczy requesty. |
| 105–120 | Zapiszcie źródło modelu i ograniczenia. | Dopiszcie do README, że API ładuje `models/churn_model.pkl` z DVC; jeśli to nie jest champion z fazy 2, opiszcie rozbieżność zamiast zakładać automatyczny eksport z MLflow | Użytkownik wie dokładnie, jaki artefakt serwuje API i do czego nie używać demo. |
| 120–130 | Zatrzymajcie Uvicorn i przeglądnijcie wykluczenia obrazu. | `Ctrl+C`; przejrzyjcie `.dockerignore` | Obraz nie zawiera cache, `mlruns`, surowych danych ani secrets. |
| 130–155 | Zbudujcie kontener, jeśli Docker jest dostępny. | `docker build -t zespol-api .`; `docker run --rm --name zespol-api -p 127.0.0.1:8000:8000 zespol-api` | Lokalny health i predykcja działają z kontenera; brak dostępu z sieci. |
| 155–170 | Uruchomcie testy ponownie i uzupełnijcie README. | `pytest tests/api -q`; podajcie komendę startu, port, JSON przykładowy i ograniczenia | Nowa osoba potrafi uruchomić API bez ustnych wyjaśnień. |
| 170–180 | Zróbcie kontrolę kompletności. | `python scripts/check_phase3.py`; `git status --short`; zatrzymajcie kontener | `FAZA 3: PASS`; w Git są kod i testy, bez modelu/danych. |

## Kryteria gotowości

- [ ] API odtwarza cechy i kolejność modelu, a testy przechodzą.
- [ ] `/health`, `/predict`, `/predict/batch` i `/metrics` zostały przetestowane; niepoprawne żądanie jest odrzucone.
- [ ] README dokumentuje kontrakt, lokalny port, rzeczywiste źródło artefaktu modelu i brak uwierzytelniania.
- [ ] Checker daje PASS; Dockerfile jest gotowy, obraz jest opcjonalny przy problemie z siecią.

## Elastyczne rozszerzenia

- Zdefiniujcie dodatkowe pole biznesowe albo odpowiedź na błąd, ale aktualizujcie testy kontraktu.
- Porównajcie odpowiedź API dla championa i baseline'u; wybór modelu musi pozostać odtwarzalny z MLflow ID.
- Dodanie auth, TLS lub publicznego deploymentu jest poza zakresem; opiszcie je jako wymaganie produkcyjne.