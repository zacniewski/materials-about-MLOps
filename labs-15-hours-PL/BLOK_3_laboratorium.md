# Blok 3 — laboratorium (180 min)

## Cel

Udostępnić wytrenowany model przez REST API, przetestować kontrakt wejścia i uruchomić identyczną usługę w lokalnym kontenerze. API jest przykładem edukacyjnym bez uwierzytelniania; działa wyłącznie na lokalnym interfejsie hosta.

## Checklista 180 min

| Minuty | Zadanie | Komenda / jak użyć | Oczekiwany wynik |
|---:|---|---|---|
| 0–10 | Sprawdźcie, czy projekt ma świeży model. | `pwd`; `dvc repro`; `test -f models/churn_model.pkl && echo model-ready` | Baseline działa i artefakt modelu jest lokalnie dostępny. |
| 10–20 | Skopiujcie gotowy kod API. | `COURSE_REPO=~/mlops/materials-about-MLOps`; `cp -r "$COURSE_REPO/labs-15-hours-PL/starter-kit/dodatki/blok_3/." .` | Są `src/serving/api.py`, `tests/api/test_api.py`, `Dockerfile` i `.dockerignore`. |
| 20–35 | Uruchomcie testy kontraktu. | `pytest tests/api -q` | Testy sprawdzają health, predykcję, batch, metryki, walidację 422 i brak modelu 503. |
| 35–55 | Przeczytajcie implementację i śledźcie mapowanie cech. | Porównajcie `src/serving/api.py`, `params.yaml` i `src/data/preprocess.py` | Cechy wejściowe i kolejność odpowiadają temu, czego oczekuje model; pochodne są liczone tak samo. |
| 55–65 | Uruchomcie serwer w terminalu A. | `uvicorn src.serving.api:app --host 127.0.0.1 --port 8000` | Serwer działa tylko na loopback; terminal A pozostaje otwarty. |
| 65–90 | Sprawdźcie health i pojedynczą predykcję. | Użyjcie poleceń z [`BLOK_3_SCIAGA.md`](BLOK_3_SCIAGA.md), terminal B | `/health` HTTP 200; predykcja zwraca prawdopodobieństwo 0–1 i klasę 0/1. |
| 90–105 | Przetestujcie błąd kontraktu. | Wyślijcie rekord z wiekiem `10`, potem sprawdźcie `/predict/batch` | Nieprawidłowy wiek daje HTTP 422; poprawny batch zwraca listę predykcji. |
| 105–120 | Odczytajcie `/metrics` i połączcie go z API. | `curl -sS http://127.0.0.1:8000/metrics` | Po żądaniach wzrasta `prediction_requests_total`; metryka nie zawiera payloadów klientów. |
| 120–130 | Zatrzymajcie serwer i przygotujcie Docker build. | `Ctrl+C`; przejrzyjcie `.dockerignore` i `Dockerfile` | Do obrazu nie trafiają `.git`, dane, `mlruns` ani cache DVC; model jest wymaganym lokalnym artefaktem. |
| 130–155 | Zbudujcie i uruchomcie kontener. | `docker build -t churn-api .`; `docker run --rm --name churn-api -p 127.0.0.1:8000:8000 churn-api` | Obraz buduje się; wewnątrz Uvicorn słucha na `0.0.0.0`, ale host publikuje port tylko na `127.0.0.1`. |
| 155–170 | Powtórzcie smoke test przez port hosta. | W drugim terminalu: `curl -i http://127.0.0.1:8000/health`; wyślijcie poprawny i niepoprawny JSON | Health 200, błędne dane 422; zachowanie jest zgodne z uruchomieniem bez kontenera. |
| 170–180 | Zatrzymajcie kontener i zapiszcie instrukcję. | `Ctrl+C`; `git status --short`; uzupełnijcie README | Procesy są zatrzymane; README opisuje endpointy i ostrzega, że demo nie ma auth. |

## Kryteria wyjścia

- [ ] `pytest tests/api -q` przechodzi.
- [ ] `/health`, `/predict`, `/predict/batch` i `/metrics` sprawdzono lokalnie; niepoprawny request jest odrzucony.
- [ ] API działa z lokalnym modelem przez Uvicorn oraz — jeśli obrazy są dostępne — w Dockerze.
- [ ] Port hosta jest związany z `127.0.0.1`; żaden model ani dane nie zostały dodane do Gita.

## Typowe błędy

- **Health 503:** wykonajcie `dvc repro`, sprawdźcie model i uruchomcie API z katalogu repo.
- **HTTP 422:** sprawdźcie nazwy, typy i zakres pól w ściągawce; 422 dla danych błędnych jest poprawnym zachowaniem.
- **Docker nie znajduje modelu:** wykonajcie `dvc repro` przed budową obrazu; potwierdźcie, że `models/` nie jest wykluczone przez `.dockerignore`.
- **Port zajęty:** zatrzymajcie poprzedni proces albo użyjcie `8001:8000` i zmieńcie adres klienta.

Pełny opis Lab 4: [`lab_04_rest_api_serwowanie.md`](lab_04_rest_api_serwowanie.md).