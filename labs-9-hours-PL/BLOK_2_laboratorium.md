# Blok 2 — laboratorium (180 min)

## Cel

Przejść typowy przepływ: **walidacja danych → bramka w DVC → API modelu → testy i lokalny smoke test**. Nie przepisujcie gotowego kodu; skopiujcie rozszerzenie z `starter-kit/dodatki/blok_2/`, uruchomcie je i sprawdźcie wynik.

**Przed blokiem:** kopia laboratoryjna z bloku 1 powinna mieć dane i model (`dvc repro`). Pracujcie z katalogu `~/mlops/mlops-project`, w VM Ubuntu 24.04 i aktywnym venv. W projekcie zespołu użyjcie osobnej kopii.

## Checklista 180 min

| Minuty | Zadanie | Komenda / jak użyć | Oczekiwany wynik |
|---:|---|---|---|
| 0–10 | Sprawdźcie repo i odtwórzcie baseline. | `pwd`; `git status --short`; `dvc repro` | Jesteście w kopii startera; pipeline kończy się powodzeniem. |
| 10–25 | Przeczytajcie reguły walidacji i raport. | `pytest tests/data -q`; `python -m scripts.validate_data --input data/processed/train.parquet --report reports/validation.json` | Testy przechodzą; raport wymienia reguły, wynik `passed` jest prawdziwy. |
| 25–40 | Zobaczcie przypadek negatywny bez zmiany danych w repo. | `pytest tests/data/test_validation.py -q` i odczytajcie test `test_invalid_age_fails_report` | Test potwierdza, że wiek 91 nie przechodzi bramki; surowe dane nie zostały zmienione. |
| 40–60 | Podłączcie walidację przed treningiem jako bramkę DVC. | W starterze scalcie sekcję `validate` z `dvc_lab03_validate.yaml` pod `stages:` w `dvc.yaml`, a następnie dodajcie `reports/validation.json` do `deps` etapu `train`; uruchomcie `dvc repro` i `dvc dag` | `validate` poprzedza `train`; jeśli walidacja się nie powiedzie, pipeline nie rozpoczyna treningu. W repo projektu użyjcie już rozszerzonego `dvc.yaml` fazy 1. |
| 60–75 | Obejrzyjcie offline Feature Store. | Uruchomcie przykład z `starter-kit/mlops-project/README.md` (sekcja Lab 3) z katalogu repo | Pojawia się tabela cech, w tym `income_per_age`, dla wybranych ID. Zapiszcie, że definicja cechy musi być wspólna dla treningu i predykcji. |
| 75–80 | Zapiszcie punkt kontrolny i przygotujcie API. | `git status --short`; upewnijcie się, że `models/churn_model.pkl` istnieje | Baseline i walidacja są gotowe; model nie jest dodawany bezpośrednio do Gita. |
| 80–90 | Skopiujcie gotowe rozszerzenie API do kopii roboczej. | `cp -r "$COURSE_REPO/labs-9-hours-PL/starter-kit/dodatki/blok_2/." .` (najpierw ustawcie `COURSE_REPO=~/mlops/materials-about-MLOps`) | Powstają `src/serving/api.py`, `tests/api/test_api.py`, `Dockerfile` i `.dockerignore`. |
| 90–105 | Uruchomcie testy kontraktu API. | `pytest tests/api -q` | 5 testów przechodzi: health/predykcja, batch/metryki, błędne żądanie (wiek poniżej i powyżej zakresu) oraz odpowiedź 503 bez modelu. |
| 105–120 | Uruchomcie serwer w terminalu A. | `uvicorn src.serving.api:app --host 127.0.0.1 --port 8000` | Uvicorn nasłuchuje lokalnie; nie zamykajcie tego terminala. |
| 120–140 | Wyślijcie żądanie z terminala B i sprawdźcie endpointy. | Polecenia z [`BLOK_2_SCIAGA.md`](BLOK_2_SCIAGA.md), sekcja „Smoke test” | `/health` odpowiada 200, `/predict` zwraca prawdopodobieństwo 0–1, `/metrics` pokazuje licznik. Błędne dane dostają HTTP 422. |
| 140–155 | Opcjonalnie zbudujcie kontener. | `docker build -t churn-api .`; uruchomcie z mapowaniem `127.0.0.1:8000:8000` — szczegóły w ściągawce | Obraz startuje, `/health` zwraca 200. Pomijajcie, jeśli Docker nie jest gotowy lub zabraknie czasu. |
| 155–175 | Zapiszcie wynik i sprawdźcie Git. | `git status --short`; zapiszcie API, port i testy w README/kartce projektu; `git add` tylko kod i konfigurację | Repo zawiera kod i testy, nie dane/model/sekrety; wiadomo, jak uruchomić serwis lokalnie. |
| 175–180 | Zatrzymajcie serwer i oceńcie kryteria wyjścia. | `Ctrl+C` w terminalu A | Proces Uvicorn jest zatrzymany. |

## Kryteria wyjścia — minimum

- [ ] `dvc repro` i walidacja danych kończą się powodzeniem; zespół umie opisać, co zatrzymuje etap `validate`.
- [ ] Testy `pytest tests/api -q` przechodzą.
- [ ] `/health`, `/predict` i `/metrics` zostały sprawdzone lokalnie; błędne żądanie jest odrzucone.
- [ ] API słucha na `127.0.0.1`; kontener jest dodatkiem, nie warunkiem ukończenia.

## Typowe potknięcia

- **`/health` = 503:** pipeline nie utworzył `models/churn_model.pkl`, albo serwer wystartował z innego katalogu; zatrzymaj go, sprawdź `pwd`, uruchom `dvc repro` i ponów.
- **`pytest` nie znajduje modułu:** uruchom polecenia z katalogu głównego projektu, aktywuj venv i sprawdź `PYTHONPATH` tylko jeśli instrukcja lokalnej instalacji wymaga tego.
- **Port 8000 zajęty:** zatrzymaj stary Uvicorn (`Ctrl+C`) albo wybierz 8001 i zmień adres curl.
- **API i trening mają różne kolumny:** ten dodatek jest przykładem dla churnu; własne dane wymagają dopasowania schematu żądania i listy cech do `params.yaml`.

## Materiały szczegółowe

Pełny opis idei znajduje się w [`lab_03_walidacja_danych.md`](lab_03_walidacja_danych.md) i [`lab_04_rest_api_serwowanie.md`](lab_04_rest_api_serwowanie.md); na spotkaniu trzymajcie się krótszego harmonogramu powyżej.