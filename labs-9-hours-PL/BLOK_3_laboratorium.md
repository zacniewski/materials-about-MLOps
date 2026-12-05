# Blok 3 — laboratorium (180 min)

## Cel

Dokończyć typowy przepływ MLOps: **monitoring zmian danych → kontrola quality gate → automatyczne testy przy zmianie kodu**. Minimum to PSI/KS, odtwarzalny lokalny CI i wiedza, co oznacza alert. Dashboard Prometheus/Grafana z pełnego Lab 5 jest poza zakresem.

Pracujcie w kopii startera z bloków 1–2, w VM Ubuntu 24.04 z aktywnym venv. Przed blokiem musi istnieć model i podział train/test (`dvc repro`).

## Checklista 180 min

| Minuty | Zadanie | Komenda / jak użyć | Oczekiwany wynik |
|---:|---|---|---|
| 0–10 | Sprawdźcie baseline i repo. | `pwd`; `git status --short`; `dvc repro` | Pipeline przechodzi i jest dostępne `data/processed/train.parquet`. |
| 10–20 | Skopiujcie gotowy monitor i workflow CI. | `COURSE_REPO=~/mlops/materials-about-MLOps`; `cp -r "$COURSE_REPO/labs-9-hours-PL/starter-kit/dodatki/blok_3/." .` | Są `src/monitoring/drift.py`, `scripts/simulate_drift.py`, `scripts/check_drift.py`, testy, `.github/workflows/ci.yml` i `scripts/ci_local.sh`. |
| 20–35 | Sprawdźcie brak zmiany. | `python scripts/simulate_drift.py --severity none`; `python -m scripts.check_drift --current reports/drift/current_none.parquet --report reports/drift/none.json` | Gate = PASS; JSON zawiera liczebność próbek, PSI, KS i listę cech. |
| 35–55 | Wygenerujcie poważny dryf i zobaczcie gate. | `python scripts/simulate_drift.py --severity severe`; komenda z ściągawki uruchamia check i sprawdza kod wyjścia 1 | Gate celowo kończy się FAIL (kod 1); raport wskazuje `overall_drift: true`. To oczekiwany wynik demonstracji, nie awaria. |
| 55–70 | Zinterpretujcie miary. | Otwórzcie `reports/drift/severe.json`; porównajcie `psi`, `ks_pvalue`, `severity` dla cech | PSI mierzy wielkość zmiany; KS porównuje rozkłady. Gate blokuje dopiero PSI ≥ 0,2; samo małe p-value nie wystarcza. |
| 70–85 | Przetestujcie granice i deterministyczność. | `python scripts/simulate_drift.py --severity mild`; `pytest tests/monitoring -q` | Symulacja nie nadpisuje danych referencyjnych, wynik jest powtarzalny, testy wykrywają brakujące/niepoprawne próbki. |
| 85–90 | Zapiszcie jeden wniosek o dryfie. | Dopiszcie do notatek, co zrobić po alercie (sprawdzić dane, etykiety, jakość modelu; nie trenować automatycznie bez kontroli). | Wniosek opiera się na raporcie, nie tylko na kolorze alertu. |
| 90–100 | Obejrzyjcie workflow CI. | Otwórzcie `.github/workflows/ci.yml`; wskażcie trigger, kroki, job i warunek zaliczenia | Workflow uruchamia lint, generowanie danych, `dvc repro`, testy i kontrolę dryfu. |
| 100–125 | Uruchomcie lokalny odpowiednik całej kontroli. | `bash scripts/ci_local.sh` | `ruff`, DVC, testy i kontrola na niezmienionych danych kończą się sukcesem; na końcu `CI checks passed.` |
| 125–140 | Sprawdźcie zachowanie po błędzie. | Wskażcie, które polecenie ma kod niezerowy dla severe, i omówcie, kiedy zdalne CI mogłoby się uruchomić; nie zmieniajcie progu tylko po to, by uzyskać zielony wynik | Zespół potrafi odróżnić celowy FAIL dryfu od błędu testów/builda. |
| 140–155 | Omówcie hipotetyczne uruchomienie workflow. | Wskażcie, co stałoby się po opublikowaniu workflow i zmian na GitHubie oraz gdzie pojawiłby się wynik; niczego nie wysyłajcie do zdalnego repozytorium | Zespół rozumie rolę zakładki **Actions**; workflow sprawdzacie lokalnie. |
| 155–175 | Przygotujcie prezentację projektu. | Wypełnijcie [`SZABLON_PREZENTACJI.md`](../project-9-hours/faza_3/SZABLON_PREZENTACJI.md) na 3–5 min | Problem, dane, pipeline, wynik API, dryf, CI i ograniczenia są opisane. |
| 175–180 | Zróbcie końcową kontrolę. | `git status --short`; zatrzymajcie ewentualny Uvicorn/Docker; `python -m scripts.check_drift --help` | Kod i podsumowanie są zapisane; nie commitujecie danych, modeli, logów ani sekretów. |

## Kryteria wyjścia — minimum

- [ ] Raport `none` przechodzi, a raport `severe` pokazuje `overall_drift: true` i celowo zwraca kod 1.
- [ ] Testy monitoringu przechodzą; zespół umie wyjaśnić PSI, KS i przyjęty próg.
- [ ] `bash scripts/ci_local.sh` kończy się komunikatem `CI checks passed.`
- [ ] Workflow jest w lokalnej kopii repo jako kod; zespół umie opisać, co uruchomiłoby się w GitHub Actions.
- [ ] Zespół ma krótkie, uczciwe podsumowanie ograniczeń rozwiązania.

## Gdy coś nie działa

- **Dryf none ma FAIL:** sprawdźcie, czy `train.parquet` i `test.parquet` pochodzą z tego samego `dvc repro`, a nie z różnych wersji; wynik raportu pokaże cechę powodującą gate.
- **Severe nie zwraca kodu 1:** najpierw sprawdźcie, czy `reports/drift/current_severe.parquet` został wygenerowany z właściwym `--severity severe` oraz czy `check_drift.py` porównuje go z train.
- **`scipy` lub `ruff` nie znaleziono:** aktywujcie kursowy venv i zainstalujcie `requirements.txt`.
- **Nie można sprawdzić GitHub Actions zdalnie:** zweryfikujcie lokalnie, czy workflow leży w `.github/workflows/ci.yml`; w tym bloku wystarczy lokalny CI, a zdalne uruchomienie omawiamy.
- **Pipeline CI nie ma `check_phase1.py`:** w kopii laboratoryjnej skrypt może być nieobecny; lokalny i zdalny CI pomijają tę kontrolę warunkowo. W projekcie po fazie 1 powinna być obecna.

## Materiały szczegółowe

Pełne ćwiczenia to [`lab_05_monitoring_dryft.md`](lab_05_monitoring_dryft.md) i [`lab_07_cicd_github_actions.md`](lab_07_cicd_github_actions.md). Dashboard Grafana/Prometheus i zaawansowane deploy workflow są dodatkiem, nie minimum bloku 3.