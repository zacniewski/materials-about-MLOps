# Projekt końcowy: Mały, kompletny system MLOps

## Informacje ogólne
- **Tryb:** ścieżka projektowa realizowana równolegle z laboratoriami
- **Czas:** 3 spotkania po 180 min projektu (równolegle z 3 blokami laboratorium) + krótka praca między spotkaniami
- **Poziom:** średniozaawansowany
- **Wymagania wstępne:** materiały z [`../labs-9-hours-PL`](../labs-9-hours-PL) realizowane w trzech blokach
- **Zespół:** 2–4 osoby, jedna lokalna kopia projektu prowadzona przez właściciela pipeline'u

## Jak pracować z tym materiałem

Ten plik to **przewodnik po całym projekcie**. Szczegółowy harmonogram minutowy, polecenia i oczekiwane wyniki znajdziecie w plikach `faza_N/BLOK_N_projekt.md`, a diagnostykę w ściągawkach `BLOK_N_SCIAGA_projekt.md`. Jeśli coś w tym pliku nie zgadza się z checklistą bloku, **obowiązuje checklista bloku**.

| Spotkanie | Faza | Zakres | Ściągawka | Kontrola kompletności |
|---:|---|---|---|---|
| 1 | [Faza 1](faza_1/BLOK_1_projekt.md) | Karta projektu, dane, baseline DVC, testy, opcjonalnie MLflow. | [`BLOK_1_SCIAGA_projekt.md`](faza_1/BLOK_1_SCIAGA_projekt.md) | `python scripts/check_phase1.py` |
| 2 | [Faza 2](faza_2/BLOK_2_projekt.md) | Walidacja danych, lokalne API FastAPI i testy API; Docker opcjonalnie. | [`BLOK_2_SCIAGA_projekt.md`](faza_2/BLOK_2_SCIAGA_projekt.md) | `python scripts/check_phase2.py` |
| 3 | [Faza 3](faza_3/BLOK_3_projekt.md) | Monitoring dryfu, lokalny CI i prezentacja. | [`BLOK_3_SCIAGA_projekt.md`](faza_3/BLOK_3_SCIAGA_projekt.md) | `python scripts/check_phase3.py` |

Materiały startowe:
- karta projektu: [`faza_1/KARTA_PROJEKTU.md`](faza_1/KARTA_PROJEKTU.md) i [checklista fazy 1](faza_1/CHECKLISTA_faza_1.md),
- kod startowy: [`../labs-9-hours-PL/starter-kit/mlops-project`](../labs-9-hours-PL/starter-kit/mlops-project/README.md) oraz dodatki dla bloków 2 i 3 w [`../labs-9-hours-PL/starter-kit/dodatki`](../labs-9-hours-PL/starter-kit/dodatki/README.md),
- własne dane (ścieżka B): [`faza_1/ADAPTACJA_WLASNYCH_DANYCH.md`](faza_1/ADAPTACJA_WLASNYCH_DANYCH.md),
- prezentacja: [`faza_3/SZABLON_PREZENTACJI.md`](faza_3/SZABLON_PREZENTACJI.md).

> ℹ️ **Bez zdalnego repo na zajęciach:** projekt prowadzicie w lokalnym repozytorium Git (`git add`, `git commit`). Kopię dla zespołu i do oddania przekazujecie jako archiwum lub folder współdzielony — bez danych, modeli, cache DVC i logów. Gdybyśmy używali zdalnego repozytorium, ten sam workflow CI uruchamiałby się automatycznie w GitHub Actions; na zajęciach uruchamiacie go lokalnie przez `bash scripts/ci_local.sh`.

## Cel projektu

Zbudujcie **mały, ale kompletny i odtwarzalny system MLOps**: od danych, przez kontrolowany model i lokalne API, po wykrywanie dryfu i automatyczną kontrolę jakości.

```mermaid
graph LR
    D[Dane<br/>generate_data / własne + DVC] --> V[Walidacja<br/>reports/validation.json]
    V --> T[Trening baseline<br/>dvc repro]
    T -.opcjonalnie.-> E[Eksperymenty<br/>MLflow]
    T --> G[Ewaluacja + quality gate<br/>ROC-AUC ≥ 0,70]
    G --> S[Lokalne API<br/>FastAPI, Docker opcjonalnie]
    S --> M[Monitoring dryfu<br/>PSI / KS]
    CI[Lokalny CI<br/>scripts/ci_local.sh] --> V
    CI --> M
```

**Poza zakresem projektu 9 h:** Kubeflow Pipelines, MLflow Model Registry jako wymóg, dashboardy Prometheus/Grafana, automatyczny retraining i wdrożenia w chmurze. Możecie o nich wspomnieć w prezentacji jako „następne kroki”.

---

## Wybór problemu i danych

Domyślnie pracujecie na **ścieżce A** — syntetycznym zbiorze churnu ze startera (deterministyczne dane, sprawdzone polecenia). **Ścieżkę B** — własne, gotowe dane tabelaryczne z jasną licencją i targetem — wybierzcie tylko wtedy, gdy zbiór jest dostępny od razu; adaptację wykonujecie po bloku 1 zgodnie z [`ADAPTACJA_WLASNYCH_DANYCH.md`](faza_1/ADAPTACJA_WLASNYCH_DANYCH.md).

Ustalenia (problem, użytkownik, decyzja wspierana przez model, metryka, ryzyka) zapisujecie w [`KARTA_PROJEKTU.md`](faza_1/KARTA_PROJEKTU.md) — nie twórzcie osobnej karty.

---

## Wymagania

### Wymagania minimalne (warunek zaliczenia)

To dokładnie te elementy, które sprawdzają kontrolery faz i lokalny CI:

| Faza | Wymaganie | Jak sprawdzić |
|---|---|---|
| 1 | Wypełniona karta projektu; dane wersjonowane DVC; pipeline `preprocess → validate → train → evaluate`; ROC-AUC na teście ≥ 0,70; testy danych i modelu przechodzą. | `dvc repro`; `pytest tests/unit tests/data tests/model -q`; `python scripts/check_phase1.py` → `PASS` |
| 2 | Walidacja danych `passed: true`; API z `/health`, `/predict`, `/predict/batch`, `/metrics`; testy API przechodzą; README opisuje uruchomienie i ograniczenia API. | `pytest tests/api -q`; `curl http://127.0.0.1:8000/health`; `python scripts/check_phase2.py` → `FAZA 2: PASS` |
| 3 | Raport bez dryfu przechodzi; raport `severe` ma `overall_drift: true`; testy monitoringu przechodzą; lokalny CI jest zielony; `PODSUMOWANIE_PROJEKTU.md` jest uzupełnione. | `pytest tests/monitoring -q`; `bash scripts/ci_local.sh` → `CI checks passed.`; `python scripts/check_phase3.py` → `FAZA 3: PASS` |

### Wymagania rozszerzone (wyższa ocena)

- API działa także w kontenerze Docker (`docker build -t churn-api .`, health check w kontenerze).
- Co najmniej dwa–trzy porównane runy MLflow z uzasadnionym wyborem modelu.
- Ścieżka B: pipeline, API i monitoring działają na własnych danych z udokumentowaną adaptacją.
- Świadoma poprawa wskazanego w karcie ryzyka (np. `class_weight="balanced"` lub dobór progu przy niskim F1) z porównaniem metryk.
- Opisana reakcja na alert dryfu (co sprawdzić, kiedy rozważyć retraining, kiedy rollback).

---

## Struktura projektu po fazie 3

```
projekt-ZESPOL/
├── .github/workflows/ci.yml        # faza 3 — workflow (lokalnie: scripts/ci_local.sh)
├── data/                           # dane — śledzone przez DVC, nie przez Git
├── models/                         # model — wyjście DVC, nie trafia do Git
├── reports/
│   ├── metrics/                    # data_stats.json, train_metrics.json
│   ├── validation.json             # faza 1–2 — wynik walidacji
│   ├── evaluation_metrics.json     # faza 1 — quality gate
│   └── drift/                      # faza 3 — raporty dryfu
├── scripts/
│   ├── generate_data.py, validate_data.py, evaluate_model.py, inspect_dataset.py
│   ├── check_drift.py, simulate_drift.py, ci_local.sh
│   └── check_phase1.py, check_phase2.py, check_phase3.py
├── src/
│   ├── data/                       # preprocess.py, validation.py
│   ├── models/                     # train.py, experiment.py
│   ├── serving/api.py              # faza 2
│   └── monitoring/drift.py         # faza 3
├── tests/
│   ├── unit/, data/, model/        # faza 1
│   ├── api/                        # faza 2
│   └── monitoring/                 # faza 3
├── Dockerfile, .dockerignore       # faza 2 (Docker opcjonalnie)
├── dvc.yaml, dvc.lock, params.yaml
├── KARTA_PROJEKTU.md
├── PODSUMOWANIE_PROJEKTU.md        # faza 3
└── README.md
```

---

## Kryteria oceny

| Kryterium | Waga | Co oceniamy |
|---|---|---|
| **Faza 1: dane i baseline** | 30% | Karta projektu, DVC, odtwarzalny `dvc repro`, quality gate, testy danych i modelu. |
| **Faza 2: walidacja i API** | 25% | Reguły walidacji, działające endpointy, walidacja żądań (422), testy API. |
| **Faza 3: dryf i CI** | 25% | Poprawne raporty none/severe, interpretacja PSI/KS, zielony lokalny CI. |
| **Dokumentacja i prezentacja** | 20% | README, `PODSUMOWANIE_PROJEKTU.md`, uczciwe ograniczenia, 3–5 min prezentacja z udziałem całego zespołu. |

Spełnienie wszystkich wymagań minimalnych (trzy kontrolery faz + lokalny CI) to warunek zaliczenia; wymagania rozszerzone i jakość uzasadnień decydują o wyższej ocenie.

---

## Szablon README projektu

Utwórzcie lub uzupełnijcie `README.md` w katalogu projektu:

```markdown
# [Nazwa projektu] – system MLOps

Poniższy badge CI jest przykładem do omówienia; jego aktywne użycie wymaga zdalnego GitHub Actions, którego nie konfigurujemy w tej ścieżce.

[![CI](https://github.com/TWOJ_LOGIN/REPO/actions/workflows/ci.yml/badge.svg)](https://github.com/TWOJ_LOGIN/REPO/actions/workflows/ci.yml)

## Opis projektu

[Problem, użytkownik i decyzja wspierana przez model — skrót z KARTA_PROJEKTU.md]

## Architektura

```mermaid
graph LR
    A[Dane + DVC] --> B[Walidacja]
    B --> C[Trening + quality gate]
    C --> D[FastAPI]
    D --> E[Monitoring dryfu]
```

## Szybki start

### Wymagania
- Python 3.11+ (VM Ubuntu 24.04 z kursowym venv)
- Git + DVC
- Docker (opcjonalnie)

### Instalacja

Rozpakuj archiwum projektu otrzymane od zespołu/prowadzącego lub skopiuj projekt z nośnika/folderu współdzielonego. Poniższe kroki nie pobierają plików z repozytorium zdalnego.

```bash
cd /sciezka/do/rozpakowanego-projektu
source ~/mlops/materials-about-MLOps/.venv/bin/activate   # albo własny venv + pip install -r requirements.txt
python scripts/generate_data.py                           # ścieżka A; w B — lokalny plik danych przekazany osobno
```

### Pipeline i testy

```bash
dvc repro
pytest -q
python scripts/check_phase1.py
```

### API

```bash
uvicorn src.serving.api:app --host 127.0.0.1 --port 8000
curl http://127.0.0.1:8000/health
```

API jest lokalne i nie ma uwierzytelniania.

### Monitoring i CI

```bash
python scripts/simulate_drift.py --severity none
python -m scripts.check_drift --current reports/drift/current_none.parquet --report reports/drift/none.json
bash scripts/ci_local.sh
```

## Wyniki

| Metryka | Wartość |
|---|---|
| ROC-AUC (test) | [wartość] |
| F1 (klasa 1) | [wartość] |
| Dryf severe — cecha z największym PSI | [cecha, PSI] |

## Ograniczenia i następne kroki

[Co nie działa lub jest uproszczone; co zrobilibyście dalej]

## Zespół

[Imiona i nazwiska, role], [rok]
```

---

## Prezentacja projektu

Prezentację przygotowujecie w bloku 3 na podstawie [`SZABLON_PREZENTACJI.md`](faza_3/SZABLON_PREZENTACJI.md) (kopia w repo jako `PODSUMOWANIE_PROJEKTU.md`). Czas: **3–5 minut**, każdy członek zespołu mówi przynajmniej raz. Zamiast długiego demo na żywo pokażcie artefakty: wynik `check_phase3.py`, metryki z `reports/evaluation_metrics.json`, odpowiedź `/predict` oraz raport `reports/drift/severe.json`.

---

## Wskazówki i dobre praktyki

### Reprodukowalność
- Seed i parametry trzymajcie w `params.yaml`; zmieniajcie je tam, nie w kodzie.
- Po każdej zmianie danych lub parametrów uruchamiajcie `dvc repro` i commitujcie `dvc.lock`.
- Raportów nie twórzcie ręcznie — mają być wyjściem pipeline'u.

### Struktura commitów (Conventional Commits)
```bash
git commit -m "feat: add drift check for income feature"
git commit -m "fix: handle missing values in preprocessing"
git commit -m "test: add API validation tests"
git commit -m "docs: update README with API examples"
```

### Debugowanie
```bash
dvc status
dvc dag                     # wizualizacja zależności pipeline'u
pytest -q --tb=long -x      # zatrzymaj się na pierwszym błędzie
git status --short          # czy do Gita nie trafiają dane/modele
```

---

## Typowe problemy i rozwiązania

| Problem | Przyczyna | Rozwiązanie |
|---|---|---|
| Nie wiem, od czego zacząć | Zbyt duży zakres | Trzymajcie się checklisty bloku; ścieżka A jest sprawdzona end-to-end. |
| `dvc repro` nie uruchamia etapu | Brakujące `deps`/`outs` w `dvc.yaml` | `dvc dag` i porównanie z `faza_1/dvc.yaml`. |
| Kontroler fazy zgłasza brak pliku | Nie skopiowano dodatku lub pipeline nie był uruchomiony | Wykonajcie „Krok 1” z pliku bloku, potem `dvc repro`; nie twórzcie pustych plików. |
| `/health` zwraca 503 | Brak modelu lub zła ścieżka | `dvc repro`, sprawdźcie `models/churn_model.pkl` i log Uvicorna. |
| Raport severe nie pokazuje dryfu | Zły plik wejściowy | Wygenerujcie `simulate_drift.py --severity severe` i porównajcie właściwy `current_severe.parquet`. |
| Lokalny CI przerywa się na dryfie | Uruchomiono check severe w CI | CI sprawdza tylko próbkę bez dryfu; severe sprawdzacie ręcznie. |

> 💡 **Wskazówka:** lepiej mieć działający, przetestowany system z trzech faz niż niedokończony z dodatkowymi komponentami. Dokumentujcie decyzje (model, metryka, próg dryfu) w README — przydadzą się na prezentacji.

### Checklista przed oddaniem projektu

- [ ] `dvc repro` działa od zera na świeżej lokalnej kopii (po `python scripts/generate_data.py` w ścieżce A).
- [ ] `pytest -q` przechodzi.
- [ ] `python scripts/check_phase1.py`, `check_phase2.py` i `check_phase3.py` dają PASS.
- [ ] `bash scripts/ci_local.sh` kończy się `CI checks passed.`
- [ ] README zawiera instrukcję uruchomienia pipeline'u, API, monitoringu i CI.
- [ ] `PODSUMOWANIE_PROJEKTU.md` opisuje wyniki, ograniczenia i następne kroki.
- [ ] Lokalne repo i przekazane archiwum nie zawierają danych, modeli, cache DVC, `mlflow.db`, logów ani sekretów.

---

**Gratulacje!** Ukończyliście projekt kursu MLOps i Inżynierii Systemów ML. 🎉
