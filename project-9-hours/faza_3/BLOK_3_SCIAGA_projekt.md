# Blok 3 — ściągawka projektu

Plan minutowy znajduje się w [`BLOK_3_projekt.md`](BLOK_3_projekt.md). Wszystkie polecenia uruchamiajcie z katalogu repo zespołu i aktywnym venv.

> **Powiązane laboratoria:** [Lab 5 — monitoring i dryft](../../labs-9-hours-PL/lab_05_monitoring_dryft.md) i [Lab 7 — CI/CD z GitHub Actions](../../labs-9-hours-PL/lab_07_cicd_github_actions.md) — pełne opisy tematów laboratoryjnych. [Lab 6 — Kubeflow](../../labs-9-hours-PL/lab_06_ml_pipeline_kfp.md) jest dodatkiem poza minimum; kolejność pracy określa [`BLOK_3_projekt.md`](BLOK_3_projekt.md).

## Kontrola i kopiowanie

```bash
pwd
source ~/mlops/materials-about-MLOps/.venv/bin/activate
dvc repro
pytest tests/api -q
COURSE_REPO=~/mlops/materials-about-MLOps
cp -r "$COURSE_REPO/labs-9-hours-PL/starter-kit/dodatki/blok_3/." .
cp "$COURSE_REPO/project-9-hours/faza_3/scripts/check_phase3.py" scripts/
cp "$COURSE_REPO/project-9-hours/faza_3/SZABLON_PREZENTACJI.md" PODSUMOWANIE_PROJEKTU.md
```

## Raport no-drift

```bash
python scripts/simulate_drift.py --severity none
python -m scripts.check_drift --current reports/drift/current_none.parquet --report reports/drift/none.json
```

Oczekiwany kod 0, `High-drift gate: PASS`. `none.json` jest dowodem kontrolnym, że ten sam przepływ akceptuje próbkę o podobnym rozkładzie.

## Raport severe — obsłuż oczekiwany kod 1

```bash
python scripts/simulate_drift.py --severity severe
python -m scripts.check_drift --current reports/drift/current_severe.parquet --report reports/drift/severe.json
echo "kod wyjścia checkera: $?"
python -c "import json; assert json.load(open('reports/drift/severe.json'))['overall_drift'] is True; print('Raport severe: PASS')"
```

Po drugim poleceniu kod 1 jest oczekiwany: monitor celowo blokuje poważny dryf. Raport powinien mimo to zostać zapisany. Jeśli pliku nie ma albo `overall_drift` jest `false`, sprawdźcie `--severity severe`, ścieżki plików i wynik `dvc repro`.

## Lokalny CI i checker

```bash
bash scripts/ci_local.sh
python scripts/check_phase1.py
python scripts/check_phase2.py
python scripts/check_phase3.py
```

`ci_local.sh` uruchamia lint, `dvc repro`, pełne testy i no-drift smoke test. Nie uruchamia severe gate jako warunku CI — severe ma kod 1 z założenia. `check_phase3.py` czyta raport i potwierdza, że severe został zapisany jako wykryty.

## Co zachować w Git

| Do Git | Lokalnie / DVC — nie dodawać bezpośrednio |
|---|---|
| `src/monitoring/`, `scripts/`, `tests/monitoring/`, `.github/workflows/`, `PODSUMOWANIE_PROJEKTU.md` | `data/`, `models/*.pkl`, `.dvc/cache`, `mlflow.db`, `mlruns/`, wygenerowane pliki z `reports/drift/`, sekrety |

Przed `git add` przejrzyjcie `git status --short`. Przy repo z danymi wrażliwymi nie kopiujcie plików danych do historii Git/DVC remote.

## Przykładowa interpretacja

- No-drift: raport bez `severity: high`; lokalny quality gate ma PASS.
- Severe: sztucznie przesunięte `age`, `income`, `balance` i `tenure_months`; PSI powinien przekroczyć 0,2 dla co najmniej jednej cechy, a raport ma `overall_drift: true`.
- KS p-value to nie miara wielkości efektu; czytajcie ją razem z PSI i wiedzą o danych.
- Nie uruchamiajcie automatycznego retrainingu tylko dlatego, że pojawił się alert. Najpierw sprawdźcie źródło danych, etykiety i metryki.

## Gdy utkniecie

1. Sprawdźcie `pwd`, nazwę pliku bieżącego batcha i `params.yaml`.
2. Przeczytajcie pierwszą przyczynę w komunikacie; po 10 minutach zgłoście ją prowadzącemu.
3. Nie wyłączajcie testu i nie obniżajcie progu, żeby „zazielenić” wynik.