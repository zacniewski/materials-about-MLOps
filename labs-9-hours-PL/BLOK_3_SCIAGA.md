# Blok 3 — ściągawka laboratorium

Plan znajduje się w [`BLOK_3_laboratorium.md`](BLOK_3_laboratorium.md). Komendy wykonujcie z katalogu głównego kopii startera, z aktywnym venv.

> **Powiązane laboratoria:** [Lab 5 — monitoring i dryft](lab_05_monitoring_dryft.md) i [Lab 7 — CI/CD z GitHub Actions](lab_07_cicd_github_actions.md) — pełne opisy tematów. [Lab 6 — Kubeflow](lab_06_ml_pipeline_kfp.md) jest dodatkiem poza minimum; kolejność pracy określa plan bloku.

## Kopiowanie i dryf

```bash
COURSE_REPO=~/mlops/materials-about-MLOps
cp -r "$COURSE_REPO/labs-9-hours-PL/starter-kit/dodatki/blok_3/." .
python scripts/simulate_drift.py --severity none
python -m scripts.check_drift --current reports/drift/current_none.parquet --report reports/drift/none.json
```

Brak dryfu powinien zwrócić kod 0 i `High-drift gate: PASS`.

Poważny dryf to **celowo oczekiwany błąd bramki**. Uruchomcie:

```bash
python scripts/simulate_drift.py --severity severe
python -m scripts.check_drift --current reports/drift/current_severe.parquet --report reports/drift/severe.json
echo "kod wyjścia: $?"
python -c "import json; print('overall_drift:', json.load(open('reports/drift/severe.json'))['overall_drift'])"
```

Oczekiwany kod wyjścia to `1`, a `overall_drift` ma być `True`. Nie obniżajcie progu, by zmienić ten wynik. Raport powstaje przed zwróceniem kodu 1.

PSI używa koszyków wyliczonych z danych referencyjnych: `<0,1` = brak istotnej zmiany, `0,1–0,2` = umiarkowana, `≥0,2` = wysoka. KS jest dodatkową informacją statystyczną; duża próba może dać małe p-value nawet dla małej zmiany.

## Testy i CI

```bash
pytest tests/monitoring -q
bash scripts/ci_local.sh
```

Lokalny skrypt wykonuje lint, generowanie deterministycznych danych, `dvc repro`, testy oraz kontrolę dryfu na próbce bez zmian. Omówcie, że w GitHub Actions workflow z `.github/workflows/ci.yml` mógłby uruchamiać się po opublikowaniu zmian lub utworzeniu Pull Request; nie wykonujemy tych zdalnych kroków na zajęciach.

## Problemy

| Objaw | Co sprawdzić |
|---|---|
| Raport mówi `Missing feature columns` | DVC utworzył train i current z tą samą wersją cech; `params.yaml` zawiera cechy modelu. |
| Severe raport nie przechodzi gate | `--severity severe`, właściwa ścieżka current i raport `overall_drift`. |
| `check_drift.py` zwraca kod 1 | Przy `severe` to oczekiwane; sprawdź JSON i pole `overall_drift`. |
| Lokalny CI kończy się na Ruff | Napraw pierwsze wskazane naruszenie stylu, nie wyłączaj lintu. |
| DVC używa złej powłoki | `export SHELL=/bin/bash`, potem ponów CI. |

Nie commitujcie bieżących plików symulowanych `data/processed/current_*.parquet`, modeli, logów, sekretów ani tokenów.