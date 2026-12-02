# Blok 5 — ściągawka laboratorium

Plan: [`BLOK_5_laboratorium.md`](BLOK_5_laboratorium.md). Minimalny wariant nie potrzebuje Dockera ani klastra Kubernetes.

## Instalacja i kompilacja

W kursowym venv KFP powinien być w `requirements.txt`; jeśli brakuje modułu, zgłoście to przed zajęciami. Po aktywacji venv:

```bash
python -c 'import kfp; print(kfp.__version__)'
COURSE_REPO=~/mlops/materials-about-MLOps
cp -r "$COURSE_REPO/labs-15-hours-PL/starter-kit/dodatki/blok_5/." .
python pipeline/churn_pipeline.py
test -s pipeline/churn_pipeline.yaml
pytest tests/test_kfp_pipeline.py -q
```

Kompilator tworzy ignorowany przez Git plik `pipeline/churn_pipeline.yaml`. Otwórzcie go, by zobaczyć `components` i kolejność zadań.

## Lokalny run KFP

```bash
python -m pipeline.run_local
```

Runner używa `SubprocessRunner(use_venv=False)`, czyli aktywnego środowiska; komponenty są napisane w standardowej bibliotece i nie powinny pobierać dodatkowych pakietów. Wyniki trafiają do `local_outputs/`.

Ten KFP sample używa prostego progu na syntetycznym sygnale, a nie modelu Random Forest z DVC. To demonstracja orkiestracji artefaktów i zależności, nie alternatywny wynik projektu ani model do wdrożenia.

## CI

```bash
bash scripts/ci_local.sh
```

Oczekiwane kroki: Ruff → deterministyczne dane → `dvc repro` → pytest → quality gate (jeśli kopia projektowa ma `check_phase1.py`) → test dryfu bez zmiany → kompilacja KFP. Zdalny GitHub Actions jest dodatkiem: workflow znajduje się w `.github/workflows/ci.yml`.

## Diagnostyka

| Objaw | Rozwiązanie |
|---|---|
| `No module named kfp` | Aktywujcie kursowy venv; KFP SDK 2.x jest wymagany do kompilacji. |
| `kfp.local` albo `SubprocessRunner` niedostępne | Sprawdźcie wersję `kfp`; uruchomcie test kompilacji i zachowajcie YAML jako minimum. |
| Komponent nie ma zależności | Demo nie powinno instalować pakietów; nie dopisujcie `packages_to_install` do lokalnego ćwiczenia. |
| Testy/CI kończą się błędem | Naprawcie przyczynę; nie usuwajcie asercji ani nie pomijajcie testu. |
| Git widzi `local_outputs` lub model | Sprawdźcie `.gitignore`; nie dodawajcie cache/artefaktów do repo. |

## Zamknięcie

```bash
python -m scripts.check_phase5
git status --short
```

Zatrzymajcie ewentualne Uvicorn/Compose i nie wypychajcie `.env`, haseł, danych ani modelu. Pełny klaster `kind` z instrukcji Lab 6 jest opcjonalny i nie jest częścią minimum.