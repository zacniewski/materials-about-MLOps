# Blok 5 — ściągawka projektu

Plan: [`BLOK_5_projekt.md`](BLOK_5_projekt.md). Pracujcie z repo zespołu i aktywnym venv.

## Instalacja KFP i CI

```bash
cd ~/mlops/projekt-ZESPOL
source ~/mlops/materials-about-MLOps/.venv/bin/activate
python -c 'import kfp; print(kfp.__version__)'
COURSE_REPO=~/mlops/materials-about-MLOps
cp -r "$COURSE_REPO/labs-15-hours-PL/starter-kit/dodatki/blok_5/." .
cp "$COURSE_REPO/project-15-hours/faza_5/scripts/check_phase5.py" scripts/
cp "$COURSE_REPO/project-15-hours/faza_5/SZABLON_PREZENTACJI.md" PODSUMOWANIE_PROJEKTU.md
```

## Kompilacja, test i lokalny run

```bash
python pipeline/churn_pipeline.py
pytest tests/test_kfp_pipeline.py -q
python -m pipeline.run_local
```

Kompilator tworzy ignorowany `pipeline/churn_pipeline.yaml`. Run lokalny zapisuje artefakty do `local_outputs/`.

## CI i finalna kontrola

```bash
bash scripts/ci_local.sh
python scripts/check_phase5.py
git status --short
```

Jeśli wszystko jest poprawne, skrypt kończy się `CI checks passed.`. Test CI sprawdza kod i odtwarzalność; nie dowodzi gotowości produkcyjnej ani nie publikuje modelu.

## Zdalny workflow (opcjonalny)

Po ustawieniu własnego remote i upewnieniu się, że nie ma sekretów/danych:

```bash
git add .github/workflows/ci.yml pipeline/churn_pipeline.py pipeline/run_local.py scripts/ci_local.sh tests/test_kfp_pipeline.py
git commit -m "Add final CI and orchestration examples"
git push
```

Otwórzcie kartę **Actions** w GitHub. Nie umieszczajcie tokenów w YAML; gdy konta/sieci brak, raport z lokalnego CI jest wystarczającym dowodem.

| Problem | Naprawa |
|---|---|
| `No module named kfp` | Właściwy kursowy venv; KFP jest w kursowym requirements. Nie instalujcie go globalnie. |
| Lokalny KFP kończy się błędem runnera | Zachowajcie kompilację i test; zapiszcie pełny błąd oraz wersję SDK. |
| CI pada na quality gate | Zbadajcie metryki i dane; nie zmieniajcie progu/testu bez uzasadnienia. |
| Checker nie widzi podsumowania | Skopiujcie szablon i wypełnijcie sekcje dowodami, nie samym planem. |

Prezentacja ma mówić o faktycznych wynikach, ograniczeniach, właścicielach następnych zadań i tym, co wymaga produkcyjnego przeglądu.