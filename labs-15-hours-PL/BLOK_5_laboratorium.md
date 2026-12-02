# Blok 5 — laboratorium (180 min)

## Cel

Zrozumieć orkiestrację KFP jako graf zadań, skompilować definicję do YAML, uruchomić ją lokalnie bez klastra oraz sprawdzić powtarzalny CI. To laboratorium celowo kończy się rozróżnieniem: DVC jest bazowym pipeline'em projektu, KFP pokazuje alternatywną orkiestrację.

## Checklista 180 min

| Minuty | Zadanie | Komenda / jak użyć | Oczekiwany wynik |
|---:|---|---|---|
| 0–10 | Odtwórzcie repo i sprawdźcie zależności. | `pwd`; `dvc repro`; `python -c 'import kfp; print(kfp.__version__)'` | Baseline działa; KFP SDK wersja 2.x jest w aktywnym venv. |
| 10–20 | Skopiujcie dodatki bloku 5. | `COURSE_REPO=~/mlops/materials-about-MLOps`; `cp -r "$COURSE_REPO/labs-15-hours-PL/starter-kit/dodatki/blok_5/." .` | Są `pipeline/churn_pipeline.py`, `pipeline/run_local.py`, test, workflow i `scripts/ci_local.sh`. |
| 20–35 | Przeczytajcie DAG i kontrakty komponentów. | Otwórzcie `pipeline/churn_pipeline.py`; narysujcie generate → validate → train → evaluate | Każdy artefakt przechodzi między komponentami, a `train` zależy od `validate`. |
| 35–50 | Skompilujcie pipeline i sprawdźcie YAML. | `python pipeline/churn_pipeline.py`; `test -s pipeline/churn_pipeline.yaml` | Kompilacja kończy się poprawnie; w YAML widoczne są komponenty i ich zależności. |
| 50–65 | Uruchomcie test KFP. | `pytest tests/test_kfp_pipeline.py -q` | Test kompilacji przechodzi i zapisuje output do katalogu tymczasowego. |
| 65–85 | Wykonajcie pipeline lokalnie bez Kubernetesa. | `python -m pipeline.run_local` | Run kończy się statusem sukcesu i tworzy artefakty w `local_outputs/`. |
| 85–100 | Odczytajcie artefakty/metryki lokalnego runu. | Sprawdźcie `local_outputs/` i logi w terminalu | Widzicie dane, model threshold i accuracy; zrozumienie metryk jest ważniejsze niż konkretna liczba. |
| 100–115 | Porównajcie KFP i DVC. | Zapiszcie różnicę w DAG, przechowywaniu artefaktów i uruchomieniu lokalnym | DVC pozostaje działającym pipeline'em modelu Random Forest; KFP demo pokazuje przenoszenie artefaktów. |
| 115–135 | Uruchomcie lokalne CI. | `bash scripts/ci_local.sh` | Ruff, generator, DVC, testy, quality gate (jeśli jest w kopii), dryf none i kompilacja KFP przechodzą. |
| 135–150 | Zbadajcie negatywne zachowanie jakości. | Zespół wskazuje, które testy/quality gate zatrzymałyby zły commit; nie osłabiajcie asercji | Wiadomo, że czerwony gate blokuje merge, a nie powinien być „naprawiany” przez usuwanie testów. |
| 150–165 | Opcjonalnie skonfigurujcie GitHub Actions. | Sprawdźcie `.github/workflows/ci.yml`; po push do własnego repo otwórzcie kartę Actions | Workflow uruchamia te same bazowe sprawdzenia; konto/Internet nie są wymagane. |
| 165–175 | Uzupełnijcie końcowe podsumowanie. | Użyjcie szablonu projektu, dodajcie wyniki faz 1–4, run ID i ograniczenia | Prezentacja 3–5 min zawiera dowody, nie deklaracje nieuruchomionych elementów. |
| 175–180 | Zróbcie końcową kontrolę i wyłączcie usługi. | `python -m scripts.check_phase5`; `git status --short`; zatrzymajcie serwery/Compose, jeśli działają | Checker PASS; nie commitujecie artefaktów lokalnego runu, modeli, danych ani sekretów. |

## Kryteria wyjścia

- [ ] KFP pipeline kompiluje się i przechodzi test; lokalny run jest wykonany, a jeśli runner nie działa — YAML jest poprawny i błąd zapisany.
- [ ] `bash scripts/ci_local.sh` kończy się sukcesem.
- [ ] Zespół umie wyjaśnić relację KFP vs DVC i wskazać, które kroki CI są bramkami.
- [ ] Gotowe jest podsumowanie projektu z dowodami, ograniczeniami i dalszym planem.

## Gdy runner KFP nie działa

Najpierw `python -c 'import kfp; print(kfp.__version__)'`, potem sprawdźcie, czy aktywny jest właściwy venv. `kfp.local` może zależeć od wersji SDK i środowiska; w takim wypadku kompilacja YAML i test przejścia są obowiązkowe, a brak lokalnego runu należy opisać — nie instalujcie Kubernetesa na ostatnim spotkaniu.

Pełne opisy: [`lab_06_ml_pipeline_kfp.md`](lab_06_ml_pipeline_kfp.md), [`lab_07_cicd_github_actions.md`](lab_07_cicd_github_actions.md).