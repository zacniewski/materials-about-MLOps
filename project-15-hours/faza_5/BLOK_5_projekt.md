# Blok 5 — projekt, faza 5 (180 min)

## Cel

Połączyć etapy projektu w odtwarzalne kontrole CI, zobaczyć jak KFP opisuje DAG artefaktów i przedstawić wynik bez ukrywania ograniczeń. KFP sample w tej fazie jest osobnym przykładem dydaktycznym; rzeczywisty baseline zespołu nadal odtwarza DVC.

## Checklista 180 min

| Minuty | Zadanie | Komenda / jak użyć | Oczekiwany wynik |
|---:|---|---|---|
| 0–10 | Zróbcie przegląd statusu projektu i ról. | `pwd`; `git status --short`; `python scripts/check_phase1.py`; przypiszcie osobę od CI, pipeline'u i prezentacji | Fazy 1–4 są dostępne, każdy wie, jaki wynik potwierdzi. |
| 10–25 | Skopiujcie dodatki KFP/CI i checker. | `COURSE_REPO=~/mlops/materials-about-MLOps`; `cp -r "$COURSE_REPO/labs-15-hours-PL/starter-kit/dodatki/blok_5/." .`; `cp "$COURSE_REPO/project-15-hours/faza_5/scripts/check_phase5.py" scripts/` | Są workflow, `ci_local.sh`, KFP, test i checker. |
| 25–40 | Przejrzyjcie komponenty i zależności DAG. | Otwórzcie `pipeline/churn_pipeline.py`; zestawcie je z `dvc dag` | Wskazujecie artefakty wejścia/wyjścia, kolejność i różnicę między DVC a KFP. |
| 40–55 | Skompilujcie KFP oraz uruchomcie test. | `python pipeline/churn_pipeline.py`; `pytest tests/test_kfp_pipeline.py -q` | `pipeline/churn_pipeline.yaml` istnieje; test kompilacji przechodzi. |
| 55–75 | Uruchomcie demo lokalne bez klastra. | `python -m pipeline.run_local` | KFP local kończy run, tworzy artefakty pod `local_outputs/`; to nie jest model championa zespołu. |
| 75–90 | Skopiujcie szablon i uzupełnijcie dane projektu. | `cp "$COURSE_REPO/project-15-hours/faza_5/SZABLON_PREZENTACJI.md" PODSUMOWANIE_PROJEKTU.md`; wypełnijcie problem, baseline i champion | Prezentacja ma prawdziwe run ID/metryki, bez sekretów. |
| 90–125 | Uruchomcie lokalne CI end-to-end. | `bash scripts/ci_local.sh` | Ruff, DVC, pytest, jakość fazy 1, drift none i kompilacja KFP kończą się sukcesem. |
| 125–140 | Sprawdźcie, co powinno blokować merge. | Przejrzyjcie workflow; wskażcie lint, testy, model gate i dryf smoke test | Zespół potrafi wskazać status check i nie zmienia testów, by wymusić zielony wynik. |
| 140–155 | Opcjonalnie uruchomcie GitHub Actions. | Sprawdźcie private/public remote i `.github/workflows/ci.yml`; po push sprawdźcie Actions | Zdalny run widoczny, jeśli konto/network są dostępne; w przeciwnym razie lokalny CI wystarczy. |
| 155–170 | Przygotujcie prezentację i omówcie ograniczenia. | Wypełnijcie sekcje monitoring, CI/KFP i następne kroki; wybierzcie dowód do pokazania | 3–5-minutowe podsumowanie rozróżnia uruchomione funkcje i przyszłe zadania. |
| 170–180 | Zróbcie kontrolę końcową i zatrzymajcie procesy. | `python scripts/check_phase5.py`; `git status --short`; zatrzymajcie serwer/Compose | `FAZA 5: PASS`; w Git nie ma danych, modeli, haseł ani cache. |

## Kryteria gotowości

- [ ] KFP pipeline kompiluje się, test przechodzi i zapisano wynik lokalnego runu albo ograniczenie runnera.
- [ ] Lokalne CI kończy się `CI checks passed.`; błędy są naprawione, nie ukryte.
- [ ] Workflow jest w repo; GitHub Actions może być pominięte przy braku remote/sieci.
- [ ] `PODSUMOWANIE_PROJEKTU.md` opisuje dowody, ograniczenia i następny krok.
- [ ] `python scripts/check_phase5.py` kończy się PASS.

## Dalsza swoboda

- Możecie dodać test specyficzny dla ryzyka projektu, jeśli nie osłabia on istniejących bramek.
- Możecie uruchomić pipeline KFP na klastrze, ale tylko jeśli środowisko było wcześniej przygotowane; nie instalujcie kind na ostatnim bloku.
- Produkcyjne deployment/auth, współdzielony artifact store i automatyczny retraining są poza minimalnym zakresem.