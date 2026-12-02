# Blok 2 — projekt, faza 2 (180 min)

## Cel

Rozszerzyć baseline zespołu o walidację danych, minimum trzy eksperymenty MLflow, jawny wybór championa i raport dołączony do repo. Wersja 15 h daje więcej miejsca na decyzję zespołu: porównajcie metryki, ryzyko błędów i koszt modelu; nie ma jednej „najlepszej” konfiguracji niezależnej od celu.

Pracujcie w `~/mlops/projekt-ZESPOL`, w tej samej kopii projektu z fazy 1. Przed zajęciami powinno działać `dvc repro` oraz `python scripts/check_phase1.py`.

## Checklista 180 min

| Minuty | Zadanie | Komenda / jak użyć | Oczekiwany wynik |
|---:|---|---|---|
| 0–10 | Ustalcie role i odtwórzcie baseline. | `pwd`; `git status --short`; `dvc repro` | Faza 1 przechodzi i reporty pochodzą z bieżącego pipeline'u. |
| 10–25 | Sprawdźcie bramkę jakości danych. | `pytest tests/data -q`; `cat reports/validation.json`; `python scripts/check_phase1.py` | Testy przechodzą, `passed: true`, faza 1 ma PASS. |
| 25–40 | Porównajcie walidację z testem negatywnym. | `pytest tests/data/test_validation.py -q`; wskażcie regułę, która blokuje błędny rekord | Zespół potrafi nazwać walidacje strukturalne i domenowe. |
| 40–55 | Skopiujcie skrypt eksportu. | `COURSE_REPO=~/mlops/materials-about-MLOps`; `cp -r "$COURSE_REPO/labs-15-hours-PL/starter-kit/dodatki/blok_2/." .` | `scripts/export_experiments.py` i jego testy są w repo. |
| 55–70 | Rozpocznijcie serwer MLflow i uzgodnijcie metrykę wyboru. | Terminal A: komenda z ściągi; w terminalu B ustawcie `MLFLOW_TRACKING_URI`; wpiszcie do karty, dlaczego ROC-AUC jest celem porównania | Serwer działa lokalnie; kryterium wyboru jest jawne, a nie dopasowane po obejrzeniu wyników. |
| 70–105 | Uruchomcie pełny sweep, przynajmniej trzy runy. | `python -m scripts.run_experiments`; `python -m scripts.compare_experiments --top 4` | Są co najmniej 3 runy z tym samym splitem i strategią CV; ranking ROC-AUC jest widoczny. |
| 105–120 | Podejmijcie decyzję o championie. | Sprawdźcie ROC-AUC, F1 i parametry; możecie wybrać inne kryterium operacyjne, ale uzasadnijcie je | Zapisane są champion ID, trade-off i ograniczenie metryki. |
| 120–135 | Zarejestrujcie wersję championa. | `python -m scripts.registry_aliases RUN_ID --name churn-random-forest --alias candidate` | Registry pokazuje wersję i alias `candidate`. |
| 135–150 | Zapiszcie automatyczne porównanie do JSON. | `pytest tests/scripts/test_export_experiments.py -q`; `python -m scripts.export_experiments --min-runs 3` | Powstaje `reports/experiments.json`, champion ID odpowiada istniejącemu runowi. |
| 150–165 | Przejrzyjcie jakość danych i opcjonalnie IQR/GX. | `python scripts/validate_gx.py --input data/processed/train.parquet`; IQR: komenda z [`BLOK_2_SCIAGA_projekt.md`](BLOK_2_SCIAGA_projekt.md) | Dodatkowa walidacja jest zinterpretowana jako sygnał, a nie dowód przyczyny. |
| 165–175 | Uzupełnijcie kartę projektu i podsumujcie champion. | Zapiszcie kryterium, ID, metrykę, drugi wynik oraz powód odrzucenia | Karta projektu pokazuje decyzję na podstawie dowodów. |
| 175–180 | Sprawdźcie checker i zatrzymajcie serwer. | `python scripts/check_phase2.py`; `Ctrl+C` w terminalu MLflow | `FAZA 2: PASS`; serwer jest zatrzymany. |

## Do wyboru: ścieżka własnych danych

Jeśli macie już legalny, przygotowany zbiór, poświęćcie najwyżej 20 minut na raport inspekcji i mapę schematu. Nie przepinajcie targetu/cech w kilku plikach pod presją czasu: baseline churn służy do ćwiczenia workflow, a adaptacja powinna mieć osobny branch i testy.

## Kryteria gotowości

- [ ] `reports/validation.json` ma `passed: true` i wynika z DVC.
- [ ] MLflow ma co najmniej 3 porównywalne runy oraz zarejestrowany champion.
- [ ] `reports/experiments.json` wskazuje champion, liczbę runów i kryterium `roc_auc`.
- [ ] `python scripts/check_phase2.py` kończy się PASS; decyzja jest opisana w karcie.

## Przed blokiem 3

- [ ] Repo zespołu i raport fazy 2 są zapisane bez `mlflow.db`, danych i modeli.
- [ ] Skopiujcie run ID championa do notatek; w bloku 3 omówicie, który model jest serwowany.
- [ ] Każda osoba potrafi odtworzyć baseline i wyjaśnić ograniczenie CV ROC-AUC.