# Blok 3 — projekt (180 min)

> **Powiązane laboratoria:** [Lab 5 — monitoring i dryft](../../labs-9-hours-PL/lab_05_monitoring_dryft.md) i [Lab 7 — CI/CD z GitHub Actions](../../labs-9-hours-PL/lab_07_cicd_github_actions.md) zawierają pełne opisy tematów laboratoryjnych. [Lab 6 — Kubeflow](../../labs-9-hours-PL/lab_06_ml_pipeline_kfp.md) jest dodatkiem poza minimum; zadania projektowe wykonujcie według tego pliku.

## Cel

Zamknąć projekt zespołu prostym monitoringiem dryfu, powtarzalnym CI i krótką prezentacją. Nie budujcie w tym bloku klastra, dashboardu ani automatycznego retrainingu — celem jest pokazać, że zespół potrafi przejść od danych do kontrolowanego, testowanego API.

Pracujcie w `~/mlops/projekt-ZESPOL`, kontynuując fazę 2. Najpierw potwierdźcie `dvc repro` i testy API. Rozszerzenie dryfu porównuje numeryczne cechy z `params.yaml`; dla własnego schematu dostosujcie listę i symulację, albo wykorzystajcie dataset demo jako sprawdzony smoke test i jawnie opiszcie zakres adaptacji.

## Checklista na 3 godziny

| Minuty | Zadanie | Komenda / jak użyć | Oczekiwany wynik |
|---:|---|---|---|
| 0–10 | Sprawdźcie stan fazy 2. | `pwd`; `git status --short`; `dvc repro`; `pytest tests/api -q` | Baseline oraz API nadal działają. |
| 10–20 | Skopiujcie monitor, testy i lokalny CI. | `COURSE_REPO=~/mlops/materials-about-MLOps`; `cp -r "$COURSE_REPO/labs-9-hours-PL/starter-kit/dodatki/blok_3/." .` | Są pliki monitoringu, symulacji, checker, testy i workflow. |
| 20–35 | Wygenerujcie raport kontrolny bez dryfu. | `python scripts/simulate_drift.py --severity none`; `python -m scripts.check_drift --current reports/drift/current_none.parquet --report reports/drift/none.json` | Kod 0, gate PASS; raport ma PSI i KS dla cech z `params.yaml`. |
| 35–50 | Zasymulujcie poważną zmianę i zapiszcie raport. | `python scripts/simulate_drift.py --severity severe`; komenda z [`BLOK_3_SCIAGA_projekt.md`](BLOK_3_SCIAGA_projekt.md) | Kod checkera = 1 (celowo), `reports/drift/severe.json` ma `overall_drift: true`. |
| 50–65 | Przejrzyjcie wynik i zdecydujcie, co oznacza alert. | Otwórzcie `reports/drift/severe.json`, porównajcie PSI/KS i zmienione cechy; nie zmieniajcie danych treningowych | W karcie/README znajduje się wniosek i działanie po alercie. |
| 65–80 | Uruchomcie testy monitoringu. | `pytest tests/monitoring -q` | Testy dla no-drift, severe, niepoprawnych próbek i niezmieniania inputu przechodzą. |
| 80–95 | Skopiujcie checker fazy 3 i szablon prezentacji. | `cp "$COURSE_REPO/project-9-hours/faza_3/scripts/check_phase3.py" scripts/`; `cp "$COURSE_REPO/project-9-hours/faza_3/SZABLON_PREZENTACJI.md" PODSUMOWANIE_PROJEKTU.md` | Kontroler i plik do wypełnienia są w repo zespołu. |
| 95–110 | Przeczytajcie workflow CI i odtwórzcie go lokalnie. | Otwórzcie `.github/workflows/ci.yml`; `bash scripts/ci_local.sh` | Ruff, `dvc repro`, pełne `pytest -q` i no-drift smoke test kończą się sukcesem. |
| 110–125 | Zbierzcie dowody działania i poprawcie pierwszy błąd, jeśli jest. | `python scripts/check_phase1.py`; `python scripts/check_phase2.py`; `cat reports/drift/none.json` | Bramki wcześniejszych faz i brak dryfu są udokumentowane; nie ukrywajcie niepowodzeń. |
| 125–140 | Uzupełnijcie podsumowanie zespołu. | Edytujcie `PODSUMOWANIE_PROJEKTU.md` na podstawie wyników, nie domysłów | Prezentacja zawiera problem, dane, metrykę, API, dryf, CI, ograniczenia i następny krok. |
| 140–155 | Omówcie hipotetyczne uruchomienie CI na GitHubie. | Wskażcie, co uruchomiłoby się po opublikowaniu workflow i zmian oraz gdzie pojawiłby się wynik; nie wysyłajcie zmian do zdalnego repozytorium | Zespół potrafi opisać rolę zakładki **Actions**; minimum potwierdza lokalny CI. |
| 155–170 | Wykonajcie kontrolę fazy 3 i próbę prezentacji. | `python scripts/check_phase3.py`; 3–5 min wypowiedź, każdy członek mówi przynajmniej raz | `FAZA 3: PASS`; prezentacja jest zwięzła i poparta artefaktami. |
| 170–180 | Zacommitujcie źródła lokalnie i przygotujcie przekazanie. | `git status --short`; `git add` kod/workflow/testy/podsumowanie; commit lokalny. Przygotujcie kopię/archiwum plików źródłowych bez danych i artefaktów; zatrzymajcie serwery. | Lokalna kopia nie zawiera danych, modeli, cache DVC, bazy MLflow, sekretów ani logów. |

### Krok 1 — pliki fazy 3

```bash
COURSE_REPO=~/mlops/materials-about-MLOps
cp -r "$COURSE_REPO/labs-9-hours-PL/starter-kit/dodatki/blok_3/." .
cp "$COURSE_REPO/project-9-hours/faza_3/scripts/check_phase3.py" scripts/
cp "$COURSE_REPO/project-9-hours/faza_3/SZABLON_PREZENTACJI.md" PODSUMOWANIE_PROJEKTU.md
```

### Krok 2 — severe dryf (kod 1 jest sukcesem demonstracji)

```bash
python scripts/simulate_drift.py --severity severe
python -m scripts.check_drift --current reports/drift/current_severe.parquet --report reports/drift/severe.json
echo "kod wyjścia checkera: $?"
python -c "import json; assert json.load(open('reports/drift/severe.json'))['overall_drift'] is True; print('Raport severe: PASS')"
```

Nie ustawiajcie `set -e` przed checkiem severe w tej samej sesji, bo oczekiwany kod 1 przerwie powłokę. Alternatywnie użyjcie polecenia obsługującego kod ze ściągawki.

## Kryteria ukończenia projektu

- [ ] Wszystkie trzy fazy dają się odtworzyć; testy i kontrolery faz 1–3 przechodzą.
- [ ] Raport dryfu severe pokazuje wysoką zmianę; raport no-drift przechodzi.
- [ ] Lokalny CI zakończył się `CI checks passed.`; workflow jest zapisany w lokalnej kopii, a jego zdalne uruchomienie zostało omówione.
- [ ] `PODSUMOWANIE_PROJEKTU.md` opisuje wynik, ograniczenia i następne kroki.
- [ ] Git nie zawiera danych, modeli, cache, lokalnych logów ani sekretów.

## Ograniczenia, które trzeba uczciwie nazwać

- PSI/KS wykrywają zmianę rozkładu cech, ale same nie dowodzą spadku jakości predykcji; do concept drift potrzebne są późniejsze etykiety.
- Próg PSI 0,2 jest dydaktyczny, nie jest uniwersalny. Uzasadnienie produkcyjne wymaga kontekstu i kosztu błędów.
- API demo nie ma uwierzytelniania; dashboard ani wdrożenie do produkcji nie są częścią tej ścieżki.
- Pełne Lab 6/Kubeflow i rozbudowane pipeline'y CI/CD są poza zakresem 9-godzinnej wersji.