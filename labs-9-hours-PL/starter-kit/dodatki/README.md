# Dodatki starter kitu — ścieżka 9 h

Pliki poniżej kopiujcie do **katalogu głównego własnej kopii** dopiero w odpowiednim bloku. Nie pracujcie w katalogu repozytorium kursu.

| Dodatek | Zawartość | Wprowadzany w |
|---|---|---|
| [`blok_2/`](blok_2/) | FastAPI (`/health`, `/predict`, `/predict/batch`, `/metrics`), testy, Dockerfile | Blok 2 — walidacja i serwowanie |
| [`blok_3/`](blok_3/) | PSI/KS, symulacja dryfu, raport JSON, testy, lokalny i GitHub CI | Blok 3 — monitoring i automatyczne testy |

Komenda standardowa z katalogu projektu:

```bash
COURSE_REPO=~/mlops/materials-about-MLOps
cp -r "$COURSE_REPO/labs-9-hours-PL/starter-kit/dodatki/blok_2/." .
```

W bloku 3 zmieńcie `blok_2` na `blok_3`. Każdy dodatek jest przykładowym kodem do nauki; nie wystawiajcie API demonstracyjnego do sieci i nie traktujcie progów dryfu jako uniwersalnych kryteriów produkcyjnych.