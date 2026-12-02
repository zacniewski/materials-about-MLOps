# Dodatki starter kitu — ścieżka 15 h

Pliki kopiujcie do katalogu głównego własnej kopii startera dopiero w odpowiednim bloku. Nie pracujcie w katalogu repozytorium kursu.

| Blok | Dodatek | Zawartość |
|---:|---|---|
| 2 | [`blok_2/`](blok_2/) | Eksport porównania co najmniej trzech runów MLflow do JSON. |
| 3 | [`blok_3/`](blok_3/) | API FastAPI, testy i Dockerfile. |
| 4 | [`blok_4/`](blok_4/) | PSI/KS, symulacja dryfu, Prometheus i Grafana przez Docker Compose. |
| 5 | [`blok_5/`](blok_5/) | Workflow CI, lokalny CI i demonstracyjny pipeline KFP do kompilacji/lokalnego uruchomienia. |

Przykładowa komenda z katalogu projektu:

```bash
COURSE_REPO=~/mlops/materials-about-MLOps
cp -r "$COURSE_REPO/labs-15-hours-PL/starter-kit/dodatki/blok_3/." .
```

Zmieńcie `blok_3` na numer dodatku wymaganego przez bieżący blok. Stack monitoringu i API są przeznaczone wyłącznie do lokalnych ćwiczeń; KFP nie wymaga klastra w ścieżce podstawowej.