# Blok 3 — kolejność pracy

Blok 3 zamyka ścieżkę **9 h laboratorium + 9 h projektu**: sprawdzicie dryf danych, uruchomicie testy CI i przygotujecie krótkie podsumowanie rozwiązania. Lab 6 (Kubeflow) pozostaje poza minimalną ścieżką; przy tych godzinach liczy się odtwarzalny przepływ.

| Kiedy | Plik | Jak użyć |
|---|---|---|
| Laboratorium, minuta 0 | [`BLOK_3_laboratorium.md`](BLOK_3_laboratorium.md) | Główny plan 180 min: Lab 5 + Lab 7. |
| Laboratorium, cały czas | [`BLOK_3_SCIAGA.md`](BLOK_3_SCIAGA.md) | Komendy do symulacji, gate'u i CI. |
| Projekt, minuta 0 | [`../project-9-hours/faza_3/BLOK_3_projekt.md`](../project-9-hours/faza_3/BLOK_3_projekt.md) | Plan 180 min dla repo zespołu. |
| Projekt, cały czas | [`../project-9-hours/faza_3/BLOK_3_SCIAGA_projekt.md`](../project-9-hours/faza_3/BLOK_3_SCIAGA_projekt.md) | Dokładne komendy, oczekiwane wyniki i typowe błędy. |
| Prezentacja | [`../project-9-hours/faza_3/SZABLON_PREZENTACJI.md`](../project-9-hours/faza_3/SZABLON_PREZENTACJI.md) | Skopiujcie do repo jako `PODSUMOWANIE_PROJEKTU.md` i uzupełnijcie. |

Zasada: lokalny CI to obowiązkowe minimum. GitHub Actions omawiamy jako przykład tego, co mogłoby się wydarzyć po opublikowaniu zmian; na tych zajęciach nie wysyłamy ich do zdalnego repozytorium. Przed końcem sprawdźcie gotowość przez [`check_phase3.py`](../project-9-hours/faza_3/scripts/check_phase3.py).