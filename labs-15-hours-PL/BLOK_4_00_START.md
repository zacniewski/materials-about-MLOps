# Blok 4 — kolejność pracy

Blok 4 ćwiczy **monitoring zmian danych i metryk usługi**, a następnie decyzję o tym, kiedy retraining ma sens. Zacznijcie od checklisty i używajcie ściągi tylko do komend oraz diagnostyki.

| Kiedy | Plik | Jak użyć |
|---|---|---|
| Laboratorium, minuta 0 | [`BLOK_4_laboratorium.md`](BLOK_4_laboratorium.md) | Plan 180 min: PSI/KS, Prometheus/Grafana i runbook. |
| Laboratorium, cały czas | [`BLOK_4_SCIAGA.md`](BLOK_4_SCIAGA.md) | Symulacje dryfu, Compose, zapytania PromQL i naprawy. |
| Projekt, minuta 0 | [`../project-15-hours/faza_4/BLOK_4_projekt.md`](../project-15-hours/faza_4/BLOK_4_projekt.md) | Dodajcie monitoring oraz decyzję operacyjną do repo zespołu. |
| Projekt, cały czas | [`../project-15-hours/faza_4/BLOK_4_SCIAGA_projekt.md`](../project-15-hours/faza_4/BLOK_4_SCIAGA_projekt.md) | Szablon runbooka i dowody do checkera. |

Grafana/Prometheus są uruchamiane lokalnie przez Docker Compose. Jeśli obrazy nie są dostępne, minimum to raport PSI/KS, lokalny `/metrics` i wypełniony runbook; alert nie uruchamia automatycznego treningu.