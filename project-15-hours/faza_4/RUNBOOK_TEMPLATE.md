# Runbook monitoringu — [zespół]

## Odpowiedzialność

- Właściciel decyzji o eskalacji:
- Właściciel modelu / osoba zatwierdzająca retraining:
- Kanał eskalacji:

## Co oznacza alarm

- Źródło alarmu (np. brak danych, zakres, PSI/KS, metryka API):
- Próg użyty w tym demo i dlaczego nie jest uniwersalny:
- Czego sam alarm nie dowodzi:

## Procedura diagnostyczna

1. Sprawdź schemat, zakresy, braki i źródło danych.
2. Sprawdź świeżość i jakość etykiet; jeśli ich brak, nie traktuj dryfu jako dowodu spadku jakości.
3. Porównaj metryki modelu z uzgodnionym baseline'em, gdy etykiety są dostępne.
4. Zapisz decyzję, właściciela i dowody.

## Warunki retrainingu

- Dane i etykiety są zatwierdzone:
- Model-kandydat przechodzi testy i próg jakości:
- Właściciel podejmuje decyzję:
- Metryka / kryterium akceptacji:

## Wdrożenie i rollback

- Sposób zatwierdzenia championa:
- Poprzedni alias / wersja do przywrócenia:
- Warunek rollbacku:
- Kto wykonuje rollback: