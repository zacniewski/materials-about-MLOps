# MLOps i Inżynieria Systemów ML

Repozytorium zawiera kompletne materiały dydaktyczne do przedmiotu **„MLOps i Inżynieria Systemów ML"**: 8 wykładów, 7 laboratoriów oraz ścieżkę projektu końcowego realizowaną równolegle do laboratoriów.

---

## Struktura repozytorium

```
materials-about-MLOps/
├── lectures-PL/       # 8 wykładów (teoria + diagramy + przykłady)
├── lectures-EN/       # 8 lectures – English version
├── labs-9-hours-PL/   # skondensowana ścieżka: 3 bloki po 3 h
├── labs-15-hours-PL/  # rozszerzona ścieżka: 5 bloków po 3 h
├── labs-EN/           # 7 labs – English version
├── project-9-hours/   # projekt realizowany równolegle w 3 blokach
├── project-15-hours/  # rozszerzony projekt realizowany w 5 blokach
├── reports/           # miejsce na raporty/projekty studentów
├── SYLLABUS.md        # Program przedmiotu
├── requirements.txt   # zależności do ćwiczeń
└── README.md          # Ten plik
```

---

> 🇬🇧 **English version available!** The full course (8 lectures, Lab 0 + 7 labs, demo scripts) is translated into English: [lectures-EN (table of contents)](lectures-EN/README.md) · [labs-EN (table of contents)](labs-EN/README.md) · [demo scripts](lectures-EN/scripts/README.md). See also the [English index](#english-version) below.

## Wykłady

| # | Temat | Plik |
|---|-------|------|
| 1 | Wprowadzenie do MLOps i Inżynierii Systemów ML | [lecture_01](lectures-PL/lecture_01_wprowadzenie_do_mlops.md) |
| 2 | Inżynieria Danych dla ML | [lecture_02](lectures-PL/lecture_02_inzynieria_danych.md) |
| 3 | Eksperymentowanie i Śledzenie Eksperymentów | [lecture_03](lectures-PL/lecture_03_eksperymentowanie_i_tracking.md) |
| 4 | ML Pipelines – Automatyzacja Przepływu Pracy | [lecture_04](lectures-PL/lecture_04_ml_pipelines.md) |
| 5 | Wdrażanie i Serwowanie Modeli ML | [lecture_05](lectures-PL/lecture_05_model_serving.md) |
| 6 | Monitoring Modeli ML w Produkcji | [lecture_06](lectures-PL/lecture_06_monitoring.md) |
| 7 | CI/CD dla Machine Learning | [lecture_07](lectures-PL/lecture_07_cicd_dla_ml.md) |
| 8 | Skalowalność, Bezpieczeństwo i Optymalizacja Kosztów | [lecture_08](lectures-PL/lecture_08_skalowalnosc_i_bezpieczenstwo.md) |

---

## Część praktyczna

### Laboratoria

Materiały są dostępne w dwóch wariantach: **9 h** (3 spotkania po 3 h laboratorium + 3 h projektu) oraz **15 h** (5 spotkań w tym samym układzie). Wybierzcie wariant zgodny z planem zajęć i używajcie jego stron startowych: [ścieżka 9 h — bloki 1–3](labs-9-hours-PL/BLOK_1_00_START.md) · [ścieżka 15 h — blok 1](labs-15-hours-PL/BLOK_1_00_START.md), [blok 2](labs-15-hours-PL/BLOK_2_00_START.md), [blok 3](labs-15-hours-PL/BLOK_3_00_START.md), [blok 4](labs-15-hours-PL/BLOK_4_00_START.md), [blok 5](labs-15-hours-PL/BLOK_5_00_START.md). Pełne opisy laboratoriów są materiałem referencyjnym; checklisty danego `BLOK_*` określają minimum.

| # | Temat | Plik | Poziom |
|---|-------|------|--------|
| 1 | Środowisko MLOps i Wersjonowanie Kodu | [lab_01](labs-15-hours-PL/lab_01_srodowisko_i_git.md) | Podstawowy |
| 2 | Śledzenie Eksperymentów z MLflow | [lab_02](labs-15-hours-PL/lab_02_mlflow_tracking.md) | Podstawowy–Średni |
| 3 | Walidacja Danych i Feature Store | [lab_03](labs-15-hours-PL/lab_03_walidacja_danych.md) | Średni |
| 4 | REST API i Serwowanie Modelu ML | [lab_04](labs-15-hours-PL/lab_04_rest_api_serwowanie.md) | Średni |
| 5 | Monitoring Modelu i Wykrywanie Dryfu | [lab_05](labs-15-hours-PL/lab_05_monitoring_dryft.md) | Średni–Zaawansowany |
| 6 | Budowanie ML Pipeline z Kubeflow Pipelines | [lab_06](labs-15-hours-PL/lab_06_ml_pipeline_kfp.md) | Zaawansowany |
| 7 | CI/CD dla ML z GitHub Actions | [lab_07](labs-15-hours-PL/lab_07_cicd_github_actions.md) | Zaawansowany |

### English version

| # | Lecture | Lab |
|---|---------|-----|
| 0 | – | [00_virtual_machine_setup](labs-EN/00_virtual_machine_setup.md) |
| 1 | [Introduction to MLOps](lectures-EN/lecture_01_introduction_to_mlops.md) | [lab_01](labs-EN/lab_01_environment_and_git.md) |
| 2 | [Data Engineering](lectures-EN/lecture_02_data_engineering.md) | [lab_02](labs-EN/lab_02_mlflow_tracking.md) |
| 3 | [Experimentation and Tracking](lectures-EN/lecture_03_experimentation_and_tracking.md) | [lab_03](labs-EN/lab_03_data_validation.md) |
| 4 | [ML Pipelines](lectures-EN/lecture_04_ml_pipelines.md) | [lab_04](labs-EN/lab_04_rest_api_serving.md) |
| 5 | [Model Serving](lectures-EN/lecture_05_model_serving.md) | [lab_05](labs-EN/lab_05_monitoring_drift.md) |
| 6 | [Monitoring](lectures-EN/lecture_06_monitoring.md) | [lab_06](labs-EN/lab_06_ml_pipeline_kfp.md) |
| 7 | [CI/CD for ML](lectures-EN/lecture_07_cicd_for_ml.md) | [lab_07](labs-EN/lab_07_cicd_github_actions.md) |
| 8 | [Scalability and Security](lectures-EN/lecture_08_scalability_and_security.md) | – |

Detailed tables of contents: [lectures-EN/README.md](lectures-EN/README.md) · [labs-EN/README.md](labs-EN/README.md). Lecture demo scripts: [lectures-EN/scripts](lectures-EN/scripts/README.md).

### Projekt końcowy (równolegle)

| Element | Opis | Plik |
|---|---|---|
| Projekt końcowy — 9 h | Skondensowany projekt realizowany równolegle z trzema blokami | [project_guide](project-9-hours/projekt_koncowy_przewodnik.md) |
| Projekt końcowy — 15 h | Rozszerzony projekt: pięć faz od baseline'u po KFP/CI | [project_guide](project-15-hours/projekt_koncowy.md) |

---

## Mapa tematyczna

```mermaid
graph TB
    subgraph "Wykłady (teoria)"
        W1[W1: Wprowadzenie\ndo MLOps]
        W2[W2: Inżynieria\nDanych]
        W3[W3: Eksperymentowanie\ni Tracking]
        W4[W4: ML Pipelines]
        W5[W5: Model Serving]
        W6[W6: Monitoring]
        W7[W7: CI/CD dla ML]
        W8[W8: Skalowalność\ni Bezpieczeństwo]
    end

    subgraph "Laboratoria (praktyka)"
        L1[L1: Środowisko\ni Git/DVC]
        L2[L2: MLflow\nTracking]
        L3[L3: Walidacja\ni Feature Store]
        L4[L4: REST API\ni Docker]
        L5[L5: Monitoring\ni Drift]
        L6[L6: KFP\nPipelines]
        L7[L7: CI/CD\nGitHub Actions]
    end

    subgraph "Projekt (równolegle)"
        P0[P: Projekt\nKońcowy]
    end

    W1 --> L1
    W2 --> L3
    W3 --> L2
    W4 --> L6
    W5 --> L4
    W6 --> L5
    W7 --> L7
    L1 --> P0
    L2 --> P0
    L3 --> P0
    L4 --> P0
    L5 --> P0
    L6 --> P0
    L7 --> P0
```

---

## Wymagania techniczne

### Środowisko
- Python 3.11+
- Git 2.40+
- Docker 24+

### Główne biblioteki

```bash
python -m pip install -r requirements.txt
```

Ręczna instalacja (alternatywnie):

```bash
python -m pip install \
    scikit-learn pandas numpy matplotlib \
    mlflow dvc \
    fastapi uvicorn pydantic \
    kfp \
    prometheus-client \
    pytest ruff pre-commit \
    scipy joblib pyarrow
```

### Narzędzia zewnętrzne
- [MLflow](https://mlflow.org/) – śledzenie eksperymentów
- [DVC](https://dvc.org/) – wersjonowanie danych
- [Kubeflow Pipelines](https://www.kubeflow.org/docs/components/pipelines/) – orkiestracja ML
- [Prometheus](https://prometheus.io/) + [Grafana](https://grafana.com/) – monitoring
- [GitHub Actions](https://github.com/features/actions) – CI/CD

---

## Szybki start

```bash
# Klonowanie repozytorium
git clone https://github.com/TWOJ_LOGIN/materials-about-MLOps.git
cd materials-about-MLOps

# Przeglądanie wykładów
ls lectures/

# Przeglądanie laboratoriów
ls labs/

# Zacznij od Lab 1
cat labs/lab_01_srodowisko_i_git.md
```

---

## Program przedmiotu

Szczegółowy program znajduje się w pliku [SYLLABUS.md](SYLLABUS.md).

### Rozkład godzinowy
- **Wykłady:** 8 × 2h = 16h
- **Laboratoria:** 7 × 2h = 14h
- **Projekt:** 2h konsultacji + praca własna (realizacja równoległa)

### Tematy wykładów

| Wykład | Temat | Kluczowe pojęcia |
|--------|-------|-----------------|
| W1 | Wprowadzenie do MLOps | MLOps vs DevOps, cykl życia ML, poziomy dojrzałości |
| W2 | Inżynieria Danych | Data Lake, ETL/ELT, Feature Store, DVC, Parquet |
| W3 | Eksperymentowanie | MLflow, Optuna, hyperparameter tuning, reproducibility |
| W4 | ML Pipelines | KFP, DAG, komponenty, caching, Airflow |
| W5 | Model Serving | REST API, FastAPI, Docker, canary/blue-green, batch |
| W6 | Monitoring | Data drift, PSI, KS test, Prometheus, auto-retraining |
| W7 | CI/CD dla ML | GitHub Actions, quality gates, testing ML code |
| W8 | Skalowalność | Kubernetes HPA, quantization, distillation, koszty |

### Tematy laboratoriów

| Lab | Temat | Narzędzia |
|-----|-------|-----------|
| L1 | Środowisko i wersjonowanie | Git, DVC, pytest, pre-commit |
| L2 | Śledzenie eksperymentów | MLflow, scikit-learn, Optuna |
| L3 | Walidacja i Feature Store | Great Expectations, własny Feature Store |
| L4 | REST API i Docker | FastAPI, Pydantic, Docker, httpx |
| L5 | Monitoring i drift | KS test, PSI, Prometheus, Grafana |
| L6 | ML Pipeline KFP | Kubeflow Pipelines SDK v2 |
| L7 | CI/CD | GitHub Actions, quality gates, branching |

### Ścieżka projektowa

| Etap | Kiedy | Zakres |
|------|-------|--------|
| P1 | Równolegle z L1–L2 | Wybór problemu i karta projektu |
| P2 | Równolegle z L3–L5 | Implementacja komponentów systemu MLOps |
| P3 | Równolegle z L6–L7 | Integracja end-to-end, CI/CD i dokumentacja |
| P4 | Końcówka semestru | Prezentacja i oddanie raportu |

---

## Architektura referencyjna systemu MLOps

```mermaid
graph TB
    subgraph "Warstwa Danych"
        DS[Źródła danych] --> DL[Data Lake\nParquet/DVC]
        DL --> FS[Feature Store]
    end

    subgraph "Platforma ML"
        FS --> EXP[Experiment\nTracking MLflow]
        EXP --> PIPE[ML Pipeline\nKFP/DVC]
        PIPE --> REG[Model Registry\nMLflow]
    end

    subgraph "Serwowanie"
        REG --> API[REST API\nFastAPI + Docker]
        REG --> BATCH[Batch Scoring]
    end

    subgraph "Observability"
        API --> MON[Monitoring\nPrometheus + Grafana]
        MON -->|drift alert| PIPE
    end

    subgraph "CI/CD"
        GIT[GitHub] --> CI[GitHub Actions\nCI Pipeline]
        CI -->|quality gate| REG
        CI --> API
    end
```

---

## Licencja

Materiały udostępnione na licencji [MIT](LICENSE).
