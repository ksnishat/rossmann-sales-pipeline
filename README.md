# Rossmann Sales Prediction Pipeline

![GitHub Repo stars](https://img.shields.io/github/stars/ksnishat/rossmann-sales-pipeline?style=social)
![GitHub last commit](https://img.shields.io/github/last-commit/ksnishat/rossmann-sales-pipeline)
![Python](https://img.shields.io/badge/Python-3.10-00599C?style=flat&logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/Backend-FastAPI-009688?style=flat&logo=fastapi&logoColor=white)
![Streamlit](https://img.shields.io/badge/Frontend-Streamlit-FF4B4B?style=flat&logo=streamlit&logoColor=white)
![Plotly Dash](https://img.shields.io/badge/Dashboard-Plotly%20Dash-3F4F75?style=flat&logo=plotly)
![MLflow](https://img.shields.io/badge/MLflow-Tracking-0171B9?style=flat&logo=mlflow&logoColor=white)
![PostgreSQL](https://img.shields.io/badge/Database-PostgreSQL-336791?style=flat&logo=postgresql&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-Compose-2496ED?style=flat&logo=docker&logoColor=white)
![Kubernetes](https://img.shields.io/badge/K8s-Deployment-326CE5?style=flat&logo=kubernetes)
![Helm](https://img.shields.io/badge/Helm-Charts-0F1689?style=flat&logo=helm)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-F7931E?style=flat&logo=scikitlearn&logoColor=white)
![GitHub Actions](https://img.shields.io/badge/CI%2FCD-GitHub_Actions-2088FF?style=flat&logo=githubactions)
![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)
![OS: Linux](https://img.shields.io/badge/OS-Linux-2F2F2F?style=flat)

---

An **end-to-end Machine Learning solution** to predict **daily sales** for Rossmann drug stores. This project implements a complete **MLOps pipeline**, including data extraction, experiment tracking, model deployment via REST API, and a professional multi-page dashboard built with **Plotly Dash** (modern alternative to Streamlit for German enterprise market).

---

**At a glance** — MAE **796.33** · R² **0.851** · dbt star schema with 36 data tests · idempotent daily loads into a Parquet landing zone on MinIO · 145 unit tests · 14 CI jobs · HistGradientBoosting + MLflow + Plotly Dash

### What it does

- **Data modelling:** a **dbt** project turns the raw files into a star schema (`fact_daily_sales`, `dim_store`, `dim_date`) and the model's training table, with 36 data tests gating every build. Sales arrive as daily partitions loaded by an Airflow DAG; every step is idempotent and the fact table is built incrementally. Runs on DuckDB locally and in CI, and on the compose Postgres. See [Data model](#data-model-dbt) and [Incremental loads](#incremental-daily-loads).
- **Machine Learning:** Histogram gradient boosting (`HistGradientBoostingRegressor`) trained on store, promotion, and competitor data. Chosen over a random forest because it separates stores at 9 MB instead of 682 MB; see the model comparison below.
- **Experiment Tracking:** Uses **MLflow** to track model metrics and parameters.
- **Backend API:** Served using **FastAPI** for real-time predictions with health checks and Prometheus metrics.
- **Multi-page Dashboard:** Interactive UI built with **Plotly Dash** and **Dash Bootstrap Components** for enterprise-grade visualization.
- **Containerization:** Fully Dockerized for easy deployment with **Docker Compose**.
- **Database:** **PostgreSQL** integration for raw data storage and feature store.
- **Production Ready:** Kubernetes and Helm charts for scalable deployment.
- **CI/CD Pipeline:** GitHub Actions for automated testing, building, and deployment.

### Architecture

```mermaid
flowchart LR
    RAW["Raw sales<br/>CSV + PostgreSQL"] --> FEAT["dbt staging<br/>typed + renamed"]
    FEAT --> MARTS["dbt marts<br/>fact_daily_sales<br/>dim_store, dim_date"]
    MARTS --> STORE["dbt ML layer<br/>train_cleaned"]
    STORE --> RF["Gradient boosting<br/>HistGradientBoosting"]
    RF --> MLflow["MLflow<br/>runs + metrics"]
    MLflow --> PROMOTE["Promotion<br/>best run by MAE"]
    PROMOTE --> API["FastAPI<br/>/predict"]
    API --> DASH["Plotly Dash<br/>4-page BI dashboard"]
    API --> Prom["Prometheus"]
    Prom --> Graf["Grafana"]
    API --> CI["CI: image build<br/>+ serve assertion"]

    classDef data fill:#e3f2fd,stroke:#1565c0,stroke-width:1px,color:#0d47a1
    classDef train fill:#fff3e0,stroke:#e65100,stroke-width:1px,color:#bf360c
    classDef track fill:#f3e5f5,stroke:#6a1b9a,stroke-width:1px,color:#4a148c
    classDef serve fill:#e8f5e9,stroke:#2e7d32,stroke-width:1px,color:#1b5e20
    classDef observe fill:#eceff1,stroke:#37474f,stroke-width:1px,color:#263238
    classDef gate fill:#fffde7,stroke:#f9a825,stroke-width:1px,color:#f57f17

    class RAW,FEAT,MARTS,STORE data
    class RF train
    class MLflow,PROMOTE track
    class API,DASH serve
    class Prom,Graf observe
    class CI gate
```
No LLM in this project, so the request path is short: the model is a
scikit-learn `HistGradientBoostingRegressor` loaded once at startup.

```mermaid
sequenceDiagram
    participant C as Client
    participant A as FastAPI
    participant M as HistGB model

    C->>A: POST /predict (8 fields)
    A->>A: validate schema (Pydantic v2)
    A->>A: build feature row from model_columns.pkl
    A->>M: predict
    M-->>A: daily sales in EUR
    A->>A: update Prometheus gauges
    A-->>C: predicted_sales, model_version
```

### Data model (dbt)

`dbt/` holds the transformation layer. Raw data is read as text and typed once,
in staging; the marts form a star schema; the ML layer builds the exact table
`train_model.py` reads.

```mermaid
erDiagram
    dim_store ||--o{ fact_daily_sales : store_id
    dim_date  ||--o{ fact_daily_sales : "date_day = sales_date"
    fact_daily_sales {
        int store_id
        date sales_date
        int sales
        int customers
        float sales_per_customer
        bool is_open
        bool is_promo
        bool is_state_holiday
    }
    dim_store {
        int store_id
        text store_type
        text assortment
        float competition_distance_m
        bool has_nearby_competitor
        date competition_open_since
        bool has_promo2
    }
    dim_date {
        date date_day
        int year
        int month
        int iso_week
        int iso_day_of_week
        bool is_weekend
    }
```

| Layer | Models | Materialised as |
|---|---|---|
| Staging | `stg_sales` (from the daily landing table), `stg_stores`: typed, renamed, nothing dropped | views in `staging` |
| Marts | `fact_daily_sales` (grain: store × day, closed days kept; **incremental**), `dim_store`, `dim_date` | tables in `marts` |
| ML | `train_cleaned`: open days with sales, Kaggle column names, NULL competition distance filled with a sentinel | table in the target schema |

**Data tests (36)** run on every build and fail it: unique and not-null keys,
the store × day grain, relationships from the fact to both dimensions, accepted
values for holiday, store type and assortment codes, non-negative sales and
customers, and five singular tests: no sales on closed days, no gaps in the
calendar, Kaggle's `DayOfWeek` equals the ISO weekday, every row sits in its own
day's partition, and the training table neither drops nor duplicates a fact row.

**Parity with the old pipeline.** `train_cleaned` replaces
`src/scripts/build_feature_store.py`. On the full Kaggle data the two produce
the same 844,338 rows, column for column, and the production model scores
MAE 796.36 on the dbt-built holdout. `tests/test_dbt_parity.py` repeats the
comparison on a synthetic fixture in CI, so a change to the SQL that alters the
training data fails the build.

```bash
pip install -r dbt/requirements.txt
make dbt-build            # backfill the full Kaggle history into DuckDB
make dbt-build-fixture    # the synthetic fixture CI uses
make dbt-build-postgres   # compose Postgres; writes train_cleaned for training
make dbt-docs             # documentation site with the lineage graph
```

The fixture (`dbt/fixtures/raw`) is generated by `tools/make_dbt_fixture.py`,
because the Kaggle data cannot be redistributed. It reproduces the awkward
parts of the real files: `StateHoliday` as both `0` and `"0"`, closed days, a
public holiday, and a store with no competition data.

### Incremental daily loads

Sales arrive one day at a time. `dags/daily_ingest_pipeline.py` runs once per
logical date, and every step can be rerun for the same date without changing
the result:

| Step | What it does | Why a rerun is safe |
|---|---|---|
| **Extract** | Writes the day's rows as Parquet to `<landing>/sales/sales_date=YYYY-MM-DD/part-0.parquet`, every column stored as text exactly as delivered. `<landing>` is a local folder or an S3 bucket (MinIO in the compose stack) | On disk: written to a temporary file and renamed. On S3: an object appears only once its upload completes. Never half a partition. A day with no rows gets an empty partition, so "nothing arrived" is not confused with "not extracted" |
| **Load** | Replaces that day in `raw.daily_sales`: delete the partition, insert the file | One transaction per range; a missing partition or a file holding another day's rows fails the task instead of loading the wrong thing |
| **Transform** | `dbt build` for that date only; `fact_daily_sales` is incremental with `delete+insert` keyed on the date | The date is overwritten as a whole, so a corrected partition replaces the old rows, including rows that were withdrawn |

Without explicit dates, an incremental run reprocesses the last 3 days
(`lookback_days`) to pick up late corrections. The weekly retraining DAG
rebuilds `train_cleaned` with dbt before it trains.

```bash
# Airflow: unpausing the DAG backfills the Kaggle range day by day
# (catchup=True, max_active_runs=1), or fill a window explicitly:
airflow dags backfill rossmann_daily_ingest -s 2015-07-01 -e 2015-07-31

# Without Airflow: the same steps for a whole range in one pass
python src/scripts/backfill.py                                  # full history
python src/scripts/backfill.py --start 2015-03-02 --end 2015-03-08  # reprocess a week
```

**The landing zone is a Hive-partitioned Parquet dataset**, so any engine can
query it directly and prune by date, without going through the warehouse:

```sql
-- DuckDB, straight from the landing zone (local path or s3://)
select count(*), sum(cast(Sales as int))
from read_parquet('data/landing/sales/*/*.parquet', hive_partitioning = true)
where sales_date between '2015-07-01' and '2015-07-31';
```

In the compose stack the DAG writes to `s3://landing/rossmann` in MinIO
(`ROSSMANN_S3_ENDPOINT=http://minio:9000`); the bucket is created on first
write. S3 access uses pyarrow's own filesystem, so there is no extra
dependency.

**Measured on the full history** (DuckDB warehouse, laptop):

| | |
|---|---|
| Backfill, local Parquet landing | 942 partitions, 1,017,209 rows in 25 s |
| Backfill, S3 landing (local S3 server) | same data in 74 s |
| Landing zone size | 18.7 MB of Parquet vs 38.1 MB of source CSV (51% smaller, with every column kept as text) |
| One-day rerun | 7 s, 0 duplicate store-days afterwards |
| Query one month straight from the zone | 0.04 s |
| Training table vs the pre-dbt pipeline | identical; production model MAE 796.36 |

The DAG was run under Airflow 2.9.3 (`airflow dags test`) for two dates and a
rerun of the first, with the landing zone both on disk and on S3. The first
attempt found a missing dependency in the daily dbt selection, since fixed.

`tests/test_incremental.py` checks the properties above on the fixture:
reruns change nothing, a corrected day (one value changed, one row withdrawn)
replaces only that day, a day-by-day build equals a full rebuild, a run touches
only its own dates (this test fails if the date filter is removed), and the
default lookback reprocesses only the last days. `tests/test_landing_s3.py`
runs extract and load against a local S3 server (moto, the same API MinIO
speaks): identical round trip, Hive layout in the bucket, idempotent loads that
record each row's `s3://` source, and a missing object failing the load.

### Verified results

Reproduced locally on an NVIDIA RTX 3050 Ti (4 GB).

| Metric | Value |
|--------|-------|
| Dataset | [Rossmann Store Sales](https://www.kaggle.com/c/rossmann-store-sales) (Kaggle) |
| Training rows | 844,338 |
| Stores | 1,115 |
| Model | `HistGradientBoostingRegressor` (600 rounds, 128 leaves) |
| Split | **Time-based** 80/20 (not random — see below) |
| **MAE** | **796.33** |
| **RMSE** | **1183.72** |
| **R²** | **0.8507** |
| Target | `Sales` (raw, no log transform) |
| Model size | 8.9 MB |
The previous model was a `RandomForestRegressor` with 50 trees at depth 10. It
scored MAE 876 but could not tell stores apart: with every other input held
constant it returned only **4 distinct values across all 1,115 stores**, and a
EUR 6,708 figure covered 443 of them. Correlation with each store's actual mean
sales was **0.049** — effectively no store-level signal, despite `Store` being
the third most important feature by impurity.

A forest expressive enough to separate 1,115 stores needs `max_depth=None` and
200 trees, which serialises to **682 MB** — too large to ship in a container.
`HistGradientBoostingRegressor` reaches the same accuracy at **8.9 MB**:

| Model | MAE | Size | Distinct store predictions | Correlation with actual |
|---|---|---|---|---|
| RandomForest, 50 trees, depth 10 | 876 | 4.6 MB | 4 / 1115 | 0.049 |
| RandomForest, 200 trees, depth None | 782 | 682 MB | 1041 / 1115 | 0.977 |
| **HistGradientBoosting, 600 rounds** | **796** | **8.9 MB** | **909 / 964** | **0.983** |

Measured through the live `/predict` endpoint, holding all other inputs constant
and varying only `Store`.
A random split leaks for this dataset: the same store appears in train and test
on adjacent days, so the model can memorise store-level patterns and the
reported error is optimistic. Sorting by date and holding out the last 20% is
the only honest evaluation for a forecasting task. The MAE is slightly higher
than a random split would give — that is the point.
Mean daily sales are ~5,700, so MAE 796 is roughly 14% error. The gap between
MAE and RMSE indicates a heavy-tailed error distribution: a small number of days
are badly wrong, almost certainly around holidays and the Christmas peak, which
the calendar features do not fully encode. The next step would be a
holiday-proximity feature and a separate model for the November–December window.

The Kaggle competition's winning solutions reach ~0.10 RMSPE using gradient
boosting plus extensive feature engineering (store-level history, holiday
proximity, promo decay). This baseline is a clean, reproducible reference
implementation — the value here is the *pipeline*, not the leaderboard rank.

### Why this matters in Germany

| Driver | How it applies |
|---|---|
| **HDE Retail 4.0** | Aligns with the German retail association's analytics roadmap |
| **Arbeitszeitgesetz** | Sales forecasts inform shift scheduling under working-time law |
| **Promotion ROI** | Quantifies promo lift — how dm, Rossmann and Müller compete |
| **GDPR / BDSG** | On-premise and Kubernetes deployment keeps sales data in-country |
| **Verpackungsgesetz** | Better forecasts reduce overstock and packaging waste |

### API

All endpoints except `/` and `/metrics` require `X-API-Key`.

| Method | Path | Limit | Purpose |
|--------|------|-------|---------|
| `GET` | `/` | none | Health: `model_loaded`, `auth_enabled` |
| `POST` | `/predict` | 60/min | Eight fields in, predicted daily sales in EUR |
| `GET` | `/drift` | 30/min | Drift state for sales features |
| `POST` | `/admin/reload-model` | 5/min | Reload the promoted model without a restart |
| `GET` | `/metrics` | none | Prometheus exposition |


### Quickstart

```bash
docker compose up -d postgres      # feature store lives in Postgres on :5433
uv sync --extra dev
uv run python src/scripts/load_data.py
pip install -r dbt/requirements.txt && make dbt-build-postgres   # builds train_cleaned
uv run python src/scripts/train_model.py
uv run uvicorn src.app.api:app --port 8002
curl -X POST http://localhost:8002/predict \
     -H "X-API-Key: demo-secret-key" -H "Content-Type: application/json" \
     -d '{"Store":1,"DayOfWeek":4,"Promo":1,"SchoolHoliday":0,
          "StoreType":"a","Assortment":"a","CompetitionDistance":1270.0,"Promo2":1}'
```

Database setup, dashboards and troubleshooting: **[docs/OPERATIONS.md](./docs/OPERATIONS.md)**.

### Stack

| Service | Port | | Service | Port |
|---|---|---|---|---|
| FastAPI | 8002 | | Prometheus | 9092 |
| Plotly Dash | 8503 | | Grafana | 3003 |
| MLflow | 5003 | | Postgres | 5433 |
| TLS proxy | 8445 | | MinIO | 9004 |


Run this project alone with `./run_stack.sh` (API, MLflow, MinIO, Prometheus, Grafana). Dashboard: `python -m src.dash_app.app` (port 8503). Airflow and the Postgres feature store run through `docker compose`. The four-project orchestrator used during development is kept in the author's workspace and is not part of this repository.

### Security

| Control | Implementation |
|---|---|
| Auth | `X-API-Key` via `secrets.compare_digest` (constant-time) |
| TLS | nginx reverse proxy, TLSv1.2/1.3 |
| Upload limits | `Content-Length` rejected before the body is read |
| Rate limits | Per-endpoint, 429 on breach |

**Not in place:** RBAC, a secret manager, multi-node HA, a soak test. The
systems are *production-shaped*, not production-grade.

### Tests and CI

| | |
|---|---|
| Unit tests | **145** (8 integration tests run against the live stack) |
| CI jobs | **14**: 3.10 + 3.11 matrix, ruff, mypy, Bandit, pip-audit, Trivy SARIF, Terraform validate, Docker build-and-serve, Helm deploy, README-count check, dbt build + parity |

## Roadmap

1. **Add holiday-proximity features.** The error is heavy-tailed (RMSE 1184 vs
   MAE 796), which points at holiday and peak days. Store-level aggregate
   features were tested and did not reduce MAE (781 → 782), so holidays are the
   next candidate.
2. **Serve quantiles, not a point.** Return P10 / P50 / P90 so a planner sees
   the uncertainty the single MAE figure hides.
3. **Read the landing zone with Spark.** The same daily aggregation as
   `fact_daily_sales`, run by PySpark over the Parquet zone, to compare the two
   engines on identical input.
4. **Stream the sales feed.** Sales arrive as a batch CSV. A Kafka topic feeding
   the feature store would cover the streaming gap that German Data Engineering
   postings name explicitly. None exists yet.
5. **Replace the single 80/20 split with a rolling-origin backtest**, so MAE is
   reported with a spread rather than as one number.

---

**Author** — Khaled Saifullah · [GitHub](https://github.com/ksnishat)
