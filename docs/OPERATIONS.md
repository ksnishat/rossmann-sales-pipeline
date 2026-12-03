# Rossmann — Operations Reference

Setup, configuration and troubleshooting. The [README](../README.md) covers what the project is and how it scores.

## Running Tests
```bash
uv run --frozen --extra dev python -m pytest tests/ -v   # 136 passed, 8 deselected
```

The 8 skipped tests are integration tests that need the live docker stack. They
are excluded from CI (which has no model checkpoint or dataset) and run against
real services instead of an in-process `TestClient`:

```bash
./run_stack.sh
LIVE_STACK=1 pytest tests/test_integration_live.py -v   # 8 passed
```

They assert the API returns a positive forecast, that a missing required field
is rejected with 422, that Prometheus is actually scraping the API (not merely
healthy), and that MLflow, Grafana and MinIO are reachable.

### 1. Environment Setup
```bash
conda env create -f environments/rossmann-env.yml
conda activate rossmann-sales-env
```

### 2. Database Setup
```bash
docker compose up -d postgres
python src/scripts/load_data.py
pip install -r dbt/requirements.txt
make dbt-build-postgres
```

### 3. Run API and Dashboards
```bash
# Terminal 1: FastAPI
uvicorn src.app.api:app --reload --host 0.0.0.0 --port 8002

# Terminal 2: Plotly Dash
python -m src.dash_app.app

# Terminal 3: Streamlit (legacy)
streamlit run src/app/dashboard.py
```

## Dashboard Features (Plotly Dash)
The **Plotly Dash** dashboard includes 4 pages:

1. **Home** — Executive KPI overview with sales trends, store count, average sales
2. **Stores** — Interactive store comparison with filters, heatmap, and performance ranking
3. **Predict** — Sales prediction form with feature inputs and forecast visualization
4. **Metrics** — Model performance tracking with MLflow integration

Built with **Dash Bootstrap Components** for a responsive UI.

## Monitoring & Live Demo
```bash
./run_stack.sh                   # API + MLflow + MinIO + Prometheus + Grafana
python3 provision_dashboards.py rossmann   # datasource + dashboard
./verify_stack.sh                 # 7 checks, exit 0 when all pass
```

| Service | URL | Credentials |
|---------|-----|-------------|
| **FastAPI** | http://localhost:8002/docs | N/A |
| **Prometheus** | http://localhost:9092 | N/A |
| **Grafana** | http://localhost:3003 | `admin` / `admin` |
| **Plotly Dash** | http://localhost:8503 | N/A |
| **MLflow** | http://localhost:5003 | N/A |
| **PostgreSQL** | localhost:5433 | rossmann / changeme123 |

> **Running the stack:** `./run_stack.sh` starts this project's API, MLflow, MinIO, Prometheus and Grafana. Dashboard: `python -m src.dash_app.app` (port 8503). Airflow and the feature store run through `docker compose`. The four-project orchestrator is kept in the author's workspace and is not part of this repository.

### Exposed metrics
| Metric | Type | Meaning |
|--------|------|---------|
| `rossmann_requests_total` | counter | Requests, labelled by `endpoint` and `status` |
| `rossmann_prediction_latency_seconds` | histogram | Prediction latency |
| `rossmann_last_predicted_sales` | gauge | Most recent predicted sales value |
| `rossmann_model_loaded` | gauge | 1 when the model is loaded, 0 otherwise |
| `rossmann_predictions_total` | counter | Predictions, labelled by `source` (`model` / `fallback`) |
| `rossmann_feature_drift_psi` | gauge | PSI per input feature vs the training baseline |
| `rossmann_max_drift_psi` | gauge | Largest per-feature PSI in the current window |

### Drift detection
`GET /drift` reports the Population Stability Index between live request values
and the distribution the model was fitted on. The baseline is captured during
training into `models/drift_baseline.json`.

Only numeric features are tracked: PSI is defined on a continuous or ordinal
distribution, and the one-hot indicator columns are already represented by the
numeric features they derive from. Constant features are dropped because they
collapse the quantile bins and make PSI undefined.

### Scheduled retraining
`dags/retraining_pipeline.py` runs weekly: retrain → promote the best MLflow run
→ reload the serving model → report drift. Promotion is a separate step from
training so a bad run cannot reach production just by finishing.

Promotion only serves a model that belongs to the run it selected. The model
comes from the run's MLflow artifact, or from `models/candidate_model.pkl` only
when `models/candidate_model.json` names that same run. A run whose model cannot
be recovered is skipped, never stood in for by another run's file. Promotion
records the served run in `models/production_model.json` and will not replace it
with a run whose MAE is worse; pass `--force` to `promote_model.py` when the
evaluation window itself has changed.

Before this check, a best run without a logged artifact made promotion load
whatever `candidate_model.pkl` the *latest* run had written. Under the Random
Forest, that served MAE 1,589 while MLflow reported 876.
`tests/test_promote_model.py` rebuilds that scenario.

```bash
docker compose up -d postgres airflow-postgres airflow-webserver airflow-scheduler
docker exec rossmann_airflow_scheduler airflow dags unpause rossmann_continuous_learning
docker exec rossmann_airflow_scheduler airflow dags trigger rossmann_continuous_learning
```

Airflow UI: http://localhost:8083 (`admin` / `admin`).

The reload step calls `POST /admin/reload-model`, disabled unless
`ENABLE_MODEL_RELOAD=true`.

### Building the feature store
`train_model.py` reads `SELECT * FROM train_cleaned`. The dbt project builds it,
along with the staging views and the star-schema marts, after the raw tables
are loaded:

```bash
python src/scripts/load_data.py      # store table (and the legacy train table)
make dbt-build-postgres              # daily partitions -> raw.daily_sales -> dbt build
```

`make dbt-build-postgres` runs `src/scripts/backfill.py`: it extracts one
Parquet landing partition per day under `data/landing/`, replaces each day in
`raw.daily_sales`, then runs `dbt build` for the range. `make backfill-minio`
does the same with the landing zone in the stack's MinIO.

In the compose stack the `rossmann_daily_ingest` DAG does it one day at a time,
landing in `s3://landing/rossmann` on MinIO. The containers get
`ROSSMANN_S3_ENDPOINT` and the MinIO credentials, mount `./dbt` and
`./rossmann-store-sales`, and the Airflow image carries dbt in its own
virtualenv (`DBT_BIN`).

| Variable | Meaning | Default |
|---|---|---|
| `ROSSMANN_LANDING_DIR` | Landing zone: a folder or `s3://bucket/prefix` | `data/landing` |
| `ROSSMANN_S3_ENDPOINT` | S3 endpoint for MinIO; unset means AWS | unset |
| `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, `AWS_REGION` | S3 credentials | — / — / `us-east-1` |

The `docker` target reads `POSTGRES_HOST`, `POSTGRES_PORT`, `POSTGRES_USER`,
`POSTGRES_PASSWORD` and `POSTGRES_DB`, defaulting to the compose values. The
`dev` target (the default) uses a local DuckDB file and reads the CSVs in
`rossmann-store-sales/` directly, so no database is needed.

`src/scripts/build_feature_store.py` is the pandas version dbt replaced. It is
kept because `tests/test_dbt_parity.py` compares the two.

## Project Structure
```plaintext
rossmann-sales-pipeline/
├── dags/
├── docs/
├── helm-chart/
├── infrastructure/
├── k8s/
├── src/
│   ├── app/
│   ├── dash_app/
│   ├── scripts/
│   ├── auth.py
│   ├── ratelimit.py
│   ├── retry.py
│   ├── uploads.py
│   └── versioning.py
├── terraform/
├── tests/
├── docker-compose.yml
├── Dockerfile
├── Dockerfile.serve
├── dvc.yaml
├── load_test.py
├── Makefile
├── params.yaml
├── provision_dashboards.py
├── pyproject.toml
├── README.md
├── requirements-serve.txt
├── run_stack.sh
├── uv.lock
└── verify_stack.sh
```

## Troubleshooting
| Issue | Solution |
|-------|----------|
| **Database connection failed** | Check PostgreSQL container is running: `docker compose ps postgres` |
| **Model not loaded in API** | Verify `models/model.pkl` exists; the API falls back to a heuristic and reports `source="fallback"` in metrics |
| **`AttributeError: 'X' object has no attribute 'dict'`** | Fixed in this commit — Pydantic v2 uses `model_dump()` |
| **Dash dashboard not loading** | Check port 8503 is not in use; verify `src/dash_app/app.py` imports |
| **MLflow UI not accessible** | Ensure the MLflow container has the correct artifact store configuration |
| **Prediction errors** | Check the input feature schema matches the training features exactly |
| **Grafana shows "No data"** | The provisioning or dashboards directory is not mounted, or Grafana is not on the `mlops-stack` network so it cannot resolve `prom_<project>` | Run `python3 provision_dashboards.py` — it reports which of the two it is |
| **Pods crash on K8s** | Increase resource limits in `helm-chart/values.yaml`; check PVC binding |
| **GitHub Actions failing** | Verify secrets (`GITHUB_TOKEN`, `KUBE_CONFIG_DATA`) are configured |
