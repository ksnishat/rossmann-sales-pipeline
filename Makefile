.PHONY: help install dev-install test lint format clean dvc-run dvc-repro dvc-push dvc-pull docker-build docker-up docker-down k8s-deploy k8s-undeploy stack stack-stop tls load-test dbt-build dbt-build-fixture dbt-build-postgres backfill-minio dbt-docs

## Show this help message
help:
	@echo "Rossmann Sales Pipeline - Available commands:"
	@echo ""
	@grep -E '^## ' $(MAKEFILE_LIST) | sed 's/## //' | column -t -s ':'

## Install production dependencies
install:
	pip install -r requirements.txt

## Install development dependencies
dev-install:
	pip install -r requirements.txt
	pip install pytest pytest-cov ruff mypy pre-commit

## Backfill the full Kaggle history into DuckDB: extract, load, dbt build
dbt-build:
	python src/scripts/backfill.py

## Backfill the small synthetic fixture (what CI runs)
dbt-build-fixture:
	python src/scripts/backfill.py --source dbt/fixtures/raw/train.csv \
		--landing data/landing-fixture --raw-dir dbt/fixtures/raw

## Backfill into the compose Postgres, writing train_cleaned for training
dbt-build-postgres:
	DBT_TARGET=docker python src/scripts/backfill.py \
		--warehouse postgresql+psycopg2://rossmann:changeme123@localhost:5433/rossmann

## Backfill with the landing zone in the stack's MinIO (localhost:9000)
backfill-minio:
	ROSSMANN_S3_ENDPOINT=http://localhost:9000 AWS_ACCESS_KEY_ID=minioadmin \
		AWS_SECRET_ACCESS_KEY=minioadmin python src/scripts/backfill.py \
		--landing s3://landing/rossmann

## dbt: generate and serve the documentation site with the lineage graph
dbt-docs:
	dbt docs generate --project-dir dbt --profiles-dir dbt
	dbt docs serve --project-dir dbt --profiles-dir dbt

## Run tests
test:
	python -m pytest tests/ -v --tb=short --maxfail=3

## Run tests with coverage
test-cov:
	python -m pytest tests/ -v --cov=src --cov-report=term-missing --cov-report=xml

## Lint with ruff
lint:
	ruff check src/ tests/

## Format code with ruff
format:
	ruff format src/ tests/

## Clean up generated files
clean:
	rm -rf __pycache__ .pytest_cache .ruff_cache
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true

## Run DVC pipeline (full)
dvc-run:
	dvc repro

## Reproduce DVC pipeline from scratch
dvc-repro:
	dvc repro --force

## Push data to DVC remote
dvc-push:
	dvc push

## Pull data from DVC remote
dvc-pull:
	dvc pull

## Build Docker image
docker-build:
	docker build -t rossmann/api:latest -f Dockerfile .

## Start all services with Docker Compose
docker-up:
	docker compose up -d

## Stop all services
docker-down:
	docker compose down

## Deploy to Kubernetes
k8s-deploy:
	helm install rossmann ./helm-chart

## Undeploy from Kubernetes
k8s-undeploy:
	helm uninstall rossmann

## Promote best model to production
promote:
	python src/scripts/promote_model.py

## Start the live stack (API, MLflow, MinIO, Prometheus, Grafana)
stack:
	./run_stack.sh

## Stop the live stack and its containers
stack-stop:
	@-pkill -f "run_api.py" 2>/dev/null || true
	@-docker rm -f prom_rossmann graf_rossmann minio_rossmann 2>/dev/null || true
	@echo "stopped"

## Start the HTTPS reverse proxy (self-signed, port 8445)
tls:
	./infrastructure/tls/start_tls_proxy.sh

## Run the load test against the live stack
load-test:
	python3 load_test.py --requests 60 --concurrency 6
