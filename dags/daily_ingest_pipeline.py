# FILE: dags/daily_ingest_pipeline.py
"""Daily incremental ingest for Rossmann sales.

One run per logical date (``ds``): extract that day's partition from the
source system -> replace it in ``raw.daily_sales`` -> rebuild only that date in
the dbt marts. Every task is idempotent, so a failed run can be cleared and
rerun, and history is filled with Airflow's own backfill::

    airflow dags backfill rossmann_daily_ingest -s 2015-07-01 -e 2015-07-31

``catchup=True`` with the Kaggle date range means unpausing the DAG backfills
the full 942 days, one at a time (``max_active_runs=1`` keeps the warehouse
writes in date order). For a one-shot rebuild, src/scripts/backfill.py does
the same steps for a whole range in a single pass.

The training table is not rebuilt here; the weekly retraining DAG rebuilds
it before training. Data tests that span the training table are therefore
skipped in daily runs (``--indirect-selection cautious``).

Project imports stay inside the callables so a dependency problem shows up as
a task failure, not as a DAG that silently fails to parse.
"""

import os
import sys
from datetime import datetime, timedelta

from airflow import DAG
from airflow.operators.python import PythonOperator

sys.path.append(os.getenv("ROSSMANN_SRC", "/opt/airflow/src"))

SOURCE_CSV = os.getenv("ROSSMANN_SOURCE_CSV", "/opt/airflow/source/train.csv")
LANDING_DIR = os.getenv("ROSSMANN_LANDING_DIR", "/opt/airflow/landing")


def extract_partition(ds, **_):
    from scripts.incremental import extract_partitions

    rows = extract_partitions(SOURCE_CSV, LANDING_DIR, ds, ds)
    return {"date": ds, "rows": sum(rows.values())}


def load_partition(ds, **_):
    from scripts.incremental import load_partitions

    rows = load_partitions(os.environ["DATABASE_URL"], LANDING_DIR, ds, ds)
    return {"date": ds, "rows": sum(rows.values())}


def transform_partition(ds, **_):
    from scripts.incremental import DAILY_EXTRA_ARGS, DAILY_SELECT, run_dbt

    run_dbt("build", ds, ds, select=DAILY_SELECT, extra_args=DAILY_EXTRA_ARGS)
    return {"date": ds, "select": DAILY_SELECT}


default_args = {
    "owner": "nishat",
    "retries": 2,
    "retry_delay": timedelta(minutes=5),
}

with DAG(
    dag_id="rossmann_daily_ingest",
    default_args=default_args,
    description="Daily partition: extract -> idempotent load -> incremental dbt build",
    start_date=datetime(2013, 1, 1),
    end_date=datetime(2015, 7, 31),  # the Kaggle export's last day
    schedule_interval="@daily",
    catchup=True,
    max_active_runs=1,
    tags=["rossmann", "data-engineering", "dbt"],
) as dag:
    extract = PythonOperator(task_id="extract_partition", python_callable=extract_partition)
    load = PythonOperator(task_id="load_partition", python_callable=load_partition)
    transform = PythonOperator(task_id="dbt_build_partition", python_callable=transform_partition)

    extract >> load >> transform
