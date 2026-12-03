# FILE: dags/retraining_pipeline.py
"""Scheduled retraining for the Rossmann sales forecaster.

Flow: rebuild the training table with dbt -> retrain -> promote the best run to
production -> reload the serving model -> report drift.

Daily sales arrive through rossmann_daily_ingest, which keeps the dbt marts
current. Rebuilding train_cleaned here, rather than daily, means a week of new
days reaches the model in one step and every data test on the training table
runs before the model sees it.

Every project import is inside the task callables. A module-level import of
sklearn or sqlalchemy means a dependency problem makes the DAG file fail to
parse, and the DAG then silently disappears from the Airflow UI instead of
reporting an error.
"""

import os
import sys
from datetime import datetime, timedelta

from airflow import DAG
from airflow.operators.python import PythonOperator

# Add src to path so Airflow can find the project modules. This must point
# outside /opt/airflow/dags: Airflow scans that directory for DAG files, so
# mounting src inside it makes Airflow try to parse every project module as a
# DAG and report import errors.
sys.path.append(os.getenv("ROSSMANN_SRC", "/opt/airflow/src"))


def build_training_table(**context):
    """Rebuild train_cleaned and everything it depends on; data tests gate it."""
    from scripts.incremental import run_dbt

    run_dbt("build", select=["+train_cleaned"])
    return {"status": "built", "ds": context["ds"]}


def retrain_model(**context):
    """Retrain the forecaster and return a JSON-serializable summary for XCom."""
    from scripts.train_model import train

    train(
        # These now map onto HistGradientBoosting's max_iter and max_leaf_nodes.
        # 600 rounds is what the measured MAE plateau needs; 50 was a
        # RandomForest default and underfits this estimator badly. See the
        # comment in scripts/train_model.py for the size/accuracy tradeoff.
        n_estimators=int(os.getenv("ROSSMANN_N_ESTIMATORS", "600")),
        max_depth=int(os.getenv("ROSSMANN_MAX_DEPTH", "7")),
    )
    return {"status": "trained", "ds": context["ds"]}


def promote_model(**context):
    """Copy the best MLflow run's model into the serving location.

    Training logs every run to MLflow; promotion is what decides which one is
    actually served. Keeping them separate means a bad run cannot reach
    production just by finishing.
    """
    from scripts.promote_model import promote_best_model

    promote_best_model()
    return {"status": "promoted"}


def reload_serving_model(**context):
    """Tell the serving API to pick up the promoted model.

    Best-effort by design: if the API is not running (for example when only the
    DAG is being exercised) the task logs that and succeeds. The point is to
    make the retrain -> serve handoff visible in the DAG graph and to fail
    loudly when the API is reachable but rejects the new weights.
    """
    import json
    import urllib.error
    import urllib.request

    url = os.getenv(
        "ROSSMANN_API_RELOAD_URL", "http://host.docker.internal:8002/admin/reload-model"
    )

    try:
        request = urllib.request.Request(url, method="POST", data=b"")
        # The serving API enforces X-API-Key on /admin/reload-model. Without
        # this header the call returns 401, which is not in the skip list
        # below, so the task raised and the whole DAG failed.
        api_key = os.getenv("API_KEY")
        if api_key:
            request.add_header("X-API-Key", api_key)
        with urllib.request.urlopen(request, timeout=30) as response:
            payload = json.loads(response.read().decode())
        return {"status": "reloaded", "response": payload}
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode()[:200]
        if exc.code in (403, 404):
            # Reload is disabled or not implemented, not broken.
            return {"status": "skipped", "reason": f"HTTP {exc.code}: {detail}"}
        raise RuntimeError(f"API rejected the reload ({exc.code}): {detail}") from exc
    except urllib.error.URLError as exc:
        return {"status": "skipped", "reason": f"API unreachable: {exc.reason}"}


def report_drift(**context):
    """Read the serving API's drift state so the run records it."""
    import json
    import urllib.error
    import urllib.request

    url = os.getenv("ROSSMANN_DRIFT_URL", "http://host.docker.internal:8002/drift")

    # /drift enforces X-API-Key. Without the header this returned 401, which the
    # handler below swallowed as "skipped" — so a run that recorded no drift
    # state at all looked exactly like one that recorded it.
    request = urllib.request.Request(url)
    api_key = os.getenv("API_KEY")
    if api_key:
        request.add_header("X-API-Key", api_key)

    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            payload = json.loads(response.read().decode())
        return {"status": "reported", "drift": payload}
    except urllib.error.HTTPError as exc:
        # A 401/403 means we were rejected, not that the API is absent. That is
        # a misconfiguration and must fail the run rather than pass silently.
        if exc.code in (401, 403):
            raise RuntimeError(
                f"drift endpoint rejected the request (HTTP {exc.code}). "
                "Check that API_KEY matches the serving API."
            ) from exc
        return {"status": "skipped", "reason": f"HTTP {exc.code}"}
    except urllib.error.URLError as exc:
        return {"status": "skipped", "reason": f"API unreachable: {exc.reason}"}


default_args = {
    "owner": "nishat",
    "retries": 1,
    "retry_delay": timedelta(minutes=5),
}

with DAG(
    dag_id="rossmann_continuous_learning",
    default_args=default_args,
    description="Weekly retraining + promotion + model reload + drift report",
    start_date=datetime(2026, 1, 1),
    schedule_interval="@weekly",
    catchup=False,
    tags=["rossmann", "mlops"],
) as dag:
    build_table_task = PythonOperator(
        task_id="build_training_table",
        python_callable=build_training_table,
    )

    train_task = PythonOperator(
        task_id="retrain_model",
        python_callable=retrain_model,
    )

    promote_task = PythonOperator(
        task_id="promote_best_model",
        python_callable=promote_model,
    )

    reload_task = PythonOperator(
        task_id="reload_serving_model",
        python_callable=reload_serving_model,
    )

    drift_task = PythonOperator(
        task_id="report_drift",
        python_callable=report_drift,
    )

    build_table_task >> train_task >> promote_task >> reload_task >> drift_task
