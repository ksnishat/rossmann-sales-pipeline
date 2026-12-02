"""Promote the best trained model to the serving location.

Promotion guarantees two things:

1. **The served model is the run whose metrics are reported.** A run's model
   comes from its MLflow artifact, or from the local candidate file only when
   that file's sidecar names the same run. Previously the fallback loaded
   ``candidate_model.pkl`` unconditionally. That file always holds the *most
   recent* run, so when the best run (MAE 876) had no logged artifact, the
   latest run (50 trees, depth 10, MAE 1,589) was served under the best run's
   numbers.
2. **A worse model never replaces a better one.** ``production_model.json``
   records the promoted run and its metrics. A run with a higher MAE does not
   overwrite it unless ``force=True``. Use ``force`` when the evaluation data
   itself has changed, because MAE on a different test window is not comparable.
"""

import json
import os
from typing import Any, Optional

import joblib
import mlflow
import mlflow.sklearn

EXPERIMENT = "rossmann_sales"
CANDIDATE_MODEL = "candidate_model.pkl"
CANDIDATE_META = "candidate_model.json"
PRODUCTION_MODEL = "production_model.pkl"
PRODUCTION_META = "production_model.json"
METRIC_KEYS = ("mae", "rmse", "r2")
PARAM_KEYS = ("n_estimators", "max_depth", "random_state", "split")


def _read_json(path: str) -> Optional[dict]:
    if not os.path.exists(path):
        return None
    with open(path) as fh:
        return json.load(fh)


def _load_run_model(run, model_dir: str) -> tuple[Optional[Any], str]:
    """Return ``(model, source)`` for a run, or ``(None, reason)``."""
    run_id = run.info.run_id
    try:
        return mlflow.sklearn.load_model(f"runs:/{run_id}/model"), "mlflow artifact"
    except Exception as e:  # noqa: BLE001 - the run may have no artifacts
        artifact_error = str(e).splitlines()[0][:120]

    candidate = _read_json(os.path.join(model_dir, CANDIDATE_META))
    candidate_path = os.path.join(model_dir, CANDIDATE_MODEL)
    if candidate and candidate.get("run_id") == run_id and os.path.exists(candidate_path):
        return joblib.load(candidate_path), CANDIDATE_MODEL

    owner = candidate.get("run_id") if candidate else "no recorded run"
    return None, (
        f"no MLflow artifact ({artifact_error}) and {CANDIDATE_MODEL} belongs to "
        f"{owner}, not this run"
    )


def promote_best_model(
    model_dir: Optional[str] = None,
    force: bool = False,
    max_runs: int = 50,
) -> str:
    """Copy the best recoverable run's model into the serving location.

    Runs are tried in order of test MAE. A run whose model cannot be recovered
    is skipped with a message. It is never stood in for by another run's model.

    Returns the path of the production model.
    """
    model_dir = model_dir or os.getenv("ROSSMANN_MODEL_DIR", "models")
    os.makedirs(model_dir, exist_ok=True)
    target = os.path.join(model_dir, PRODUCTION_MODEL)
    meta_path = os.path.join(model_dir, PRODUCTION_META)

    mlflow.set_experiment(EXPERIMENT)
    client = mlflow.tracking.MlflowClient()
    experiment = client.get_experiment_by_name(EXPERIMENT)
    runs = client.search_runs(
        experiment_ids=[experiment.experiment_id],
        filter_string="metrics.mae > 0",
        order_by=["metrics.mae ASC"],
        max_results=max_runs,
    )
    if not runs:
        raise RuntimeError("No MLflow runs with an MAE found; train a model before promoting")

    model = best_run = None
    for run in runs:
        model, source = _load_run_model(run, model_dir)
        if model is not None:
            best_run = run
            break
        print(f"Skipping run {run.info.run_id} (MAE {run.data.metrics['mae']:.2f}): {source}")
    if best_run is None:
        raise RuntimeError(
            f"None of the {len(runs)} best runs has a recoverable model. "
            "Retrain so the run logs its model, then promote again."
        )

    run_id = best_run.info.run_id
    mae = best_run.data.metrics["mae"]

    # Never replace a better production model unless asked to.
    current = _read_json(meta_path)
    if (
        not force
        and current is not None
        and os.path.exists(target)
        and current.get("run_id") != run_id
        and current.get("mae") is not None
        and current["mae"] <= mae
    ):
        print(
            f"Keeping production run {current['run_id']} (MAE {current['mae']:.2f}); "
            f"best recoverable run {run_id} is not better (MAE {mae:.2f}). "
            "Pass force=True if the evaluation data has changed."
        )
        return target

    print(f"Promoting run {run_id} (MAE {mae:.2f}) from {source}")
    joblib.dump(model, target)

    # The API builds its input frame from this list, so it must come from the
    # promoted model itself, not from SQL or a previous run.
    try:
        features = model.feature_names_in_.tolist()
        joblib.dump(features, os.path.join(model_dir, "model_columns.pkl"))
        print(f"Schema saved: model expects {len(features)} columns.")
    except AttributeError:
        print("Warning: model has no feature_names_in_; model_columns.pkl not updated.")

    meta = {
        "run_id": run_id,
        "source": source,
        **{k: best_run.data.metrics[k] for k in METRIC_KEYS if k in best_run.data.metrics},
        "params": {k: best_run.data.params[k] for k in PARAM_KEYS if k in best_run.data.params},
    }
    with open(meta_path, "w") as fh:
        json.dump(meta, fh, indent=2)
    print(f"Promoted model written to {target}; metadata in {meta_path}")
    return target


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--force",
        action="store_true",
        help="promote even if the current production model has a lower MAE",
    )
    promote_best_model(force=parser.parse_args().force)
