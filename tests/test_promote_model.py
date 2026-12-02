"""Tests for model promotion.

The bug these guard against: the best MLflow run (MAE 876) had no logged
artifact, so promotion fell back to ``candidate_model.pkl``. That file always
holds the most recent run, a 50-tree, depth-10 forest with MAE 1,589. It was
served while the README and MLflow reported 876. Nothing failed, because
nothing checked that the promoted file belonged to the promoted run.
"""

import json
import sys
from pathlib import Path

import joblib
import pandas as pd
import pytest

pytest.importorskip("mlflow")
import mlflow  # noqa: E402
import mlflow.sklearn  # noqa: E402
from sklearn.dummy import DummyRegressor  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from scripts import promote_model as pm  # noqa: E402

X = pd.DataFrame({"Store": [1, 2, 3], "Promo": [0, 1, 0]})


def _model(value: float) -> DummyRegressor:
    """A model whose prediction identifies which run it came from."""
    return DummyRegressor(strategy="constant", constant=value).fit(X, [value] * 3)


def _prediction(path: Path) -> float:
    return float(joblib.load(path).predict(X)[0])


@pytest.fixture
def store(tmp_path, monkeypatch):
    """An isolated MLflow tracking store and model directory."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{tmp_path / 'mlflow.db'}")
    mlflow.set_tracking_uri(f"sqlite:///{tmp_path / 'mlflow.db'}")
    mlflow.set_experiment(pm.EXPERIMENT)
    model_dir = tmp_path / "models"
    model_dir.mkdir()
    yield model_dir
    mlflow.set_tracking_uri(None)


def _log_run(mae: float, *, artifact: bool, candidate_dir: Path | None = None) -> str:
    """Log a run whose model predicts ``mae``, optionally as an artifact or candidate."""
    with mlflow.start_run() as run:
        mlflow.log_metrics({"mae": mae, "rmse": mae * 1.5, "r2": 0.5})
        mlflow.log_params({"n_estimators": 10, "max_depth": 3})
        if artifact:
            mlflow.sklearn.log_model(_model(mae), "model")
        if candidate_dir is not None:
            joblib.dump(_model(mae), candidate_dir / pm.CANDIDATE_MODEL)
            (candidate_dir / pm.CANDIDATE_META).write_text(
                json.dumps({"run_id": run.info.run_id, "mae": mae})
            )
        return run.info.run_id


class TestPromotesTheRunItReports:
    def test_does_not_substitute_another_runs_candidate(self, store):
        """The production bug: best run has no model, candidate is a later run."""
        _log_run(876.0, artifact=False)                          # best, unrecoverable
        _log_run(1200.0, artifact=True)                          # recoverable
        _log_run(1589.0, artifact=False, candidate_dir=store)    # latest, owns the candidate

        target = pm.promote_best_model(model_dir=str(store))

        assert _prediction(Path(target)) == 1200.0
        meta = json.loads((store / pm.PRODUCTION_META).read_text())
        assert meta["mae"] == 1200.0

    def test_uses_the_candidate_when_it_belongs_to_the_best_run(self, store):
        _log_run(1589.0, artifact=True)
        best = _log_run(876.0, artifact=False, candidate_dir=store)

        target = pm.promote_best_model(model_dir=str(store))

        assert _prediction(Path(target)) == 876.0
        meta = json.loads((store / pm.PRODUCTION_META).read_text())
        assert meta["run_id"] == best
        assert meta["source"] == pm.CANDIDATE_MODEL

    def test_fails_loudly_when_no_run_is_recoverable(self, store):
        _log_run(876.0, artifact=False)
        _log_run(1589.0, artifact=False)

        with pytest.raises(RuntimeError, match="recoverable model"):
            pm.promote_best_model(model_dir=str(store))
        assert not (store / pm.PRODUCTION_MODEL).exists()

    def test_writes_the_promoted_models_columns(self, store):
        _log_run(900.0, artifact=True)
        pm.promote_best_model(model_dir=str(store))
        assert joblib.load(store / "model_columns.pkl") == ["Store", "Promo"]


class TestNeverPromotesAWorseModel:
    def _production(self, store, run_id: str, mae: float):
        joblib.dump(_model(mae), store / pm.PRODUCTION_MODEL)
        (store / pm.PRODUCTION_META).write_text(json.dumps({"run_id": run_id, "mae": mae}))

    def test_keeps_a_better_production_model(self, store):
        """Production came from a run that is no longer recoverable."""
        self._production(store, "older-run", 876.0)
        _log_run(1589.0, artifact=True)

        target = pm.promote_best_model(model_dir=str(store))

        assert _prediction(Path(target)) == 876.0
        assert json.loads((store / pm.PRODUCTION_META).read_text())["run_id"] == "older-run"

    def test_force_replaces_it(self, store):
        self._production(store, "older-run", 876.0)
        _log_run(1589.0, artifact=True)

        target = pm.promote_best_model(model_dir=str(store), force=True)

        assert _prediction(Path(target)) == 1589.0

    def test_replaces_a_worse_production_model(self, store):
        self._production(store, "older-run", 1589.0)
        _log_run(876.0, artifact=True)

        target = pm.promote_best_model(model_dir=str(store))

        assert _prediction(Path(target)) == 876.0
