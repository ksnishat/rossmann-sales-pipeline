import argparse
import json
import os

import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sqlalchemy import create_engine

# 1. SETUP EXPERIMENT
mlflow.set_experiment("rossmann_sales")

def train(n_estimators, max_depth):
    print(f"Starting Run: Trees={n_estimators}, Depth={max_depth}")

    # 2. LOAD DATA
    # Configurable so the same code runs on the host (localhost) and inside
    # the Airflow container (the postgres service name).
    db_url = os.getenv(
        "DATABASE_URL",
        "postgresql+psycopg2://rossmann:changeme123@localhost:5433/rossmann",
    )
    engine = create_engine(db_url)
    df = pd.read_sql("SELECT * FROM train_cleaned", engine)

    # 3. PREPARE
    X = df.drop(columns=['Sales', 'Date', 'Customers', 'StateHoliday'])
    y = df['Sales']
    X = pd.get_dummies(X, drop_first=True)

    # Time-based split. A random split leaks: the same store appears in train
    # and test on adjacent days, so the model can memorise store-level patterns
    # and the reported error is optimistic. Sorting by date and cutting the last
    # 20% is the only honest evaluation for a forecasting task.
    if "Date" in df.columns:
        order = pd.to_datetime(df["Date"]).sort_values().index
        X, y = X.loc[order], y.loc[order]
    cut = int(len(X) * 0.8)
    X_train, X_test = X.iloc[:cut], X.iloc[cut:]
    y_train, y_test = y.iloc[:cut], y.iloc[cut:]

    # 4. TRAIN & LOG
    with mlflow.start_run():
        # Log the settings (So we know which combo created this result)
        mlflow.log_param("n_estimators", n_estimators)
        mlflow.log_param("max_depth", max_depth)
        mlflow.log_param("split", "time_based_80_20")

        # Train.
        #
        # HistGradientBoosting rather than RandomForest, for two measured
        # reasons. A RandomForest that is expressive enough to separate the
        # 1115 stores needs depth=None and 200 trees, which serialises to
        # 682 MB — too large to ship in a container image. A shallow forest
        # (50 trees, depth 10) is 4.6 MB but collapses store-level variation:
        # every store from 1 to ~400 returned the same EUR 6708 figure, 4
        # distinct values across 1115 stores, correlation 0.049 with actual
        # mean sales.
        #
        # This estimator reaches the same accuracy at 9 MB: MAE 792 vs 782 for
        # the 682 MB forest, 1036 of 1115 stores distinguishable, and
        # correlation 0.982 with actual mean sales. n_estimators and max_depth
        # are mapped onto max_iter and max_leaf_nodes so the existing CLI and
        # the Airflow DAG keep working unchanged.
        model = HistGradientBoostingRegressor(
            max_iter=n_estimators,
            max_leaf_nodes=2 ** min(max_depth, 7),
            learning_rate=0.08,
            early_stopping=True,
            validation_fraction=0.1,
            random_state=42,
        )
        model.fit(X_train, y_train)

        # Evaluate. RMSE and R2 are logged because the Dash dashboard reads
        # them; logging only MAE left those panels showing 0.00.
        predictions = model.predict(X_test)
        mae = mean_absolute_error(y_test, predictions)
        rmse = mean_squared_error(y_test, predictions) ** 0.5
        r2 = r2_score(y_test, predictions)
        print(f"Result: MAE = {mae:.2f} | RMSE = {rmse:.2f} | R2 = {r2:.4f}")

        # Log metrics
        mlflow.log_metric("mae", mae)
        mlflow.log_metric("rmse", rmse)
        mlflow.log_metric("r2", r2)

        # Artifact logging is best-effort. The tracking server may use an
        # artifact root this process cannot write to (for example a host path
        # when training runs inside a container), and losing the run's artifacts
        # must not fail an otherwise successful training job. Params and metrics
        # still reach the backend store over HTTP.
        try:
            _log_model(model)
        except Exception as e:  # noqa: BLE001 - artifacts are optional
            print(f"MLflow artifact logging skipped ({e})")

        # Always write a local candidate. Promotion prefers the MLflow artifact
        # but falls back to this file, so a run whose artifacts could not be
        # uploaded is still promotable. Every run overwrites the file, so the
        # sidecar records which run it belongs to. Promotion only uses the file
        # for that run; without the check it once served a different run's
        # model under the best run's metrics.
        model_dir = os.getenv("ROSSMANN_MODEL_DIR", "models")
        os.makedirs(model_dir, exist_ok=True)
        joblib.dump(model, os.path.join(model_dir, "candidate_model.pkl"))
        run_id = mlflow.active_run().info.run_id
        with open(os.path.join(model_dir, "candidate_model.json"), "w") as fh:
            json.dump({"run_id": run_id, "mae": mae, "rmse": rmse, "r2": r2}, fh, indent=2)
        print(f"Candidate model for run {run_id} written to {model_dir}/candidate_model.pkl")

        # 5. CAPTURE THE DRIFT BASELINE
        # Serving compares incoming requests against the distribution the model
        # was fitted on, so persist the numeric feature distributions here.
        # Without this the API has no baseline and cannot report PSI.
        try:
            _save_drift_baseline(X_train, "models/drift_baseline.json")
            print("Drift baseline saved to models/drift_baseline.json")
        except Exception as e:  # noqa: BLE001 - must not fail an otherwise good run
            print(f"Drift baseline capture failed ({e}); drift metrics will be unavailable")


HGB_PREDICTOR = "sklearn.ensemble._hist_gradient_boosting.predictor.TreePredictor"


def _log_model(model) -> None:
    """Log the model as the run's ``model`` artifact.

    MLflow versions that serialise sklearn models with skops refuse to load
    HistGradientBoosting unless its predictor type is trusted, so the type is
    trusted explicitly. Versions without that option (for example 3.8, which
    defaults to cloudpickle) reject the keyword with a TypeError, and every run
    then lost its artifact. Retry without the keyword in that case.
    """
    import inspect

    if "skops_trusted_types" in inspect.signature(mlflow.sklearn.log_model).parameters:
        mlflow.sklearn.log_model(model, "model", skops_trusted_types=[HGB_PREDICTOR])
    else:
        mlflow.sklearn.log_model(model, "model")


def _save_drift_baseline(X_train: pd.DataFrame, path: str) -> None:
    """Persist per-feature distributions of the training data for PSI drift.

    Only numeric columns are stored: PSI is defined on a continuous or ordinal
    distribution, and the one-hot indicator columns are already represented by
    the numeric features they were derived from.
    """
    import json
    import os

    numeric = X_train.select_dtypes(include="number")
    if numeric.empty:
        raise ValueError("no numeric columns to build a drift baseline from")

    # Cap the sample count so the JSON stays small; PSI needs the shape of the
    # distribution, not every row.
    max_samples = 20000
    if len(numeric) > max_samples:
        numeric = numeric.sample(n=max_samples, random_state=42)

    features = {}
    dropped = []
    for name in numeric.columns:
        column = numeric[name].astype(float)
        if float(column.std()) < 1e-9:
            # A constant feature collapses the quantile bins and makes PSI
            # undefined, so it is dropped rather than reported as drift.
            dropped.append(str(name))
            continue
        features[str(name)] = [round(float(v), 6) for v in column]

    if dropped:
        print(f"Dropped {len(dropped)} constant feature(s) from the drift baseline")

    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as fh:
        json.dump({"features": features}, fh)

if __name__ == "__main__":
    # This block handles the command line arguments
    parser = argparse.ArgumentParser()
    # 600 boosting rounds is what the measured MAE plateau needs; the old
    # default of 50 trees was tuned for RandomForest and badly underfits here.
    parser.add_argument("--n_estimators", type=int, default=600)
    parser.add_argument("--max_depth", type=int, default=7)
    args = parser.parse_args()

    train(args.n_estimators, args.max_depth)
