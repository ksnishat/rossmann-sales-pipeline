"""The dbt project must produce the same training table as the old pandas path.

``dbt/models/ml/train_cleaned.sql`` replaces ``src/scripts/build_feature_store.py``.
train_model.py reads the table unchanged, so any difference in rows, columns or
values silently changes the model. These tests build both from the synthetic
fixture in ``dbt/fixtures/raw`` and compare them cell by cell.

On the full Kaggle data the two were compared once by hand (2026-12-03):
844,338 identical rows, and the production model scored MAE 796.36 on the
dbt-built holdout.

Skipped when dbt is not installed (``pip install -r dbt/requirements.txt``);
the CI ``dbt`` job installs it and runs this file.
"""

from pathlib import Path

import pandas as pd
import pytest

dbt_main = pytest.importorskip("dbt.cli.main")
duckdb = pytest.importorskip("duckdb")

from sqlalchemy import create_engine  # noqa: E402

from src.scripts.build_feature_store import build_feature_store  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
FIXTURE = REPO / "dbt" / "fixtures" / "raw"
TEXT_COLUMNS = ["StateHoliday", "StoreType", "Assortment"]


@pytest.fixture(scope="module")
def dbt_table(tmp_path_factory):
    from src.scripts.incremental import extract_partitions, load_partitions

    warehouse = tmp_path_factory.mktemp("dbt") / "fixture.duckdb"
    landing = warehouse.parent / "landing"
    # The same path production data takes: daily partitions into raw.daily_sales.
    extract_partitions(FIXTURE / "train.csv", landing, "2015-01-01", "2015-03-11")
    load_partitions(f"duckdb:///{warehouse}", landing, "2015-01-01", "2015-03-11")
    mp = pytest.MonkeyPatch()
    mp.setenv("DBT_DUCKDB_PATH", str(warehouse))
    mp.setenv("DBT_TARGET", "dev")
    try:
        result = dbt_main.dbtRunner().invoke([
            "build",
            "--project-dir", str(REPO / "dbt"),
            "--profiles-dir", str(REPO / "dbt"),
            "--target-path", str(warehouse.parent / "target"),
            "--vars", f"{{raw_dir: '{FIXTURE}'}}",
            "--quiet",
        ])
    finally:
        mp.undo()
    assert result.success, f"dbt build failed: {result.exception}"
    # dbt-duckdb keeps its connection open in this process, and DuckDB refuses
    # a second connection with different settings, so open it the same way.
    with duckdb.connect(str(warehouse)) as con:
        return con.sql("select * from main.train_cleaned").df()


@pytest.fixture(scope="module")
def legacy_table(tmp_path_factory):
    db = f"sqlite:///{tmp_path_factory.mktemp('legacy') / 'features.db'}"
    engine = create_engine(db)
    pd.read_csv(FIXTURE / "train.csv", low_memory=False).to_sql("train", engine, index=False)
    pd.read_csv(FIXTURE / "store.csv").to_sql("store", engine, index=False)
    build_feature_store(db_url=db)
    return pd.read_sql("select * from train_cleaned", engine)


def _normalise(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    # DuckDB returns microsecond timestamps, pandas nanosecond; compare values.
    df["Date"] = pd.to_datetime(df["Date"]).astype("datetime64[ns]")
    for col in TEXT_COLUMNS:
        df[col] = df[col].astype(str)
    numeric = [c for c in df.columns if c not in TEXT_COLUMNS + ["Date"]]
    df[numeric] = df[numeric].astype(float)
    return df.sort_values(["Store", "Date"]).reset_index(drop=True)


def test_same_columns_in_the_same_order(dbt_table, legacy_table):
    assert list(dbt_table.columns) == list(legacy_table.columns)


def test_same_rows(dbt_table, legacy_table):
    assert len(dbt_table) == len(legacy_table) > 0


def test_identical_values(dbt_table, legacy_table):
    pd.testing.assert_frame_equal(_normalise(dbt_table), _normalise(legacy_table))


def test_fixture_exercises_the_awkward_cases(dbt_table):
    """Parity on easy data would prove little; check the fixture is not easy."""
    store_5 = dbt_table[dbt_table["Store"] == 5]
    assert not store_5.empty
    # Store 5 has no competitor; the sentinel must be twice the largest distance.
    assert (store_5["CompetitionDistance"] == 29910 * 2).all()
    # Closed days and the New Year holiday must be filtered out.
    assert (dbt_table["Sales"] > 0).all()
    assert pd.Timestamp("2015-01-01") not in set(pd.to_datetime(dbt_table["Date"]))
