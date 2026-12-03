"""Incremental daily loads must be idempotent and must handle corrections.

The properties a daily pipeline needs, each tested here:

* rerunning a day changes nothing (no duplicate rows anywhere);
* a corrected partition replaces the old one, including rows that disappeared;
* "not extracted" is never treated as "no sales";
* building the fact day by day gives the same table as one full rebuild.

Extract tests need only pandas. Load tests need DuckDB, and the end-to-end
tests need dbt (``pip install -r dbt/requirements.txt``); the CI ``dbt`` job
installs both.
"""

import datetime as dt
from pathlib import Path

import pandas as pd
import pytest

pytest.importorskip("pyarrow")

import pyarrow as pa  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from src.scripts.incremental import (  # noqa: E402
    DAILY_EXTRA_ARGS,
    DAILY_SELECT,
    SOURCE_COLUMNS,
    dbt_args,
    extract_partitions,
    load_partitions,
    partition_path,
    read_partition,
    write_partition,
)

REPO = Path(__file__).resolve().parents[1]
FIXTURE = REPO / "dbt" / "fixtures" / "raw"
SOURCE = FIXTURE / "train.csv"
FIRST, LAST = dt.date(2015, 1, 1), dt.date(2015, 3, 11)


# --------------------------------------------------------------------- extract
class TestExtract:
    def test_writes_one_partition_per_day(self, tmp_path):
        counts = extract_partitions(SOURCE, tmp_path, "2015-01-05", "2015-01-07")
        assert set(counts) == {dt.date(2015, 1, 5), dt.date(2015, 1, 6), dt.date(2015, 1, 7)}
        df = read_partition(tmp_path, dt.date(2015, 1, 6))
        assert list(df.columns) == SOURCE_COLUMNS
        assert partition_path(tmp_path, dt.date(2015, 1, 6)).endswith(
            "/sales/sales_date=2015-01-06/part-0.parquet")
        assert set(df["Date"]) == {"2015-01-06"}
        assert len(df) == counts[dt.date(2015, 1, 6)] == 6

    def test_rerun_produces_identical_files(self, tmp_path):
        extract_partitions(SOURCE, tmp_path, "2015-01-05", "2015-01-06")
        first = Path(partition_path(tmp_path, dt.date(2015, 1, 5))).read_bytes()
        extract_partitions(SOURCE, tmp_path, "2015-01-05", "2015-01-06")
        assert Path(partition_path(tmp_path, dt.date(2015, 1, 5))).read_bytes() == first

    def test_keeps_values_exactly_as_delivered(self, tmp_path):
        """No type coercion in the landing zone: every column is stored as text."""
        extract_partitions(SOURCE, tmp_path, "2015-01-01", "2015-01-01")
        assert set(read_partition(tmp_path, FIRST)["StateHoliday"]) == {"a"}
        schema = pq.read_schema(partition_path(tmp_path, FIRST))
        assert all(t == pa.string() for t in schema.types)

    def test_day_without_rows_gets_an_empty_partition(self, tmp_path):
        counts = extract_partitions(SOURCE, tmp_path, "2015-12-01", "2015-12-01")
        assert counts[dt.date(2015, 12, 1)] == 0
        empty = read_partition(tmp_path, dt.date(2015, 12, 1))
        assert len(empty) == 0 and list(empty.columns) == SOURCE_COLUMNS

    def test_leaves_no_temporary_files(self, tmp_path):
        extract_partitions(SOURCE, tmp_path, "2015-01-01", "2015-01-10")
        assert not list(tmp_path.rglob("*.tmp"))

    def test_rejects_reversed_range(self, tmp_path):
        with pytest.raises(ValueError, match="before start"):
            extract_partitions(SOURCE, tmp_path, "2015-01-10", "2015-01-01")


def test_dbt_args_restrict_the_run_to_the_range():
    args = dbt_args("build", "2015-01-05", "2015-01-05", select=["fact_daily_sales"],
                    project_dir="dbt", extra_vars={"raw_dir": "x"})
    assert args[1] == "build"
    assert args[args.index("--select") + 1] == "fact_daily_sales"
    assert args[args.index("--vars") + 1] == (
        '{"raw_dir": "x", "start_date": "2015-01-05", "end_date": "2015-01-05"}'
    )


# ------------------------------------------------------------------------ load
# Skip only the tests that need DuckDB or dbt. A module-level importorskip here
# would skip the whole file, extract tests included, wherever DuckDB is absent.
try:
    import duckdb
except ImportError:
    duckdb = None
try:
    from dbt.cli import main as dbt_main
except ImportError:
    dbt_main = None

needs_duckdb = pytest.mark.skipif(duckdb is None, reason="needs duckdb")
needs_dbt = pytest.mark.skipif(duckdb is None or dbt_main is None,
                               reason="needs duckdb and dbt (pip install -r dbt/requirements.txt)")


def _raw(path):
    with duckdb.connect(str(path)) as con:
        return con.sql("select * from raw.daily_sales").df()


@needs_duckdb
class TestLoad:
    def test_rerun_does_not_duplicate(self, tmp_path):
        wh = tmp_path / "wh.duckdb"
        extract_partitions(SOURCE, tmp_path / "landing", FIRST, LAST)
        load_partitions(f"duckdb:///{wh}", tmp_path / "landing", FIRST, LAST)
        load_partitions(f"duckdb:///{wh}", tmp_path / "landing", "2015-01-10", "2015-01-20")
        raw = _raw(wh)
        assert len(raw) == 70 * 6
        assert not raw.duplicated(["Store", "Date"]).any()

    def test_corrected_partition_replaces_the_old_one(self, tmp_path):
        wh, landing = tmp_path / "wh.duckdb", tmp_path / "landing"
        day = dt.date(2015, 1, 6)
        extract_partitions(SOURCE, landing, FIRST, LAST)
        load_partitions(f"duckdb:///{wh}", landing, FIRST, LAST)

        # The source system corrects the day: store 1's sales change, store 6's row is withdrawn.
        df = read_partition(landing, day)
        df.loc[df["Store"] == "1", "Sales"] = "12345"
        write_partition(landing, day, df[df["Store"] != "6"])
        load_partitions(f"duckdb:///{wh}", landing, day, day)

        raw = _raw(wh)
        today = raw[raw["Date"] == day.isoformat()]
        assert len(today) == 5
        assert today.loc[today["Store"] == "1", "Sales"].item() == "12345"
        assert len(raw) == 70 * 6 - 1  # other days untouched

    def test_missing_partition_fails_instead_of_loading_nothing(self, tmp_path):
        with pytest.raises(FileNotFoundError, match="No landing partition"):
            load_partitions(f"duckdb:///{tmp_path / 'wh.duckdb'}", tmp_path, FIRST, FIRST)

    def test_failed_range_loads_nothing(self, tmp_path):
        """The range is one transaction: a bad day rolls back the good ones."""
        wh, landing = tmp_path / "wh.duckdb", tmp_path / "landing"
        extract_partitions(SOURCE, landing, FIRST, dt.date(2015, 1, 3))
        pq.write_table(pa.table({"Store": ["1"], "Wrong": ["2"]}),
                       partition_path(landing, dt.date(2015, 1, 3)))
        with pytest.raises(ValueError, match="columns"):
            load_partitions(f"duckdb:///{wh}", landing, FIRST, dt.date(2015, 1, 3))
        load_partitions(f"duckdb:///{wh}", landing, FIRST, FIRST)
        assert set(_raw(wh)["Date"]) == {FIRST.isoformat()}

    def test_rejects_rows_from_another_day(self, tmp_path):
        landing = tmp_path / "landing"
        extract_partitions(SOURCE, landing, FIRST, dt.date(2015, 1, 2))
        wrong = Path(partition_path(landing, dt.date(2015, 1, 2)))
        wrong.write_bytes(Path(partition_path(landing, FIRST)).read_bytes())
        with pytest.raises(ValueError, match="other dates"):
            load_partitions(f"duckdb:///{tmp_path / 'wh.duckdb'}", landing, dt.date(2015, 1, 2), dt.date(2015, 1, 2))


# ------------------------------------------------------------------ end to end


def _dbt(wh: Path, target_dir: Path, *extra: str, start=None, end=None, select=()) -> None:
    args = dbt_args("build", start, end, select=select, project_dir=REPO / "dbt",
                    extra_vars={"raw_dir": str(FIXTURE)},
                    extra_args=["--target-path", str(target_dir), "--quiet", *extra])
    mp = pytest.MonkeyPatch()
    mp.setenv("DBT_DUCKDB_PATH", str(wh))
    mp.setenv("DBT_TARGET", "dev")
    try:
        result = dbt_main.dbtRunner().invoke(args[1:])  # drop the executable
    finally:
        mp.undo()
    assert result.success, f"dbt build failed: {result.exception}"


def _fact(wh: Path) -> pd.DataFrame:
    with duckdb.connect(str(wh)) as con:
        df = con.sql("select * from marts.fact_daily_sales").df()
    return df.drop(columns=["loaded_at"]).sort_values(["store_id", "sales_date"]).reset_index(drop=True)


@pytest.fixture
def daily_warehouse(tmp_path):
    """A warehouse built the way the daily DAG builds it: chunk by chunk."""
    wh, landing = tmp_path / "daily.duckdb", tmp_path / "landing"
    extract_partitions(SOURCE, landing, FIRST, LAST)
    for start, end in [(FIRST, dt.date(2015, 1, 31)), (dt.date(2015, 2, 1), dt.date(2015, 2, 1)),
                       (dt.date(2015, 2, 2), LAST)]:
        load_partitions(f"duckdb:///{wh}", landing, start, end)
        _dbt(wh, tmp_path / "target", start=start, end=end)
    return wh, landing, tmp_path


@needs_dbt
class TestIncrementalBuild:
    def test_day_by_day_equals_full_rebuild(self, daily_warehouse):
        wh, landing, tmp = daily_warehouse
        full = tmp / "full.duckdb"
        load_partitions(f"duckdb:///{full}", landing, FIRST, LAST)
        _dbt(full, tmp / "target_full", "--full-refresh")
        pd.testing.assert_frame_equal(_fact(wh), _fact(full))

    def test_rerunning_a_range_changes_nothing(self, daily_warehouse):
        wh, landing, tmp = daily_warehouse
        before = _fact(wh)
        load_partitions(f"duckdb:///{wh}", landing, "2015-02-01", "2015-02-07")
        _dbt(wh, tmp / "target", start="2015-02-01", end="2015-02-07")
        pd.testing.assert_frame_equal(_fact(wh), before)

    def test_late_correction_updates_only_that_day(self, daily_warehouse):
        wh, landing, tmp = daily_warehouse
        before = _fact(wh)
        day = dt.date(2015, 1, 6)
        df = read_partition(landing, day)
        df.loc[df["Store"] == "1", "Sales"] = "12345"
        write_partition(landing, day, df[df["Store"] != "6"])

        load_partitions(f"duckdb:///{wh}", landing, day, day)
        _dbt(wh, tmp / "target", start=day, end=day)
        after = _fact(wh)

        changed = after[after["sales_date"] == pd.Timestamp(day)]
        assert len(changed) == 5
        assert changed.loc[changed["store_id"] == 1, "sales"].item() == 12345
        others_before = before[before["sales_date"] != pd.Timestamp(day)].reset_index(drop=True)
        others_after = after[after["sales_date"] != pd.Timestamp(day)].reset_index(drop=True)
        pd.testing.assert_frame_equal(others_after, others_before)

    def test_a_run_processes_only_its_dates(self, tmp_path):
        """With every day loaded raw, a one-week run must build only that week.

        The tests above would also pass if the date filter were ignored and every
        run rebuilt everything; this one would not.
        """
        wh, landing = tmp_path / "wh.duckdb", tmp_path / "landing"
        extract_partitions(SOURCE, landing, FIRST, LAST)
        load_partitions(f"duckdb:///{wh}", landing, FIRST, LAST)
        _dbt(wh, tmp_path / "target", start="2015-02-02", end="2015-02-08")
        dates = set(_fact(wh)["sales_date"].dt.date)
        assert dates == {dt.date(2015, 2, 2) + dt.timedelta(days=i) for i in range(7)}

    def test_default_run_reprocesses_only_the_lookback_window(self, daily_warehouse):
        """No dates given: redo the last 3 days (late corrections), leave the rest."""
        wh, landing, tmp = daily_warehouse
        with duckdb.connect(str(wh)) as con:
            before = con.sql("select sales_date, max(loaded_at) as t from marts.fact_daily_sales group by 1").df()
        load_partitions(f"duckdb:///{wh}", landing, FIRST, LAST)  # every day gets a new loaded_at
        _dbt(wh, tmp / "target")
        with duckdb.connect(str(wh)) as con:
            after = con.sql("select sales_date, max(loaded_at) as t from marts.fact_daily_sales group by 1").df()
        merged = before.merge(after, on="sales_date", suffixes=("_before", "_after"))
        refreshed = set(merged.loc[merged["t_after"] > merged["t_before"], "sales_date"].dt.date)
        assert refreshed == {LAST - dt.timedelta(days=i) for i in range(4)}  # max date - 3 days .. max date

    def test_daily_selection_builds_an_empty_warehouse(self, tmp_path):
        """The DAG's first run starts with no tables at all.

        The original daily selection named the marts but not stg_stores, which
        dim_store reads, so the first run failed with "Table with name
        stg_stores does not exist". Found by running the DAG under Airflow.
        """
        wh, landing = tmp_path / "wh.duckdb", tmp_path / "landing"
        day = dt.date(2015, 1, 5)
        extract_partitions(SOURCE, landing, day, day)
        load_partitions(f"duckdb:///{wh}", landing, day, day)
        _dbt(wh, tmp_path / "target", *DAILY_EXTRA_ARGS, start=day, end=day, select=DAILY_SELECT)
        assert set(_fact(wh)["sales_date"].dt.date) == {day}
