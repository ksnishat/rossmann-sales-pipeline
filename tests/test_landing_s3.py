"""The landing zone on S3 (MinIO in the compose stack).

Runs extract and load against a local S3 server (moto) speaking the same API
MinIO does, so the S3 code path is exercised without Docker. Also checks the
landing zone is a real Hive-partitioned Parquet dataset that a query engine can
read directly.

Needs pyarrow and DuckDB; the S3 tests also need ``moto[server]``. The CI
``dbt`` job installs all three.
"""

import datetime as dt
from pathlib import Path

import pytest

pytest.importorskip("pyarrow")
duckdb = pytest.importorskip("duckdb")

import pyarrow.fs as pafs  # noqa: E402

from src.scripts.incremental import (  # noqa: E402
    extract_partitions,
    landing_filesystem,
    load_partitions,
    read_partition,
)

REPO = Path(__file__).resolve().parents[1]
SOURCE = REPO / "dbt" / "fixtures" / "raw" / "train.csv"
FIRST, LAST = dt.date(2015, 1, 1), dt.date(2015, 1, 14)


def test_landing_zone_is_a_queryable_hive_dataset(tmp_path):
    """Any engine can read the zone directly, pruning by the sales_date folder."""
    extract_partitions(SOURCE, tmp_path, FIRST, LAST)
    with duckdb.connect() as con:
        rows = con.sql(f"""
            select sales_date, count(*) as n
            from read_parquet('{tmp_path}/sales/*/*.parquet', hive_partitioning = true)
            where sales_date between '2015-01-05' and '2015-01-07'
            group by 1 order by 1
        """).fetchall()
    assert [(str(d), n) for d, n in rows] == [("2015-01-05", 6), ("2015-01-06", 6), ("2015-01-07", 6)]


def test_zone_holds_only_parquet(tmp_path):
    """No leftover CSV or temporary files after a run."""
    extract_partitions(SOURCE, tmp_path, "2015-01-01", "2015-03-11")
    assert {p.suffix for p in tmp_path.rglob("*") if p.is_file()} == {".parquet"}


# ------------------------------------------------------------------------ S3
moto_server = pytest.importorskip("moto.server")


@pytest.fixture(scope="module")
def s3_endpoint():
    server = moto_server.ThreadedMotoServer(ip_address="127.0.0.1", port=0, verbose=False)
    server.start()
    host, port = server.get_host_and_port()
    yield f"http://{host}:{port}"
    server.stop()


@pytest.fixture
def s3_landing(s3_endpoint, monkeypatch, request):
    monkeypatch.setenv("ROSSMANN_S3_ENDPOINT", s3_endpoint)
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "test")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "test")
    monkeypatch.setenv("AWS_REGION", "us-east-1")
    # A fresh bucket per test, created on first write.
    return f"s3://landing-{request.node.name.replace('_', '-')[:40].lower()}/rossmann"


def test_s3_round_trip_matches_local(s3_landing, tmp_path):
    extract_partitions(SOURCE, s3_landing, FIRST, LAST)
    extract_partitions(SOURCE, tmp_path, FIRST, LAST)
    for day in (FIRST, dt.date(2015, 1, 6), LAST):
        assert read_partition(s3_landing, day).equals(read_partition(tmp_path, day))


def test_s3_partitions_use_the_hive_layout(s3_landing):
    extract_partitions(SOURCE, s3_landing, FIRST, dt.date(2015, 1, 3))
    fs, base = landing_filesystem(s3_landing)
    files = fs.get_file_info(pafs.FileSelector(f"{base}/sales", recursive=True))
    objects = sorted(f.path[len(base) + 1:] for f in files if f.type == pafs.FileType.File)
    assert objects == [
        "sales/sales_date=2015-01-01/part-0.parquet",
        "sales/sales_date=2015-01-02/part-0.parquet",
        "sales/sales_date=2015-01-03/part-0.parquet",
    ]


def test_load_from_s3_is_idempotent_and_records_the_source(s3_landing, tmp_path):
    wh = tmp_path / "wh.duckdb"
    extract_partitions(SOURCE, s3_landing, FIRST, LAST)
    load_partitions(f"duckdb:///{wh}", s3_landing, FIRST, LAST)
    load_partitions(f"duckdb:///{wh}", s3_landing, dt.date(2015, 1, 5), dt.date(2015, 1, 9))
    with duckdb.connect(str(wh)) as con:
        n, dupes, sources = con.sql("""
            select count(*),
                   count(*) - count(distinct ("Store", "Date")),
                   count(*) filter (where _source_file like 's3://%/sales/sales_date=%/part-0.parquet')
            from raw.daily_sales
        """).fetchone()
    assert n == 14 * 6 and dupes == 0 and sources == n


def test_missing_s3_partition_fails(s3_landing, tmp_path):
    extract_partitions(SOURCE, s3_landing, FIRST, FIRST)
    with pytest.raises(FileNotFoundError, match="No landing partition"):
        load_partitions(f"duckdb:///{tmp_path / 'wh.duckdb'}", s3_landing, FIRST, dt.date(2015, 1, 2))
