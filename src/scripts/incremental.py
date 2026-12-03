"""Incremental, idempotent daily loads into the warehouse.

Sales arrive one day at a time. Each logical date goes through three steps,
and each step can be rerun for the same date without changing the result:

1. **extract** — copy that day's rows from the source system into a landing
   partition, ``<landing>/sales/sales_date=YYYY-MM-DD/part-0.parquet``. The
   landing zone is a local folder or an S3 bucket (MinIO in the compose stack).
   On disk the file is written to a temporary name and renamed; on S3 an object
   only becomes visible once its upload completes. Either way a crash never
   leaves half a partition. A day with no rows still gets an empty partition,
   which records "extracted, nothing arrived" instead of "not extracted yet".
2. **load** — replace that day in ``raw.daily_sales``: delete the partition's
   rows and insert the file, in one transaction. Rerunning a day, or loading a
   corrected file, replaces it rather than appending duplicates.
3. **transform** — dbt rebuilds only the dates in the run
   (``--vars '{start_date: ..., end_date: ...}'``); ``fact_daily_sales`` is an
   incremental model that overwrites those dates.

The source system here is the Kaggle export, standing in for a daily feed.
Partitions are Parquet with every column stored as text, so values stay
exactly as delivered (StateHoliday keeps both ``0`` and ``"0"`` spellings);
dbt staging types them. The ``sales_date=`` folders are Hive-style, so DuckDB,
Spark or Athena can read the landing zone directly with partition pruning.

Both DuckDB (``duckdb:///path``) and Postgres (any SQLAlchemy URL) are
supported as the warehouse.

S3 settings come from the environment: ``ROSSMANN_S3_ENDPOINT`` (for example
``http://minio:9000``; unset means AWS), ``AWS_ACCESS_KEY_ID``,
``AWS_SECRET_ACCESS_KEY`` and ``AWS_REGION``.
"""

from __future__ import annotations

import datetime as dt
import json
import os
import subprocess
import uuid
from collections.abc import Iterable
from pathlib import Path
from urllib.parse import urlparse

import pandas as pd
import pyarrow as pa
import pyarrow.fs as pafs
import pyarrow.parquet as pq

SOURCE_COLUMNS = [
    "Store", "DayOfWeek", "Date", "Sales", "Customers", "Open",
    "Promo", "StateHoliday", "SchoolHoliday",
]
# Every column is text: the landing zone stores what the source delivered.
PARTITION_SCHEMA = pa.schema([(c, pa.string()) for c in SOURCE_COLUMNS])
PARTITION_FILE = "part-0.parquet"
RAW_SCHEMA = "raw"
RAW_TABLE = "daily_sales"
METADATA_COLUMNS = ["_partition_date", "_source_file", "_loaded_at"]

_DDL = [
    f"create schema if not exists {RAW_SCHEMA}",
    f"""create table if not exists {RAW_SCHEMA}.{RAW_TABLE} (
        {", ".join(f'"{c}" varchar' for c in SOURCE_COLUMNS)},
        _partition_date date not null,
        _source_file varchar not null,
        _loaded_at timestamp not null
    )""",
]


def parse_date(value: str | dt.date) -> dt.date:
    return value if isinstance(value, dt.date) else dt.date.fromisoformat(str(value))


def date_range(start: str | dt.date, end: str | dt.date) -> list[dt.date]:
    start, end = parse_date(start), parse_date(end)
    if end < start:
        raise ValueError(f"end {end} is before start {start}")
    return [start + dt.timedelta(days=i) for i in range((end - start).days + 1)]


# ---------------------------------------------------------------- landing zone
def landing_filesystem(landing: str | Path) -> tuple[pafs.FileSystem, str]:
    """Return the filesystem and base path for a landing URI.

    ``s3://bucket/prefix`` uses S3 (MinIO when ROSSMANN_S3_ENDPOINT is set);
    anything else is a local folder.
    """
    landing = str(landing)
    if landing.startswith("s3://"):
        endpoint = os.getenv("ROSSMANN_S3_ENDPOINT")
        kwargs = {
            "access_key": os.getenv("AWS_ACCESS_KEY_ID"),
            "secret_key": os.getenv("AWS_SECRET_ACCESS_KEY"),
            "region": os.getenv("AWS_REGION", "us-east-1"),
            "allow_bucket_creation": True,
        }
        if endpoint:
            parsed = urlparse(endpoint)
            kwargs.update(endpoint_override=parsed.netloc or parsed.path,
                          scheme=parsed.scheme or "http")
        return pafs.S3FileSystem(**kwargs), landing[len("s3://"):].rstrip("/")
    return pafs.LocalFileSystem(), str(Path(landing).resolve())


def partition_path(landing: str | Path, day: dt.date) -> str:
    """Path of a day's partition within its filesystem (see landing_filesystem)."""
    _, base = landing_filesystem(landing)
    return f"{base}/sales/sales_date={day.isoformat()}/{PARTITION_FILE}"


def partition_uri(landing: str | Path, day: dt.date) -> str:
    """Full URI of a day's partition, as recorded in raw.daily_sales._source_file."""
    path = partition_path(landing, day)
    return f"s3://{path}" if str(landing).startswith("s3://") else path


def write_partition(landing: str | Path, day: dt.date, rows: pd.DataFrame) -> None:
    """Write (or replace) a day's partition; readers never see a partial file."""
    fs, _ = landing_filesystem(landing)
    path = partition_path(landing, day)
    table = pa.Table.from_pandas(rows[SOURCE_COLUMNS].astype(str), schema=PARTITION_SCHEMA,
                                 preserve_index=False)
    folder = path.rsplit("/", 1)[0]
    fs.create_dir(folder, recursive=True)
    if isinstance(fs, pafs.LocalFileSystem):
        tmp = f"{folder}/.{PARTITION_FILE}.{uuid.uuid4().hex}.tmp"
        try:
            pq.write_table(table, tmp, filesystem=fs)
            fs.move(tmp, path)  # atomic rename on the same filesystem
        finally:
            if fs.get_file_info(tmp).type != pafs.FileType.NotFound:
                fs.delete_file(tmp)
    else:
        pq.write_table(table, path, filesystem=fs)


def read_partition(landing: str | Path, day: dt.date) -> pd.DataFrame:
    fs, _ = landing_filesystem(landing)
    path = partition_path(landing, day)
    if fs.get_file_info(path).type == pafs.FileType.NotFound:
        # Loading must never treat "not extracted" as "no sales".
        raise FileNotFoundError(f"No landing partition for {day}: {partition_uri(landing, day)}")
    # partitioning=None: read the file as written. Otherwise pyarrow infers the
    # Hive folder name and adds a sales_date column the partition does not hold.
    table = pq.read_table(path, filesystem=fs, partitioning=None)
    if table.schema.names != SOURCE_COLUMNS:
        raise ValueError(f"{partition_uri(landing, day)} has columns {table.schema.names}, "
                         f"expected {SOURCE_COLUMNS}")
    return table.to_pandas()


# --------------------------------------------------------------------- extract
def _read_source(source_csv: str | Path) -> pd.DataFrame:
    # Text in, text out: the landing zone keeps values exactly as delivered.
    df = pd.read_csv(source_csv, dtype=str, keep_default_na=False)
    missing = [c for c in SOURCE_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"{source_csv} is missing columns {missing}")
    return df[SOURCE_COLUMNS]


def extract_partitions(
    source_csv: str | Path,
    landing: str | Path,
    start: str | dt.date,
    end: str | dt.date,
) -> dict[dt.date, int]:
    """Write one landing partition per day in [start, end]. Returns rows per day.

    The source is read once for the whole range, so a multi-year backfill does
    not reread the file per day.
    """
    days = date_range(start, end)
    source = _read_source(source_csv)
    by_day = dict(list(source.groupby("Date", sort=False)))
    counts = {}
    for day in days:
        rows = by_day.get(day.isoformat(), source.iloc[0:0])
        rows = rows.sort_values(["Store"], key=lambda s: s.astype(int))
        write_partition(landing, day, rows)
        counts[day] = len(rows)
    return counts


# ------------------------------------------------------------------------ load
def _is_duckdb(url: str) -> bool:
    return url.startswith("duckdb:///")


def _duckdb_path(url: str) -> str:
    return url[len("duckdb:///"):]


def _read_checked_partition(landing: str | Path, day: dt.date) -> pd.DataFrame:
    df = read_partition(landing, day)
    wrong_day = df["Date"] != day.isoformat()
    if wrong_day.any():
        raise ValueError(f"{partition_uri(landing, day)} holds rows for other dates: "
                         f"{sorted(df.loc[wrong_day, 'Date'].unique())[:3]}")
    return df


def load_partitions(
    warehouse_url: str,
    landing: str | Path,
    start: str | dt.date,
    end: str | dt.date,
) -> dict[dt.date, int]:
    """Replace each day in [start, end] in raw.daily_sales with its partition."""
    days = date_range(start, end)
    loaded_at = dt.datetime.now(dt.timezone.utc).replace(tzinfo=None)
    batches = []
    for day in days:
        df = _read_checked_partition(landing, day)
        df["_partition_date"] = day
        df["_source_file"] = partition_uri(landing, day)
        df["_loaded_at"] = loaded_at
        batches.append((day, df))

    if _is_duckdb(warehouse_url):
        _load_duckdb(_duckdb_path(warehouse_url), batches)
    else:
        _load_sqlalchemy(warehouse_url, batches)
    return {day: len(df) for day, df in batches}


def _load_duckdb(path: str, batches: list[tuple[dt.date, pd.DataFrame]]) -> None:
    import duckdb

    Path(path).parent.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(path)
    try:
        for ddl in _DDL:
            con.execute(ddl)
        con.execute("begin transaction")
        try:
            for day, df in batches:
                con.execute(f"delete from {RAW_SCHEMA}.{RAW_TABLE} where _partition_date = ?", [day])
                con.register("partition_batch", df)
                con.execute(f"insert into {RAW_SCHEMA}.{RAW_TABLE} select * from partition_batch")
                con.unregister("partition_batch")
            con.execute("commit")
        except BaseException:
            con.execute("rollback")
            raise
    finally:
        con.close()


def _load_sqlalchemy(url: str, batches: list[tuple[dt.date, pd.DataFrame]]) -> None:
    from sqlalchemy import create_engine, text

    engine = create_engine(url)
    with engine.begin() as conn:  # one transaction for the whole range
        for ddl in _DDL:
            conn.execute(text(ddl))
        for day, df in batches:
            conn.execute(
                text(f"delete from {RAW_SCHEMA}.{RAW_TABLE} where _partition_date = :day"),
                {"day": day},
            )
            if not df.empty:
                df.to_sql(RAW_TABLE, conn, schema=RAW_SCHEMA, if_exists="append",
                          index=False, method="multi", chunksize=5000)


# ------------------------------------------------------------------- transform
# What a daily run builds: the marts and everything upstream of them ("+"
# includes parents, so the first run on an empty warehouse works too). The
# training table is left to the weekly retraining DAG, so data tests that also
# read it are skipped ("cautious": a test runs only if all its parents are
# selected) instead of comparing a fresh fact table with last week's table.
DAILY_SELECT = ["+fact_daily_sales", "+dim_date", "+dim_store"]
DAILY_EXTRA_ARGS = ["--indirect-selection", "cautious"]


def dbt_args(
    command: str,
    start: str | dt.date | None = None,
    end: str | dt.date | None = None,
    select: Iterable[str] = (),
    project_dir: str | Path | None = None,
    extra_vars: dict | None = None,
    extra_args: Iterable[str] = (),
) -> list[str]:
    """Build a dbt command line that restricts incremental models to [start, end]."""
    project_dir = Path(project_dir or os.getenv("ROSSMANN_DBT_DIR", "dbt"))
    args = [os.getenv("DBT_BIN", "dbt"), command,
            "--project-dir", str(project_dir), "--profiles-dir", str(project_dir)]
    if select:
        args += ["--select", *select]
    dbt_vars = dict(extra_vars or {})
    if start is not None and end is not None:
        dbt_vars.update(start_date=str(parse_date(start)), end_date=str(parse_date(end)))
    if dbt_vars:
        args += ["--vars", json.dumps(dbt_vars)]  # JSON is valid YAML
    return args + list(extra_args)


def run_dbt(*args, **kwargs) -> None:
    """Run dbt (see ``dbt_args``); a failing model or data test raises."""
    subprocess.run(dbt_args(*args, **kwargs), check=True)
