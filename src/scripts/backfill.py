#!/usr/bin/env python3
"""Backfill a date range: extract -> load -> dbt build.

The same three steps the daily Airflow DAG runs for one logical date, run here
for a whole range in one pass (the source is read once and dbt runs once).
Every step is idempotent, so a range can be rerun at any time.

Examples (from the repository root)::

    # Full Kaggle history into the local DuckDB warehouse
    python src/scripts/backfill.py

    # Reprocess one week after a corrected source file
    python src/scripts/backfill.py --start 2015-03-02 --end 2015-03-08

    # Landing zone in MinIO instead of a local folder
    ROSSMANN_S3_ENDPOINT=http://localhost:9000 AWS_ACCESS_KEY_ID=minioadmin \\
        AWS_SECRET_ACCESS_KEY=minioadmin python src/scripts/backfill.py --landing s3://landing/rossmann

    # Into the compose Postgres
    DBT_TARGET=docker python src/scripts/backfill.py \\
        --warehouse postgresql+psycopg2://rossmann:changeme123@localhost:5433/rossmann
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.incremental import extract_partitions, load_partitions, run_dbt  # noqa: E402


def _source_bounds(source_csv: str) -> tuple[str, str]:
    dates = pd.read_csv(source_csv, usecols=["Date"], dtype=str)["Date"]
    return dates.min(), dates.max()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--source", default=os.getenv("ROSSMANN_SOURCE_CSV", "rossmann-store-sales/train.csv"),
                        help="Source system export (default: the Kaggle train.csv)")
    parser.add_argument("--landing", default=os.getenv("ROSSMANN_LANDING_DIR", "data/landing"),
                        help="Landing zone: a folder or s3://bucket/prefix (Parquet partitions)")
    parser.add_argument("--warehouse", default=None,
                        help="duckdb:///path or a SQLAlchemy URL. Default: the DuckDB file the dbt dev target uses")
    parser.add_argument("--start", help="First day (default: earliest date in the source)")
    parser.add_argument("--end", help="Last day (default: latest date in the source)")
    parser.add_argument("--raw-dir", default=None, help="Folder with store.csv for the DuckDB target")
    parser.add_argument("--skip-dbt", action="store_true", help="Extract and load only")
    args = parser.parse_args(argv)

    warehouse = args.warehouse or f"duckdb:///{os.getenv('DBT_DUCKDB_PATH', 'dbt/rossmann.duckdb')}"
    start, end = args.start, args.end
    if not (start and end):
        first, last = _source_bounds(args.source)
        start, end = start or first, end or last

    extracted = extract_partitions(args.source, args.landing, start, end)
    print(f"Extracted {len(extracted)} partitions, {sum(extracted.values()):,} rows, {start} .. {end}")
    loaded = load_partitions(warehouse, args.landing, start, end)
    print(f"Loaded {len(loaded)} partitions, {sum(loaded.values()):,} rows into raw.daily_sales")

    if not args.skip_dbt:
        extra_vars = {"raw_dir": args.raw_dir} if args.raw_dir else None
        run_dbt("build", start, end, extra_vars=extra_vars)


if __name__ == "__main__":
    main()
