"""DuckDB SQL warehouse runner for staging, feature engineering, and elasticity marts."""

from __future__ import annotations

import logging
from pathlib import Path

import duckdb

from demand_pricing.config import Settings, load_settings

logger = logging.getLogger(__name__)

SQL_PIPELINE_FILES = (
    "01_staging_clean.sql",
    "02_feature_engineering.sql",
    "03_elasticity_dataset.sql",
)


def build_warehouse(
    settings: Settings | None = None,
    raw_dir: Path | None = None,
    db_path: Path | None = None,
    processed_dir: Path | None = None,
) -> dict[str, int]:
    """Load raw Parquet files into DuckDB, run SQL pipeline, and export processed marts."""
    settings = settings or load_settings()
    raw_path = Path(raw_dir or settings.paths.raw_dir)
    proc_path = Path(processed_dir or settings.paths.processed_dir)
    warehouse_db = Path(db_path or settings.paths.warehouse_db)
    sql_dir = settings.paths.sql_dir

    proc_path.mkdir(parents=True, exist_ok=True)
    warehouse_db.parent.mkdir(parents=True, exist_ok=True)

    con = duckdb.connect(str(warehouse_db))
    try:
        # Register raw parquet files as DuckDB tables
        for table_name in ("dim_products", "dim_regions", "fact_sales_daily"):
            parquet_file = raw_path / f"{table_name}.parquet"
            if not parquet_file.exists():
                raise FileNotFoundError(
                    f"Missing raw parquet file: {parquet_file}. Run generate_data first."
                )
            con.execute(
                f"CREATE OR REPLACE TABLE raw_{table_name} AS "
                f"SELECT * FROM read_parquet('{parquet_file.as_posix()}')"
            )

        # Execute SQL transformation scripts sequentially
        for sql_file in SQL_PIPELINE_FILES:
            script_path = sql_dir / sql_file
            logger.info("Executing SQL script: %s", script_path.name)
            sql_text = script_path.read_text(encoding="utf-8")
            con.execute(sql_text)

        # Export analytical marts to Parquet for fast Python loading
        marts = ("mart_demand_features", "mart_elasticity_dataset")
        row_counts: dict[str, int] = {}
        for mart in ("stg_sales_daily", *marts):
            count = int(con.execute(f"SELECT COUNT(*) FROM {mart}").fetchone()[0])
            row_counts[mart] = count

        for mart in marts:
            out_parquet = proc_path / f"{mart}.parquet"
            con.execute(
                f"COPY {mart} TO '{out_parquet.as_posix()}' (FORMAT PARQUET)"
            )
            logger.info("Exported %s (%d rows) -> %s", mart, row_counts[mart], out_parquet)

        return row_counts
    finally:
        con.close()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    counts = build_warehouse()
    for table, count in counts.items():
        print(f"{table}: {count:,} rows")


if __name__ == "__main__":
    main()
