"""Download the Olist dataset and build a local DuckDB file from it.

    python -m ontology_agent.warehouse
"""

from __future__ import annotations

import urllib.request
import zipfile
from pathlib import Path

import duckdb

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
RAW = DATA / "raw"
DB_PATH = DATA / "warehouse.duckdb"
URL = "https://www.kaggle.com/api/v1/datasets/download/olistbr/brazilian-ecommerce"

# Geolocation is left out: nothing here uses coordinates, and it has 1M rows.
TABLES = {
    "customers": "olist_customers_dataset.csv",
    "orders": "olist_orders_dataset.csv",
    "order_items": "olist_order_items_dataset.csv",
    "order_payments": "olist_order_payments_dataset.csv",
    "order_reviews": "olist_order_reviews_dataset.csv",
    "products": "olist_products_dataset.csv",
    "sellers": "olist_sellers_dataset.csv",
    "product_category_name_translation": "product_category_name_translation.csv",
}


def download() -> None:
    if all((RAW / name).exists() for name in TABLES.values()):
        return
    RAW.mkdir(parents=True, exist_ok=True)
    archive = DATA / "olist.zip"
    if not archive.exists():
        print("Downloading the Olist dataset (43 MB)...")
        partial = archive.with_suffix(".part")
        urllib.request.urlretrieve(URL, partial)
        partial.rename(archive)
    with zipfile.ZipFile(archive) as zipped:
        for name in TABLES.values():
            (RAW / name).write_bytes(zipped.read(name))


def build(path: Path = DB_PATH) -> Path:
    download()
    path.unlink(missing_ok=True)
    with duckdb.connect(str(path)) as con:
        for table, name in TABLES.items():
            con.execute(
                f"CREATE TABLE {table} AS SELECT * FROM "
                "read_csv(?, header=true, quote='\"', escape='\"', sample_size=-1)",
                [str(RAW / name)],
            )
            rows = con.execute(f"SELECT count(*) FROM {table}").fetchone()[0]
            print(f"  {table:<36}{rows:>9,} rows")
    return path


def connect(path: Path = DB_PATH) -> duckdb.DuckDBPyConnection:
    """Open the warehouse so that queries can neither change it nor read other files."""
    if not path.exists():
        raise FileNotFoundError("No warehouse yet. Run: python -m ontology_agent.warehouse")
    return duckdb.connect(
        str(path),
        read_only=True,
        config={"enable_external_access": "false", "lock_configuration": "true"},
    )


if __name__ == "__main__":
    print(f"Built {build()}")
