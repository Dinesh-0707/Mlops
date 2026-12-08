"""Run the SQL transformations on the synthetic customers in an in-memory SQLite database.

    python sql/run_sql.py [--data customers.csv]
"""
from __future__ import annotations

import argparse
import sqlite3
import sys
from pathlib import Path

import pandas as pd

SQL_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SQL_DIR.parent))

from churn.data import generate_customers  # noqa: E402


def build(df: pd.DataFrame) -> sqlite3.Connection:
    con = sqlite3.connect(":memory:")
    df.to_sql("raw_customers", con, index=False)
    con.executescript((SQL_DIR / "01_model_input.sql").read_text(encoding="utf-8"))
    return con


def query(con: sqlite3.Connection, name: str) -> pd.DataFrame:
    return pd.read_sql_query((SQL_DIR / name).read_text(encoding="utf-8"), con)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, help="CSV with the model columns; synthetic data if omitted")
    args = ap.parse_args()
    con = build(pd.read_csv(args.data) if args.data else generate_customers(12_000))
    for name in ("02_quality_checks.sql", "03_segment_churn.sql"):
        print(f"\n== {name} ==")
        print(query(con, name).to_string(index=False))


if __name__ == "__main__":
    main()
