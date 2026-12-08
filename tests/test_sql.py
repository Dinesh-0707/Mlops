"""The SQL in sql/ must agree with the Python pipeline."""
import importlib.util

import numpy as np
import pytest

from churn import config as C
from churn.data import generate_customers

spec = importlib.util.spec_from_file_location("run_sql", C.ROOT / "sql" / "run_sql.py")
run_sql = importlib.util.module_from_spec(spec)
spec.loader.exec_module(run_sql)


def test_model_input_matches_python_features():
    df = generate_customers(500, seed=5)
    got = run_sql.pd.read_sql_query("SELECT * FROM model_input", run_sql.build(df))
    assert list(got.columns) == C.FEATURES + [C.TARGET]
    assert np.allclose(got["total_charges"], df["total_charges"])


def test_missing_total_charges_is_filled():
    df = generate_customers(5, seed=5)
    df["total_charges"] = np.nan
    got = run_sql.pd.read_sql_query("SELECT * FROM model_input", run_sql.build(df))
    assert got["total_charges"].tolist() == pytest.approx((df["monthly_charges"] * df["tenure_months"]).tolist())


def test_quality_checks():
    df = generate_customers(300, seed=6)
    checks = run_sql.query(run_sql.build(df), "02_quality_checks.sql")
    assert set(checks["column_name"]) == set(C.FEATURES) and checks["bad_rows"].sum() == 0

    df.loc[0, "tenure_months"] = -1
    df.loc[1, "contract_type"] = "weekly"
    bad = run_sql.query(run_sql.build(df), "02_quality_checks.sql").set_index("column_name")["bad_rows"]
    assert bad["tenure_months"] == 1 and bad["contract_type"] == 1 and bad.sum() == 2


def test_segment_totals():
    df = generate_customers(2000, seed=7)
    seg = run_sql.query(run_sql.build(df), "03_segment_churn.sql")
    assert seg["customers"].sum() == len(df) and seg["churned"].sum() == df[C.TARGET].sum()
