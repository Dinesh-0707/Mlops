import pytest

from churn.data import generate_customers
from churn.validation import DataValidationError, validate_dataframe


def test_clean_data_is_valid():
    assert validate_dataframe(generate_customers(500), require_target=True).valid


def test_missing_column():
    df = generate_customers(100).drop(columns=["logins_30d"])
    assert "missing columns" in validate_dataframe(df).errors[0]


def test_nulls_ranges_and_categories():
    df = generate_customers(100)
    df.loc[0, "monthly_charges"] = None
    df.loc[1, "tenure_months"] = -5
    df.loc[2, "contract_type"] = "lifetime"
    errs = " | ".join(validate_dataframe(df).errors)
    assert "null" in errs and "outside" in errs and "unknown categories" in errs


def test_non_binary_target_rejected():
    df = generate_customers(300)
    df.loc[0, "churn"] = 2
    assert not validate_dataframe(df, require_target=True).valid


def test_raise_if_invalid():
    with pytest.raises(DataValidationError):
        validate_dataframe(generate_customers(100).iloc[0:0]).raise_if_invalid()
