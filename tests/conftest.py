import pytest

from churn.data import generate_customers
from churn.train import train


@pytest.fixture(scope="session")
def trained_dir(tmp_path_factory):
    d = tmp_path_factory.mktemp("model")
    train(generate_customers(3000, seed=1), out_dir=d, cv_folds=3, use_mlflow=False)
    return d
