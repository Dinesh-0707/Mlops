import pandas as pd

from churn.data import generate_customers
from churn.monitoring import decide, drift_table, psi_categorical, psi_numeric


def test_psi_zero_for_same_distribution():
    s = generate_customers(5000, seed=1).monthly_charges
    assert psi_numeric(s, s) < 1e-6
    c = pd.Series(["a", "b"] * 100)
    assert psi_categorical(c, c) < 1e-6


def test_no_drift_vs_heavy_drift():
    ref = generate_customers(5000, seed=1)
    same = drift_table(ref, generate_customers(5000, seed=2))
    shifted = drift_table(ref, generate_customers(5000, seed=3, drift=1.0))
    assert same["drifted"].sum() == 0
    assert shifted["drifted"].mean() >= 0.5


def _t(share_drifted):
    n = 10
    return pd.DataFrame({"feature": [f"f{i}" for i in range(n)],
                         "psi": 0.0, "drifted": [i < share_drifted * n for i in range(n)]})


def test_policy():
    assert decide(_t(0), 0.85, 0.85).status == "OK"
    assert decide(_t(0.4), 0.85, 0.85).status == "WARN"        # drift but no degradation
    assert decide(_t(0), 0.85, 0.82).status == "WARN"          # mild degradation
    assert decide(_t(0.4), 0.85, 0.82).status == "RETRAIN"     # both
    assert decide(_t(0), 0.85, 0.79).status == "RETRAIN"       # confirmed degradation
    assert decide(_t(0.6), 0.85, None).status == "RETRAIN"     # severe drift, labels delayed
    assert decide(_t(0.4), 0.85, None).status == "WARN"
