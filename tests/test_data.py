from churn.data import generate_customers


def test_reproducible():
    assert generate_customers(500, seed=7).equals(generate_customers(500, seed=7))


def test_drift_shifts_distribution():
    a, b = generate_customers(5000, seed=1, drift=0), generate_customers(5000, seed=1, drift=1)
    assert b.monthly_charges.mean() > a.monthly_charges.mean() + 20
    assert b.logins_30d.mean() < a.logins_30d.mean()
