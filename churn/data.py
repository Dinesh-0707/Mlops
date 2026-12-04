"""Synthetic subscription-customer generator with controllable drift.

`drift` in [0, 1] moves the world from the *training regime* (0) to a *drifted
regime* (1) through both:

* covariate drift  - price increase, more month-to-month contracts, fewer
  logins, more support tickets, fewer autopay customers;
* concept drift    - customers become much more price sensitive and support
  tickets matter more, while engagement (logins) stops being protective.

Concept drift is what actually hurts a model trained on regime 0, which lets us
demonstrate the difference between "inputs moved" and "model got worse".
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from churn import config as C


def _mix(a: list[float], b: list[float], t: float) -> np.ndarray:
    p = (1 - t) * np.array(a) + t * np.array(b)
    return p / p.sum()


def generate_customers(n: int = 10_000, seed: int = C.SEED, drift: float = 0.0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    d = float(np.clip(drift, 0.0, 1.0))

    contract = rng.choice(C.CONTRACT_TYPES, n, p=_mix([0.55, 0.25, 0.20], [0.80, 0.12, 0.08], d))
    payment = rng.choice(C.PAYMENT_METHODS, n, p=_mix([0.25, 0.25, 0.30, 0.20], [0.15, 0.15, 0.50, 0.20], d))
    mtm = contract == "month-to-month"
    two = contract == "two-year"

    tenure = np.where(mtm, rng.gamma(2.0, 8.0, n), rng.gamma(4.0, 10.0, n))
    tenure = np.clip(np.round(tenure), 1, 72).astype(int)
    monthly = np.clip(rng.normal(65 + 30 * d, 20, n), 18, 150).round(2)
    total = (monthly * tenure * rng.uniform(0.95, 1.05, n)).round(2)
    tickets = np.clip(rng.poisson(1.0 + 1.5 * d, n), 0, 15)
    logins = np.clip(rng.poisson(18 - 9 * d, n), 0, 60)
    products = np.clip(1 + rng.poisson(1.2, n), 1, 6)
    autopay = rng.binomial(1, 0.55 - 0.25 * d, n)

    # Coefficients move linearly from the training regime (d=0) to the drifted regime (d=1).
    # Several effects shrink or flip sign, so the learned ranking genuinely breaks (concept drift).
    def w(a: float, b: float) -> float:
        return (1 - d) * a + d * b

    logit = (
        -1.1
        + w(1.2, 0.2) * mtm                           # contract lock-in stops protecting
        - 0.9 * two
        + w(0.015, 0.05) * (monthly - 65)             # price sensitivity grows
        - w(0.03, 0.0) * tenure                       # loyalty stops protecting
        + w(0.30, 0.65) * tickets                     # tickets matter more
        - w(0.07, -0.05) * logins                     # engaged users now shop around
        - w(0.5, 0.0) * autopay
        - 0.2 * (products - 2)
        + 0.45 * (payment == "electronic_check")
        + 0.8 * d
        # non-linear effects / interactions (where tree models beat a linear one)
        + w(1.0, 0.0) * (tenure <= 6)                 # early-life churn spike fades
        + 1.0 * (tickets >= 3)
        + 0.9 * (mtm & (monthly > 85 + 10 * d))
        - w(0.8, 0.0) * ((products >= 3) & (logins >= 15))
        + rng.normal(0, 0.3, n)
    )
    churn = rng.binomial(1, 1 / (1 + np.exp(-logit)))

    return pd.DataFrame(
        {
            "tenure_months": tenure,
            "monthly_charges": monthly,
            "total_charges": total,
            "support_tickets_90d": tickets,
            "logins_30d": logins,
            "num_products": products,
            "autopay": autopay,
            "contract_type": contract,
            "payment_method": payment,
            C.TARGET: churn,
        }
    )


if __name__ == "__main__":  # python -m churn.data
    C.DATA_DIR.mkdir(parents=True, exist_ok=True)
    out = C.DATA_DIR / "customers.csv"
    df = generate_customers()
    df.to_csv(out, index=False)
    print(f"wrote {len(df):,} rows to {out}  (churn rate {df[C.TARGET].mean():.1%})")
