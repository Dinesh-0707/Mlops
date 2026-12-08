# Data dictionary

One row is one customer snapshot. The allowed values are enforced by
[`churn/validation.py`](../churn/validation.py) for training data and by the request model in
[`churn/api.py`](../churn/api.py) for predictions. "Generated as" describes the training regime in
[`churn/data.py`](../churn/data.py); the drift setting shifts several of these.

| Column | Type | Allowed | Generated as | Meaning |
|---|---|---|---|---|
| `tenure_months` | integer | 0-120 | 1-72, longer for fixed-term contracts | Months as a customer |
| `monthly_charges` | float | 0-500 | normal(65, 20), clipped to 18-150 | Current monthly bill |
| `total_charges` | float | 0-100,000 | monthly x tenure x 0.95-1.05 | Amount billed to date. Optional in the API |
| `support_tickets_90d` | integer | 0-100 | Poisson(1), capped at 15 | Support tickets in the last 90 days |
| `logins_30d` | integer | 0-1000 | Poisson(18), capped at 60 | Logins in the last 30 days |
| `num_products` | integer | 1-20 | 1 + Poisson(1.2), capped at 6 | Products held |
| `autopay` | integer | 0 or 1 | 55% on | Automatic payment enabled |
| `contract_type` | category | `month-to-month`, `one-year`, `two-year` | 55% / 25% / 20% | Contract length |
| `payment_method` | category | `credit_card`, `bank_transfer`, `electronic_check`, `mailed_check` | 25% / 25% / 30% / 20% | How the customer pays |
| `churn` | integer | 0 or 1 | drawn from a logistic function of the above plus noise | **Target.** 1 = cancelled |

## Transformations

### In the training and serving pipeline (Python)

Defined once in [`churn/train.py`](../churn/train.py) and saved inside the model, so serving applies the same steps:

- numeric columns: standardised (`StandardScaler`);
- categorical columns: one-hot encoded, unknown values ignored (validation rejects them earlier);
- API only: a missing `total_charges` is filled with `monthly_charges x tenure_months`.

### In SQL

The scripts in [`sql/`](../sql) express the same table and checks for a database. They run on SQLite (part of
Python, no server needed). The training pipeline does **not** read from them; `tests/test_sql.py` checks that they
agree with the Python code.

| Script | Does |
|---|---|
| [`01_model_input.sql`](../sql/01_model_input.sql) | `raw_customers` to the `model_input` view, filling `total_charges` |
| [`02_quality_checks.sql`](../sql/02_quality_checks.sql) | Rows breaking each validation rule |
| [`03_segment_churn.sql`](../sql/03_segment_churn.sql) | Churn and lost monthly revenue by contract type and tenure band |

```bash
python sql/run_sql.py
```

## Files the pipeline produces

| File | Contents |
|---|---|
| `models/model.joblib` | Preprocessing and model |
| `models/metadata.json` | Version, metrics, threshold, data hash, library versions |
| `models/reference.csv` | Up to 5,000 training rows, the baseline for drift checks |
| `logs/predictions.jsonl` | One line per scored request: the nine inputs, `churn_probability`, `model_version`, `ts` |
