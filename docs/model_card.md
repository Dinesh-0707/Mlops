# Model card

Churn classifier. Trained on synthetic data (seed 42). Full numbers: [model_report.md](model_report.md).

## Intended use

Demonstrating how a subscription business could rank customers for retention work and decide when to retrain.
Intended users are described in the [README](../README.md#the-problem-and-who-it-is-for).

**Not for use** on real customers, for pricing, credit or eligibility decisions, or for any automated action
without a person reviewing it. The model has never seen real subscription data.

## Model

| | |
|---|---|
| Predicts | probability that a customer cancels (no time horizon is defined in the data) |
| Type | logistic regression or XGBoost in a scikit-learn pipeline, whichever has the higher validation ROC-AUC |
| Training data | 7,200 synthetic rows, churn rate 16.7% ([datasets.md](datasets.md)) |
| Inputs | nine account, billing and usage fields ([data_dictionary.md](data_dictionary.md)) |
| Decision threshold | the validation F1 optimum (0.27 logistic, 0.29 XGBoost). Not based on offer cost or customer value |
| Risk bands | low below 0.30, medium 0.30 to 0.60, high 0.60 and above. Chosen by hand |
| Version | set at each training run; `GET /model` shows which model a server is running |

**The selected model differs by platform.** The two candidates' validation ROC-AUCs are less than 0.001 apart.

| Build | Selected | Test ROC-AUC |
|---|---|---|
| Windows, Python 3.12 (committed reports and demo video) | XGBoost | 0.826 |
| Linux Docker image, Python 3.11 (live demo, checked 8 December 2026) | logistic regression | 0.825 |

The dashboard on the live demo therefore shows a logistic regression model next to a drift simulation that was
computed with XGBoost.

## Performance on the 2,400-row test set (Windows build)

| Model | ROC-AUC | PR-AUC | Churn rate in top 10% |
|---|---|---|---|
| No skill | 0.500 | 0.167 | 16.2% |
| Contract type only | 0.713 | 0.264 | 27.1% |
| Logistic regression | 0.825 | 0.485 | 55.4% |
| XGBoost | 0.826 (95% CI 0.806-0.847) | 0.500 | 58.8% |

**XGBoost is not clearly better than logistic regression.** The test ROC-AUC difference is 0.001
(95% CI -0.010 to +0.013), and over 10 seeds XGBoost won validation 6 times, logistic regression 3 and random
forest 1.

## Uneven performance across contract types

| Contract | Actual churn | Logistic: ROC-AUC | Logistic: churners caught | XGBoost: ROC-AUC | XGBoost: churners caught |
|---|---|---|---|---|---|
| month-to-month | 27.1% | 0.741 | 71.3% | 0.746 | 62.7% |
| one-year | 4.4% | 0.688 | 3.7% | 0.658 | 11.1% |
| two-year | 2.4% | 0.791 | 0.0% | 0.770 | 9.1% |

A single threshold misses nearly all churners on fixed-term contracts. The overall ROC-AUC of 0.83 is higher than
any of these because much of it comes from telling the contract types apart.

## Monitoring and retraining

Per-feature PSI against the training sample, plus ROC-AUC once outcomes are known, gives OK, WARN or RETRAIN
([policy](../README.md#drift-simulation--retraining-policy)). In the 12-week
[simulation](../reports/drift_simulation.md) the never-retrained model fell from 0.826 to 0.69 and the retrained one
ended at 0.81.

Read that result with care:

- the simulation assumes **outcomes are known the same week**. Real churn is observed weeks or months later, so
  degradation would be noticed, and retraining done, much later;
- the drift and the thresholds were designed in the same project, so it shows the mechanism works, not that these
  thresholds are right for a real business;
- retraining in the simulation is automatic. A real deployment should review a new model before it replaces the old;
- the live API's `/monitoring/drift` checks inputs only. It does not retrain anything.

## Risks

| Risk | What could happen | Mitigation here |
|---|---|---|
| Treating results as real evidence | Decisions based on invented relationships | Synthetic data stated in the README, dataset notes and this card |
| Reading scores as causes | "Turn on autopay and they will stay" | None in the model. Test any intervention with an experiment |
| Targeting by risk alone | Offers go to people who would stay anyway, or leave regardless | None. This is not an uplift model |
| Neglecting fixed-term customers | Their churn is mostly missed | Reported above; use per-segment thresholds before real use |
| Threshold and bands disagree | A score of 0.29 can be "likely to cancel" but "low" risk | Reported here; align them before real use |
| Unprotected public API | Anyone can call the demo and add to its prediction log, skewing the live drift check | Demo only. Add authentication and rate limits |
| Logged inputs | Real customer details sent to the API would be written to disk | Do not send real data. No retention or deletion policy exists |
| Loading model files | `joblib` files can run code when loaded | Only load bundles built by this pipeline |

## Not assessed

Fairness across protected characteristics (none are simulated), performance on any real data, load and latency,
and security testing of the API.
