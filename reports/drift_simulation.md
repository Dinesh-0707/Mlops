# Drift simulation

Baseline ROC-AUC: **0.826**. First warning: **week 6**. Retrain triggered: **week 6**.

| week | drift_level | drift_share | max_psi | static_auc | static_status | managed_auc | managed_status |
|---|---|---|---|---|---|---|---|
| 1 | 0.0 | 0.0 | 0.0063 | 0.8549 | OK | 0.8549 | OK |
| 2 | 0.0 | 0.0 | 0.0101 | 0.8342 | OK | 0.8342 | OK |
| 3 | 0.05 | 0.0 | 0.0171 | 0.8284 | OK | 0.8284 | OK |
| 4 | 0.1 | 0.0 | 0.0483 | 0.8185 | OK | 0.8185 | OK |
| 5 | 0.2 | 0.0 | 0.1953 | 0.8278 | OK | 0.8278 | OK |
| 6 | 0.35 | 0.33 | 0.5443 | 0.7915 | RETRAIN | 0.7915 | RETRAIN |
| 7 | 0.5 | 0.33 | 1.1808 | 0.7846 | RETRAIN | 0.8062 | WARN |
| 8 | 0.65 | 0.33 | 2.0047 | 0.7678 | RETRAIN | 0.7998 | RETRAIN |
| 9 | 0.8 | 0.33 | 3.3968 | 0.738 | RETRAIN | 0.8191 | OK |
| 10 | 0.9 | 0.56 | 4.0768 | 0.7404 | RETRAIN | 0.8326 | OK |
| 11 | 1.0 | 0.56 | 5.1153 | 0.6912 | RETRAIN | 0.8042 | WARN |
| 12 | 1.0 | 0.67 | 5.1634 | 0.6934 | RETRAIN | 0.811 | WARN |
