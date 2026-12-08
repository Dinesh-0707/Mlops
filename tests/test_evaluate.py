from churn.evaluate import evaluate, render


def test_comparison_includes_baselines_and_intervals():
    r = evaluate(n_samples=1500, n_boot=30, n_seeds=2)
    assert set(r["models"]) == {"no_skill", "contract_type_rule", "logistic_regression", "random_forest", "xgboost"}
    assert r["models"]["no_skill"]["test_roc_auc"] == 0.5
    assert r["models"][r["selected"]]["test_roc_auc"] > r["models"]["contract_type_rule"]["test_roc_auc"]
    for m in r["models"].values():
        lo, hi = m["test_roc_auc_ci95"]
        assert lo <= hi
    assert sum(r["seeds"]["validation_wins"].values()) == 2
    assert "Baselines against advanced models" in render(r)
