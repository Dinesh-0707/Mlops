"""Baseline vs. advanced model comparison and validation report.

Uses the same data, split and candidate definitions as `churn.train`, and adds
two naive baselines, bootstrap confidence intervals, a repeat over several seeds,
segment performance and calibration. Writes:

    docs/model_report.md         human-readable report
    docs/model_comparison.json   the same numbers

Run:  python -m churn.evaluate
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.metrics import average_precision_score, brier_score_loss, f1_score, roc_auc_score

from churn import config as C
from churn.data import generate_customers
from churn.train import best_f1_threshold, build_candidates, make_pipeline, split_data

CONTRACT_RULE = "contract_type_rule"
NAMES = {
    "no_skill": "No skill (training churn rate for everyone)",
    CONTRACT_RULE: "One rule (churn rate of the contract type)",
    "logistic_regression": "Logistic regression",
    "random_forest": "Random forest",
    "xgboost": "XGBoost",
}


def fit_and_score(df: pd.DataFrame, seed: int):
    """Fit every model on the training split; return validation and test probabilities."""
    X_tr, X_val, X_te, y_tr, y_val, y_te = split_data(df[C.FEATURES], df[C.TARGET].astype(int), seed)
    scores: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    dummy = DummyClassifier(strategy="prior").fit(X_tr, y_tr)
    scores["no_skill"] = (dummy.predict_proba(X_val)[:, 1], dummy.predict_proba(X_te)[:, 1])
    rate = y_tr.groupby(X_tr["contract_type"]).mean()
    scores[CONTRACT_RULE] = (X_val["contract_type"].map(rate).to_numpy(), X_te["contract_type"].map(rate).to_numpy())

    for name, est in build_candidates(seed).items():
        pipe = make_pipeline(est).fit(X_tr, y_tr)
        scores[name] = (pipe.predict_proba(X_val)[:, 1], pipe.predict_proba(X_te)[:, 1])
    return scores, X_te, y_val.to_numpy(), y_te.to_numpy()


def top_share_precision(y: np.ndarray, p: np.ndarray, share: float = 0.10) -> float:
    """Churn rate among the highest-scored `share` of customers (ties broken in row order)."""
    k = max(1, int(round(len(y) * share)))
    return float(y[np.argsort(-p, kind="stable")[:k]].mean())


def bootstrap_auc(y: np.ndarray, probas: dict[str, np.ndarray], n_boot: int, seed: int) -> dict[str, np.ndarray]:
    """ROC-AUC on resampled test rows. Every model sees the same resamples, so differences are paired."""
    rng = np.random.default_rng(seed)
    out: dict[str, list[float]] = {name: [] for name in probas}
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        for name, p in probas.items():
            out[name].append(roc_auc_score(y[idx], p[idx]))
    return {name: np.array(v) for name, v in out.items()}


def interval(values: np.ndarray) -> list[float]:
    return [float(np.quantile(values, 0.025)), float(np.quantile(values, 0.975))]


def evaluate(n_samples: int = 12_000, seed: int = C.SEED, n_boot: int = 1000, n_seeds: int = 10) -> dict:
    df = generate_customers(n_samples, seed=seed)
    scores, X_te, y_val, y_te = fit_and_score(df, seed)
    test_p = {name: s[1] for name, s in scores.items()}
    boot = bootstrap_auc(y_te, test_p, n_boot, seed)

    models, thresholds = {}, {}
    for name, (val_p, p) in scores.items():
        thresholds[name] = thr = best_f1_threshold(y_val, val_p)
        models[name] = {
            "val_roc_auc": float(roc_auc_score(y_val, val_p)),
            "test_roc_auc": float(roc_auc_score(y_te, p)),
            "test_roc_auc_ci95": interval(boot[name]),
            "test_pr_auc": float(average_precision_score(y_te, p)),
            "test_f1": float(f1_score(y_te, (p >= thr).astype(int))),
            "test_brier": float(brier_score_loss(y_te, p)),
            "test_precision_top10": top_share_precision(y_te, p),
        }

    selected = max(build_candidates(seed), key=lambda k: models[k]["val_roc_auc"])
    sel_p = test_p[selected]
    diff = boot[selected] - boot["logistic_regression"]

    segments = []
    for value in C.CONTRACT_TYPES:
        m = (X_te["contract_type"] == value).to_numpy()
        pred = sel_p[m] >= thresholds[selected]
        segments.append({
            "contract_type": value, "n": int(m.sum()), "churn_rate": float(y_te[m].mean()),
            "mean_score": float(sel_p[m].mean()), "roc_auc": float(roc_auc_score(y_te[m], sel_p[m])),
            "flagged_share": float(pred.mean()),
            "recall": float(pred[y_te[m] == 1].mean()) if y_te[m].any() else None,
        })

    bins = pd.qcut(sel_p, 10, labels=False, duplicates="drop")
    calibration = [
        {"decile": int(b) + 1, "n": int((bins == b).sum()), "mean_score": float(sel_p[bins == b].mean()),
         "churn_rate": float(y_te[bins == b].mean())}
        for b in np.unique(bins)
    ]

    repeats: dict[str, list[float]] = {name: [] for name in scores}
    wins = {name: 0 for name in build_candidates(seed)}
    for s in range(seed, seed + n_seeds):
        sc, _, yv, yt = fit_and_score(generate_customers(n_samples, seed=s), s)
        for name, (_, p) in sc.items():
            repeats[name].append(float(roc_auc_score(yt, p)))
        wins[max(wins, key=lambda k: roc_auc_score(yv, sc[k][0]))] += 1

    return {
        "n_samples": n_samples, "seed": seed, "n_bootstrap": n_boot, "n_test_rows": int(len(y_te)),
        "test_churn_rate": float(y_te.mean()), "selected": selected, "threshold": float(thresholds[selected]),
        "models": models,
        "selected_minus_logistic_auc": {
            "estimate": models[selected]["test_roc_auc"] - models["logistic_regression"]["test_roc_auc"],
            "ci95": interval(diff),
        },
        "segments": segments, "calibration": calibration,
        "seeds": {
            "n": n_seeds, "validation_wins": wins,
            "test_roc_auc": {k: {"mean": float(np.mean(v)), "std": float(np.std(v))} for k, v in repeats.items()},
        },
    }


def render(r: dict) -> str:
    d = r["selected_minus_logistic_auc"]
    lines = [
        "# Model comparison and validation",
        "",
        "Generated by `python -m churn.evaluate`. **All data is synthetic** ([datasets.md](datasets.md)), so these",
        "numbers show how the methods behave on a known simulator, not how well they would do on real customers.",
        "Logistic regression and XGBoost are nearly tied, so another platform (the Linux Docker image) may select",
        "the other one. See the [model card](model_card.md).",
        "",
        "## Method",
        "",
        f"- {r['n_samples']:,} generated customers (seed {r['seed']}), stratified 60/20/20 train, validation and test.",
        f"- Test set: {r['n_test_rows']:,} rows, churn rate {r['test_churn_rate']:.1%}.",
        "- The deployed candidate is picked on validation ROC-AUC; its threshold is the validation F1 optimum.",
        "  The test set plays no part in either choice.",
        "- `churn.train` also runs 5-fold cross-validation on the training split; see `models/metadata.json`.",
        f"- 95% intervals are percentile bootstrap over test rows ({r['n_bootstrap']:,} resamples).",
        "- The split is random, not by time: the generator has no dates, so forecasting ahead is not tested here.",
        "  The [drift simulation](../reports/drift_simulation.md) covers change over time.",
        "",
        "## Baselines against advanced models (test set)",
        "",
        "| Model | Val ROC-AUC | Test ROC-AUC (95% CI) | PR-AUC | F1 | Brier | Churn rate in top 10% |",
        "|---|---|---|---|---|---|---|",
    ]
    for name, m in r["models"].items():
        lo, hi = m["test_roc_auc_ci95"]
        label = NAMES[name] + (" (selected)" if name == r["selected"] else "")
        lines.append(
            f"| {label} | {m['val_roc_auc']:.3f} | {m['test_roc_auc']:.3f} ({lo:.3f}-{hi:.3f}) | "
            f"{m['test_pr_auc']:.3f} | {m['test_f1']:.3f} | {m['test_brier']:.3f} | {m['test_precision_top10']:.1%} |"
        )
    verdict = (
        "The interval includes zero, so the test set does not show that the more complex model is better."
        if d["ci95"][0] <= 0 <= d["ci95"][1]
        else "The interval excludes zero."
    )
    lines += [
        "",
        f"{NAMES[r['selected']]} minus logistic regression, test ROC-AUC: {d['estimate']:+.4f} "
        f"(95% CI {d['ci95'][0]:+.4f} to {d['ci95'][1]:+.4f}). {verdict}",
        "",
        f"## Repeated over {r['seeds']['n']} seeds (new data and split each time)",
        "",
        "| Model | Test ROC-AUC, mean | Std dev | Best on validation |",
        "|---|---|---|---|",
    ]
    for name, v in r["seeds"]["test_roc_auc"].items():
        wins = r["seeds"]["validation_wins"].get(name)
        lines.append(f"| {NAMES[name]} | {v['mean']:.3f} | {v['std']:.3f} | "
                     f"{'-' if wins is None else wins} |")
    lines += [
        "",
        f"## {NAMES[r['selected']]} by contract type (test set, threshold {r['threshold']:.3f})",
        "",
        "| Contract | Rows | Churn rate | Mean score | ROC-AUC | Flagged | Churners caught (recall) |",
        "|---|---|---|---|---|---|---|",
    ]
    for s in r["segments"]:
        recall = "-" if s["recall"] is None else f"{s['recall']:.1%}"
        lines.append(
            f"| {s['contract_type']} | {s['n']:,} | {s['churn_rate']:.1%} | {s['mean_score']:.1%} | "
            f"{s['roc_auc']:.3f} | {s['flagged_share']:.1%} | {recall} |"
        )
    lines += ["", f"## {NAMES[r['selected']]} calibration (test set)", "",
              "| Score decile | Rows | Mean predicted | Actual churn rate |", "|---|---|---|---|"]
    lines += [f"| {c['decile']} | {c['n']} | {c['mean_score']:.1%} | {c['churn_rate']:.1%} |" for c in r["calibration"]]
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", type=Path, default=C.ROOT / "docs")
    args = ap.parse_args()
    result = evaluate()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "model_comparison.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    report = render(result)
    (args.out_dir / "model_report.md").write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
