"""Advanced feature: simulate model drift and show *when* retraining should happen.

A 12-week production replay. Each week a batch of customers arrives from a world
that drifts further from the training regime. For every week we:

  1. compute per-feature PSI + Evidently report vs. the training reference,
  2. score with the deployed ("static") model and measure ROC-AUC once labels land,
  3. apply the retraining policy (OK / WARN / RETRAIN),
  4. on the first RETRAIN, retrain on the most recent labelled weeks and keep
     monitoring with the new model ("managed" model).

Outputs in reports/: drift_simulation.csv|md|png, evidently_drift_week_N.html

Run:  python -m churn.simulate_drift
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from churn import config as C
from churn.data import generate_customers
from churn.monitoring import (
    decide,
    drift_table,
    evidently_report,
    feature_distribution,
    performance,
    probability_histogram,
)
from churn.predictor import Predictor
from churn.train import train

DRIFT_SCHEDULE = [0.0, 0.0, 0.05, 0.10, 0.20, 0.35, 0.50, 0.65, 0.80, 0.90, 1.0, 1.0]


def run(model_dir: Path, reports_dir: Path, batch_size: int = 3000, use_mlflow: bool = True,
        retrain_window: int = 3, cooldown: int = 2) -> pd.DataFrame:
    reports_dir.mkdir(parents=True, exist_ok=True)
    pred = Predictor(model_dir)
    reference = pd.read_csv(pred.reference_path)
    baseline = pred.metadata["baseline_roc_auc"]
    managed, managed_ref, managed_baseline = pred, reference, baseline
    managed_since = -cooldown

    history: list[pd.DataFrame] = []
    details: list[dict] = []
    ref_hist = probability_histogram(pred.predict_proba(reference[C.FEATURES]))
    rows, retrain_week, retrain_weeks = [], None, []
    for week, d in enumerate(DRIFT_SCHEDULE, start=1):
        batch = generate_customers(batch_size, seed=1000 + week, drift=d)
        history.append(batch)
        X, y = batch[C.FEATURES], batch[C.TARGET]

        # static = never retrained; managed = follows the policy
        s_proba = pred.predict_proba(X)
        m_proba = managed.predict_proba(X)
        s_perf = performance(y, s_proba, pred.threshold)
        m_perf = performance(y, m_proba, managed.threshold)
        static_auc, m_auc = s_perf["roc_auc"], m_perf["roc_auc"]
        drift = drift_table(reference, X)
        static_dec = decide(drift, baseline, static_auc)
        m_drift = drift_table(managed_ref, X)
        m_dec = decide(m_drift, managed_baseline, m_auc)
        top = drift.sort_values("psi", ascending=False)
        details.append({
            "week": week,
            "pred_hist": {"reference": ref_hist, "static": probability_histogram(s_proba),
                          "managed": probability_histogram(m_proba)},
            "features": [{"name": r.feature, "psi": float(r.psi), "drifted": bool(r.drifted),
                          **feature_distribution(reference, X, r.feature)} for r in top.itertuples()],
        })

        rows.append({
            "week": week, "drift_level": d, "churn_rate": round(y.mean(), 3),
            "drift_share": round(drift["drifted"].mean(), 2),
            "max_psi": drift["psi"].max(), "top_drift_feature": drift.sort_values("psi").iloc[-1]["feature"],
            "static_auc": round(static_auc, 4), "static_status": static_dec.status,
            **{f"static_{k}": round(s_perf[k], 4) for k in ("precision", "recall", "f1")},
            **{f"managed_{k}": round(m_perf[k], 4) for k in ("precision", "recall", "f1")},
            "managed_auc": round(m_auc, 4), "managed_model": managed.version,
            "managed_status": m_dec.status, "reasons": "; ".join(static_dec.reasons),
        })

        if static_dec.status == "RETRAIN" and retrain_week is None:
            retrain_week = week  # first moment the policy says the deployed model should be replaced
            evidently_report(reference, X, reports_dir / f"evidently_drift_week_{week}.html")

        # managed model: retrain whenever the policy fires (with a cooldown so we don't thrash)
        if m_dec.status == "RETRAIN" and week - managed_since >= cooldown and week < len(DRIFT_SCHEDULE):
            recent = pd.concat(history[-retrain_window:], ignore_index=True)
            print(f"week {week}: RETRAIN triggered ({'; '.join(m_dec.reasons)}) "
                  f"-> retraining on last {retrain_window} weeks ({len(recent):,} rows)")
            meta = train(recent, out_dir=reports_dir / "retrained_model", run_tag=f"retrain-week-{week}",
                         use_mlflow=use_mlflow)
            managed = Predictor(reports_dir / "retrained_model")
            managed_ref, managed_baseline, managed_since = recent[C.FEATURES], meta["baseline_roc_auc"], week
            retrain_weeks.append(week)
            rows[-1]["managed_note"] = "retrained after this week's evaluation"

    df = pd.DataFrame(rows)
    df.to_csv(reports_dir / "drift_simulation.csv", index=False)
    (reports_dir / "drift_details.json").write_text(json.dumps(details))
    _plot(df, baseline, retrain_week, retrain_weeks, reports_dir / "drift_simulation.png")
    _markdown(df, baseline, retrain_week, reports_dir / "drift_simulation.md")
    return df


def _plot(df: pd.DataFrame, baseline: float, retrain_week: int | None, retrain_weeks: list[int], path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (a, b) = plt.subplots(2, 1, figsize=(9, 7), sharex=True)
    a.plot(df.week, df.static_auc, "o-", color="#d62728", label="static model (never retrained)")
    a.plot(df.week, df.managed_auc, "s-", color="#2ca02c", label="managed model (retrain policy)")
    a.axhline(baseline, ls="--", color="grey", label=f"training baseline {baseline:.3f}")
    a.axhline(baseline - C.AUC_DROP_RETRAIN, ls=":", color="#d62728", label="retrain threshold (-0.05 AUC)")
    if retrain_week:
        a.axvline(retrain_week, color="black", alpha=.4)
        a.annotate("RETRAIN\ntriggered", (retrain_week, df.static_auc.min()), xytext=(5, 10),
                   textcoords="offset points", fontsize=9)
    a.set_ylabel("ROC-AUC"); a.legend(fontsize=8); a.set_title("Model performance under drift")
    b.bar(df.week, df.drift_share, color="#1f77b4")
    b.axhline(C.DRIFT_SHARE_WARN, ls="--", color="orange", label="warn (30% of features)")
    b.axhline(C.DRIFT_SHARE_RETRAIN, ls="--", color="red", label="severe (50%)")
    b.set_ylabel("share of drifted features"); b.set_xlabel("week"); b.legend(fontsize=8)
    b.set_title("Input drift (PSI >= 0.2 per feature)")
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


def _markdown(df: pd.DataFrame, baseline: float, retrain_week: int | None, path: Path) -> None:
    cols = ["week", "drift_level", "drift_share", "max_psi", "static_auc", "static_status",
            "managed_auc", "managed_status"]
    first_warn = df.loc[df.static_status != "OK", "week"].min()
    lines = [
        "# Drift simulation\n",
        f"Baseline ROC-AUC: **{baseline:.3f}**. First warning: **week {first_warn}**. "
        f"Retrain triggered: **week {retrain_week}**.\n",
        "| " + " | ".join(cols) + " |", "|" + "---|" * len(cols),
    ]
    lines += ["| " + " | ".join(str(r[c]) for c in cols) + " |" for _, r in df.iterrows()]
    path.write_text("\n".join(lines) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model-dir", type=Path, default=C.MODELS_DIR)
    ap.add_argument("--reports-dir", type=Path, default=C.REPORTS_DIR)
    ap.add_argument("--no-mlflow", action="store_true")
    args = ap.parse_args()
    if not (args.model_dir / "model.joblib").exists():
        raise SystemExit("No trained model found - run `python -m churn.train` first.")
    df = run(args.model_dir, args.reports_dir, use_mlflow=not args.no_mlflow)
    cols = ["week", "drift_level", "drift_share", "static_auc", "static_status", "managed_auc"]
    print(df[cols].to_string(index=False))
    print(f"\nreport written to {args.reports_dir}")


if __name__ == "__main__":
    main()
