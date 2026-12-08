"""Reproducible training pipeline.

Compares Logistic Regression, Random Forest and XGBoost with stratified CV,
tracks every run in MLflow, selects the best model on the validation set,
picks a decision threshold, and exports a deployable bundle:

    models/model.joblib      sklearn Pipeline (preprocessing + estimator)
    models/metadata.json     metrics, threshold, data hash, versions
    models/reference.csv     reference sample used for drift monitoring

Run:  python -m churn.train [--n-samples 12000] [--register]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from churn import config as C
from churn.data import generate_customers
from churn.validation import validate_dataframe


# ----------------------------------------------------------------------------
# Model definitions
# ----------------------------------------------------------------------------
def build_preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        [
            ("num", StandardScaler(), C.NUMERIC_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore"), C.CATEGORICAL_FEATURES),
        ]
    )


def build_candidates(seed: int = C.SEED) -> dict[str, object]:
    return {
        "logistic_regression": LogisticRegression(max_iter=1000, C=1.0, random_state=seed),
        "random_forest": RandomForestClassifier(
            n_estimators=300, min_samples_leaf=5, n_jobs=-1, random_state=seed
        ),
        "xgboost": XGBClassifier(
            n_estimators=300,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            eval_metric="logloss",
            random_state=seed,
            n_jobs=2,
        ),
    }


def make_pipeline(estimator) -> Pipeline:
    return Pipeline([("prep", build_preprocessor()), ("model", estimator)])


# ----------------------------------------------------------------------------
# Metrics
# ----------------------------------------------------------------------------
def best_f1_threshold(y_true, proba) -> float:
    p, r, t = precision_recall_curve(y_true, proba)
    f1 = 2 * p[:-1] * r[:-1] / np.clip(p[:-1] + r[:-1], 1e-9, None)
    return float(t[int(np.argmax(f1))])


def compute_metrics(y_true, proba, threshold: float = 0.5) -> dict[str, float]:
    pred = (np.asarray(proba) >= threshold).astype(int)
    return {
        "roc_auc": float(roc_auc_score(y_true, proba)),
        "pr_auc": float(average_precision_score(y_true, proba)),
        "f1": float(f1_score(y_true, pred)),
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "recall": float(recall_score(y_true, pred)),
        "accuracy": float(accuracy_score(y_true, pred)),
        "brier": float(brier_score_loss(y_true, proba)),
    }


def data_fingerprint(df: pd.DataFrame) -> str:
    h = pd.util.hash_pandas_object(df.reset_index(drop=True), index=False).values
    return hashlib.sha256(h.tobytes()).hexdigest()[:16]


def split_data(X: pd.DataFrame, y: pd.Series, seed: int = C.SEED):
    """60 / 20 / 20 stratified split: train, validation, test (X, X, X, y, y, y)."""
    X_tr, X_tmp, y_tr, y_tmp = train_test_split(X, y, test_size=0.4, stratify=y, random_state=seed)
    X_val, X_te, y_val, y_te = train_test_split(X_tmp, y_tmp, test_size=0.5, stratify=y_tmp, random_state=seed)
    return X_tr, X_val, X_te, y_tr, y_val, y_te


# ----------------------------------------------------------------------------
# Training
# ----------------------------------------------------------------------------
def train(
    df: pd.DataFrame,
    out_dir: Path | None = None,
    seed: int = C.SEED,
    cv_folds: int = 5,
    tracking_uri: str | None = None,
    experiment: str = C.MLFLOW_EXPERIMENT,
    register: bool = False,
    run_tag: str = "initial",
    use_mlflow: bool = True,
) -> dict:
    """Train + compare candidates, export the winner. Returns the metadata dict."""
    out_dir = Path(out_dir or C.MODELS_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)

    validate_dataframe(df, require_target=True).raise_if_invalid()
    X, y = df[C.FEATURES], df[C.TARGET].astype(int)

    X_tr, X_val, X_te, y_tr, y_val, y_te = split_data(X, y, seed)

    mlflow = None
    if use_mlflow:
        import mlflow  # local import keeps serving image light

        mlflow.set_tracking_uri(tracking_uri or C.MLFLOW_TRACKING_URI)
        mlflow.set_experiment(experiment)

    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=seed)
    results: dict[str, dict] = {}
    fitted: dict[str, Pipeline] = {}
    parent = mlflow.start_run(run_name=f"train-{run_tag}") if mlflow else None
    try:
        if mlflow:
            mlflow.log_params(
                {"seed": seed, "n_rows": len(df), "n_features": len(C.FEATURES),
                 "cv_folds": cv_folds, "data_hash": data_fingerprint(df), "run_tag": run_tag}
            )
        for name, est in build_candidates(seed).items():
            pipe = make_pipeline(est)
            cv_scores = cross_val_score(pipe, X_tr, y_tr, cv=cv, scoring="roc_auc")
            pipe.fit(X_tr, y_tr)
            val_proba = pipe.predict_proba(X_val)[:, 1]
            thr = best_f1_threshold(y_val, val_proba)
            res = {
                "cv_roc_auc_mean": float(cv_scores.mean()),
                "cv_roc_auc_std": float(cv_scores.std()),
                "threshold": thr,
                **{f"val_{k}": v for k, v in compute_metrics(y_val, val_proba, thr).items()},
                **{f"test_{k}": v for k, v in compute_metrics(y_te, pipe.predict_proba(X_te)[:, 1], thr).items()},
            }
            results[name], fitted[name] = res, pipe
            if mlflow:
                with mlflow.start_run(run_name=name, nested=True):
                    mlflow.log_params({"model": name, **{k: str(v) for k, v in est.get_params().items()
                                                         if k in ("n_estimators", "max_depth", "learning_rate",
                                                                  "min_samples_leaf", "C", "subsample")}})
                    mlflow.log_metrics(res)
            print(f"{name:<22} cv_auc={res['cv_roc_auc_mean']:.4f}±{res['cv_roc_auc_std']:.4f} "
                  f"val_auc={res['val_roc_auc']:.4f} test_auc={res['test_roc_auc']:.4f}")

        best = max(results, key=lambda k: results[k]["val_roc_auc"])
        best_pipe, best_res = fitted[best], results[best]
        version = datetime.now(timezone.utc).strftime("%Y%m%d%H%M%S")

        metadata = {
            "model_name": best,
            "model_version": version,
            "trained_at": datetime.now(timezone.utc).isoformat(),
            "threshold": best_res["threshold"],
            "baseline_roc_auc": best_res["test_roc_auc"],
            "metrics": best_res,
            "all_models": results,
            "features": C.FEATURES,
            "n_train_rows": int(len(X_tr)),
            "churn_rate": float(y.mean()),
            "data_hash": data_fingerprint(df),
            "seed": seed,
            "run_tag": run_tag,
            "versions": {"python": platform.python_version(), "sklearn": sklearn.__version__,
                         "pandas": pd.__version__, "numpy": np.__version__},
        }
        if mlflow:
            metadata["mlflow_run_id"] = parent.info.run_id
            mlflow.set_tags({"best_model": best, "model_version": version})
            mlflow.log_metrics({f"best_{k}": v for k, v in best_res.items()})
            try:
                info = mlflow.sklearn.log_model(
                    best_pipe, "model", input_example=X_te.head(3), serialization_format="cloudpickle",
                    registered_model_name=C.REGISTERED_MODEL_NAME if register else None,
                )
                metadata["mlflow_model_uri"] = info.model_uri
            except Exception as exc:  # tracking must never break training
                print(f"[warn] mlflow model logging failed: {exc}")

        # export deployable bundle
        joblib.dump(best_pipe, out_dir / "model.joblib")
        reference = pd.concat([X_tr, y_tr], axis=1).sample(min(5000, len(X_tr)), random_state=seed)
        reference.to_csv(out_dir / "reference.csv", index=False)
        (out_dir / "metadata.json").write_text(json.dumps(metadata, indent=2))
        if mlflow:
            mlflow.log_artifact(str(out_dir / "metadata.json"))
        print(f"\nbest model: {best} (val AUC {best_res['val_roc_auc']:.4f}) -> {out_dir}")
        return metadata
    finally:
        if mlflow:
            mlflow.end_run()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, help="CSV with features + 'churn'; synthetic data if omitted")
    ap.add_argument("--n-samples", type=int, default=12_000)
    ap.add_argument("--seed", type=int, default=C.SEED)
    ap.add_argument("--out-dir", type=Path, default=C.MODELS_DIR)
    ap.add_argument("--register", action="store_true", help="register winner in the MLflow model registry")
    args = ap.parse_args()

    df = pd.read_csv(args.data) if args.data else generate_customers(args.n_samples, seed=args.seed)
    train(df, out_dir=args.out_dir, seed=args.seed, register=args.register)


if __name__ == "__main__":
    main()
