"""
01 · Batch model — P(complete) and P(abandon) on the batch grain.

Data: data/clean/batch_model.csv (rebuilt from analytical; 265 ongoing rows
excluded from training — they have no valid outcome yet).
Evaluation:
  - FINAL arbiter: chronological split (train = earliest 80%, test = latest
    20% of labeled batches, no shuffle) — mirrors production.
  - Stability: 5-fold GroupKFold by contributor on the training portion.
Models: logistic regression (impute+scale+onehot), random forest, XGBoost
(scale_pos_weight = negative/positive ratio).
Metrics: ROC-AUC, PR-AUC, Brier, calibration MAE + rates vs baseline.
Outputs: artifacts/batch_{model}_pkl, batch_test_predictions.csv,
         reports/batch_report.md + batch_cv.csv + batch_importance.csv
"""

from __future__ import annotations

import pathlib

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

import xgboost as xgb

import joblib

HERE = pathlib.Path(__file__).resolve().parent
CLEAN = HERE / "data" / "clean"
ARTIFACTS = HERE / "artifacts"
REPORTS = HERE / "reports"
ARTIFACTS.mkdir(exist_ok=True)

RNG = 42

NUMERIC = [
    "batch", "expected_micro_task_for_contributor", "n_micro_tasks_in_batch",
    "days_to_deadline", "deadline_hours", "batch_ratio",
    "contributor_completion_time_limit",
    "contributor_credit_per_microtask", "req_batch", "max_micro_task_per_contributor",
    "max_contributor_per_micro_task", "max_dataset_per_reviewer",
    "tenure_days", "age_years",
    "prior_batches", "prior_completed", "prior_abandoned",
    "prior_complete_rate", "prior_abandon_rate",
    "prior_decided", "prior_approved", "prior_accept_rate",
    "n_concurrent_batches", "task_prior_batches", "task_prior_complete_rate",
    "is_active", "has_logged_in", "has_score",
    "is_dialect_specific", "is_gender_specific", "is_location_specific",
    "is_cold_start",
]
CATEGORICAL = ["gender", "task_type"]


def load():
    df = pd.read_csv(CLEAN / "batch_model.csv")
    df["batch_created_date"] = pd.to_datetime(df["batch_created_date"],
                                              format="ISO8601", errors="coerce")
    return df


def make_X(df):
    X = df[NUMERIC + CATEGORICAL].copy()
    for c in NUMERIC:
        X[c] = pd.to_numeric(X[c], errors="coerce")
    for c in CATEGORICAL:
        X[c] = X[c].fillna("Unknown").astype(str)
    return X


def preprocessor():
    return ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")),
                          ("scale", StandardScaler())]), NUMERIC),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="constant", fill_value="Unknown")),
                          ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]),
         CATEGORICAL),
    ])


def models(spw):
    return {
        "logistic": Pipeline([
            ("prep", preprocessor()),
            ("lr", LogisticRegression(max_iter=3000, class_weight="balanced",
                                      random_state=RNG)),
        ]),
        "random_forest": Pipeline([
            ("prep", preprocessor()),
            ("rf", RandomForestClassifier(n_estimators=400, min_samples_leaf=6,
                                          max_features=0.5, class_weight="balanced_subsample",
                                          n_jobs=-1, random_state=RNG)),
        ]),
        "xgboost": Pipeline([
            ("prep", preprocessor()),
            ("xgb", xgb.XGBClassifier(
                n_estimators=400, max_depth=4, learning_rate=0.04,
                subsample=0.8, colsample_bytree=0.7, min_child_weight=3,
                scale_pos_weight=spw, eval_metric="logloss",
                n_jobs=-1, random_state=RNG)),
        ]),
    }


def metrics(y, p, base):
    return {
        "n": len(y),
        "positive_rate": float(y.mean()),
        "roc_auc": float(roc_auc_score(y, p)),
        "pr_auc": float(average_precision_score(y, p)),
        "brier": float(np.mean((y - p) ** 2)),
        "brier_baseline": float(base * (1 - base)),
        "calibration_mae": float(np.abs(p - y).mean()),
        "base_rate": float(base),
    }


def decile_calibration(y, p, name):
    q = pd.qcut(pd.Series(p), 10, duplicates="drop")
    cal = pd.DataFrame({"p": p, "y": y}).groupby(q, observed=True).agg(
        bin=("p", lambda s: f"[{s.min():.2f},{s.max():.2f}]"),
        pred=("p", "mean"), actual=("y", "mean"), n=("y", "size"))
    cal.insert(0, "model", name)
    return cal.reset_index(drop=True)


def fit_target(target, label_col, base_rate, spw, out_prefix):
    df = load()
    lab = df[df["is_ongoing"] == 0].copy()
    y = lab[label_col].astype(int).values
    X = make_X(lab)

    # chronological split (production mirror)
    lab = lab.sort_values("batch_created_date").reset_index(drop=True)
    y = lab[label_col].astype(int).values
    X = make_X(lab)
    n_test = int(round(0.2 * len(lab)))
    tr_idx = np.arange(len(lab) - n_test)
    te_idx = np.arange(len(lab) - n_test, len(lab))
    Xtr, Xte = X.iloc[tr_idx], X.iloc[te_idx]
    ytr, yte = y[tr_idx], y[te_idx]
    print(f"[{target}] labeled={len(lab)} train={len(tr_idx)} test={len(te_idx)} "
          f"| test time {lab['batch_created_date'].iloc[te_idx[0]]:%Y-%m-%d} → "
          f"{lab['batch_created_date'].iloc[te_idx[-1]]:%Y-%m-%d} "
          f"| test base rate {yte.mean():.3f}", flush=True)

    rows, cals, cv_rows = [], [], []
    for name, pipe in models(spw).items():
        pipe.fit(Xtr, ytr)
        p = pipe.predict_proba(Xte)[:, 1]
        rows.append({"model": name, **metrics(yte, p, yte.mean())})
        cals.append(decile_calibration(yte, p, name))
        joblib.dump(pipe, ARTIFACTS / f"{out_prefix}_{name}.pkl")
        print(f"  {name}: AUC {rows[-1]['roc_auc']:.4f} | PR-AUC "
              f"{rows[-1]['pr_auc']:.4f} | Brier {rows[-1]['brier']:.4f}", flush=True)

        # GroupKFold stability on train (by contributor)
        gkf = GroupKFold(n_splits=5)
        for fold, (tr2, va2) in enumerate(
                gkf.split(Xtr, ytr, groups=lab.iloc[tr_idx]["contributor_id"].values)):
            from sklearn.base import clone
            pipe2 = clone(pipe)
            pipe2.fit(Xtr.iloc[tr2], ytr[tr2])
            pv = pipe2.predict_proba(Xtr.iloc[va2])[:, 1]
            cv_rows.append({"model": name, "fold": fold,
                            "roc_auc": roc_auc_score(ytr[va2], pv),
                            "pr_auc": average_precision_score(ytr[va2], pv)})

    out = pd.DataFrame(rows)
    cv = pd.DataFrame(cv_rows)
    cal = pd.concat(cals)
    out.to_csv(ARTIFACTS / f"{out_prefix}_metrics.csv", index=False)
    cv.to_csv(ARTIFACTS / f"{out_prefix}_cv.csv", index=False)
    cal.to_csv(ARTIFACTS / f"{out_prefix}_calibration.csv", index=False)
    return out, cv, cal, lab, yte, tr_idx, te_idx


def main():
    # --- completion ---
    c_out, c_cv, c_cal, lab, yte, tr_idx, te_idx = fit_target(
        "completion", "is_completed", None, spw=1450 / 603, out_prefix="batch_complete")
    # --- abandonment ---
    a_out, a_cv, a_cal, *_ = fit_target(
        "abandonment", "is_abandoned", None, spw=603 / 1450, out_prefix="batch_abandon")

    # test predictions (best model = xgboost unless dominated)
    df = load()
    lab_full = df[df["is_ongoing"] == 0].sort_values("batch_created_date")
    Xf = make_X(lab_full)
    n_test = int(round(0.2 * len(lab_full)))
    Xte_f = Xf.iloc[n_test:]
    p_complete = joblib.load(ARTIFACTS / "batch_complete_xgboost.pkl").predict_proba(Xte_f)[:, 1]
    p_abandon = joblib.load(ARTIFACTS / "batch_abandon_xgboost.pkl").predict_proba(Xte_f)[:, 1]
    preds = lab_full.iloc[n_test:][["assignment_id", "contributor_id", "task_id",
                                    "batch_created_date", "is_completed",
                                    "is_abandoned"]].copy()
    preds["p_complete"] = p_complete
    preds["p_abandon"] = p_abandon
    preds.to_csv(ARTIFACTS / "batch_test_predictions.csv", index=False)

    # also score the 265 ongoing rows (score-now)
    ongoing = df[df["is_ongoing"] == 1]
    Xo = make_X(ongoing)
    po = pd.DataFrame({
        "p_complete": joblib.load(ARTIFACTS / "batch_complete_xgboost.pkl").predict_proba(Xo)[:, 1],
        "p_abandon": joblib.load(ARTIFACTS / "batch_abandon_xgboost.pkl").predict_proba(Xo)[:, 1],
    })
    ongoing[["assignment_id", "contributor_id", "task_id", "batch_created_date"]].reset_index(drop=True).join(po.reset_index(drop=True)).to_csv(
        ARTIFACTS / "batch_ongoing_predictions.csv", index=False)

    # --- report ---
    with open(REPORTS / "batch_report.md", "w") as fh:
        fh.write("# Batch model — P(complete) / P(abandon)\n\n")
        fh.write(f"Chronological split: train {len(tr_idx):,} / test {len(te_idx):,} "
                 f"labeled batches (ongoing 265 excluded).\n\n")
        fh.write("## Completion (test, base rate {:.3f})\n\n".format(yte.mean()))
        fh.write(c_out.to_markdown(index=False) + "\n\n")
        fh.write("### GroupKFold stability (train, mean±sd)\n\n")
        g = c_cv.groupby("model").agg(roc_auc_mean=("roc_auc", "mean"),
                                      roc_auc_sd=("roc_auc", "std"),
                                      pr_auc_mean=("pr_auc", "mean")).round(4)
        fh.write(g.to_markdown() + "\n\n")
        fh.write("## Abandonment (test)\n\n")
        fh.write(a_out.to_markdown(index=False) + "\n\n")
        g2 = a_cv.groupby("model").agg(roc_auc_mean=("roc_auc", "mean"),
                                       roc_auc_sd=("roc_auc", "std"),
                                       pr_auc_mean=("pr_auc", "mean")).round(4)
        fh.write("### GroupKFold stability (train)\n\n" + g2.to_markdown() + "\n")
    print("\nreport:", REPORTS / "batch_report.md")


if __name__ == "__main__":
    main()
