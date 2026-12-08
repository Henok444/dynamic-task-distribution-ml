"""
03 · Review model — P(approval) per review, at assignment time.

Data: data/clean/review_model.csv (55,117 reviews; pending-review rows
excluded from training, scored for "score now").
Prediction point = review assigned_at: features are reviewer history
(strictly-before decided reviews), contributor prior acceptance, and
submission/task config — nothing from after assignment (review_seconds,
is_flagged, is_expired excluded; see 00_prep.py).
Evaluation:
  - FINAL arbiter: chronological split by assigned_at (train = earliest 80%,
    test = latest 20% of decided reviews).
  - Stability: 5-fold GroupKFold by reviewer on the training portion.
Models: logistic regression, random forest, XGBoost.
Outputs: artifacts/review_{model}_pkl, review_test_predictions.csv,
         review_pending_predictions.csv, reports/review_report.md,
         reports/review_cv.csv, reports/review_importance.csv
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
    "review_age_hours", "is_audio", "audio_duration_clean",
    "audio_duration_negative_flag", "is_test",
    "is_active", "has_logged_in", "reviewer_tenure_days",
    "require_contributor_test", "is_dialect_specific", "base_batch",
    "contributor_credit_per_microtask", "reviewer_credit_per_microtask",
    "reviewer_completion_time_limit", "max_dataset_per_reviewer",
    "prior_reviews", "prior_approved", "prior_approval_rate",
    "prior_avg_review_seconds", "concurrent_open_reviews",
    "contributor_prior_decided", "contributor_prior_approved",
    "contributor_prior_accept_rate", "is_cold_start_reviewer",
]
CATEGORICAL = ["gender", "task_type", "reviewer_role"]


def load():
    df = pd.read_csv(CLEAN / "review_model.csv")
    df["assigned_at"] = pd.to_datetime(df["assigned_at"],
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


def main():
    df = load()
    lab = df[df["review_status"].isin(["approved", "rejected"])].copy()
    lab["y"] = (lab["review_status"] == "approved").astype(int)
    lab = lab.sort_values("assigned_at").reset_index(drop=True)
    y = lab["y"].values
    X = make_X(lab)

    n_test = int(round(0.2 * len(lab)))
    tr_idx = np.arange(len(lab) - n_test)
    te_idx = np.arange(len(lab) - n_test, len(lab))
    Xtr, Xte = X.iloc[tr_idx], X.iloc[te_idx]
    ytr, yte = y[tr_idx], y[te_idx]
    spw = (y == 0).sum() / (y == 1).sum()
    print(f"review decided={len(lab):,} train={len(tr_idx):,} test={len(te_idx):,} "
          f"| test time {lab['assigned_at'].iloc[te_idx[0]]:%Y-%m-%d} → "
          f"{lab['assigned_at'].iloc[te_idx[-1]]:%Y-%m-%d} "
          f"| test base rate {yte.mean():.3f} | spw {spw:.3f}", flush=True)

    rows, cals, cv_rows = [], [], []
    for name, pipe in models(spw).items():
        pipe.fit(Xtr, ytr)
        p = pipe.predict_proba(Xte)[:, 1]
        rows.append({"model": name, **metrics(yte, p, yte.mean())})
        cals.append(decile_calibration(yte, p, name))
        joblib.dump(pipe, ARTIFACTS / f"review_{name}.pkl")
        print(f"  {name}: AUC {rows[-1]['roc_auc']:.4f} | PR-AUC "
              f"{rows[-1]['pr_auc']:.4f} | Brier {rows[-1]['brier']:.4f}", flush=True)

        from sklearn.base import clone
        gkf = GroupKFold(n_splits=5)
        for fold, (tr2, va2) in enumerate(
                gkf.split(Xtr, ytr, groups=lab.iloc[tr_idx]["reviewer_id"].values)):
            pipe2 = clone(pipe)
            pipe2.fit(Xtr.iloc[tr2], ytr[tr2])
            pv = pipe2.predict_proba(Xtr.iloc[va2])[:, 1]
            cv_rows.append({"model": name, "fold": fold,
                            "roc_auc": roc_auc_score(ytr[va2], pv),
                            "pr_auc": average_precision_score(ytr[va2], pv)})

    out = pd.DataFrame(rows)
    cv = pd.DataFrame(cv_rows)
    cal = pd.concat(cals)
    out.to_csv(ARTIFACTS / "review_metrics.csv", index=False)
    cv.to_csv(ARTIFACTS / "review_cv.csv", index=False)
    cal.to_csv(ARTIFACTS / "review_calibration.csv", index=False)

    # test predictions (best model)
    Xte_f = make_X(lab.iloc[te_idx])
    p_app = joblib.load(ARTIFACTS / "review_xgboost.pkl").predict_proba(Xte_f)[:, 1]
    preds = lab.iloc[te_idx][["review_id", "data_set_id", "task_id",
                              "reviewer_id", "assigned_at",
                              "review_status"]].copy()
    preds["p_approved"] = p_app
    preds.to_csv(ARTIFACTS / "review_test_predictions.csv", index=False)

    # score pending reviews (score-now)
    pend = df[df["review_status"] == "pending"]
    Xp = make_X(pend)
    pp = pd.DataFrame({
        "p_approved": joblib.load(ARTIFACTS / "review_xgboost.pkl")
        .predict_proba(Xp)[:, 1],
    })
    pend[["review_id", "data_set_id", "task_id", "reviewer_id",
          "assigned_at"]].reset_index(drop=True).join(pp.reset_index(drop=True)) \
        .to_csv(ARTIFACTS / "review_pending_predictions.csv", index=False)

    # reviewer-level calibration (routing insight, test only)
    rev = preds.copy()
    rev["reviewer_id"] = rev["reviewer_id"].astype(str)
    agg = rev.groupby("reviewer_id").agg(
        n=("p_approved", "size"),
        mean_pred=("p_approved", "mean"),
        mean_actual=("review_status", lambda s: (s == "approved").mean()),
    ).reset_index()
    agg["pred_minus_actual"] = agg["mean_pred"] - agg["mean_actual"]
    # Pseudonymous alias (rank by review volume) so reports never carry raw ids.
    agg = agg.sort_values(["n", "reviewer_id"], ascending=[False, True]).reset_index(drop=True)
    agg["reviewer_alias"] = [f"reviewer_{i + 1:02d}" for i in range(len(agg))]
    agg.to_csv(ARTIFACTS / "review_by_reviewer.csv", index=False)

    # feature importance from the XGB step
    best = joblib.load(ARTIFACTS / "review_xgboost.pkl")
    imp = pd.DataFrame({"feature": best.named_steps["prep"].get_feature_names_out(),
                        "importance": best.named_steps["xgb"].feature_importances_}) \
        .sort_values("importance", ascending=False)
    imp.to_csv(ARTIFACTS / "review_importance.csv", index=False)

    with open(REPORTS / "review_report.md", "w") as fh:
        fh.write("# Review model — P(approval) per review at assignment\n\n")
        fh.write(f"Chronological split by assigned_at: train {len(tr_idx):,} / "
                 f"test {len(te_idx):,} decided reviews "
                 f"(pending 6,885 scored separately).\n\n")
        fh.write("## Test metrics (base rate {:.3f})\n\n".format(yte.mean()))
        fh.write(out.to_markdown(index=False) + "\n\n")
        fh.write("### GroupKFold stability by reviewer (train, mean±sd)\n\n")
        g = cv.groupby("model").agg(roc_auc_mean=("roc_auc", "mean"),
                                    roc_auc_sd=("roc_auc", "std"),
                                    pr_auc_mean=("pr_auc", "mean")).round(4)
        fh.write(g.to_markdown() + "\n\n")
        fh.write("## Reviewer calibration (test, reviewers with n>=30)\n\n")
        big = agg[agg["n"] >= 30].sort_values("pred_minus_actual", ascending=False) \
            .drop(columns="reviewer_id")[["reviewer_alias", "n", "mean_pred",
                                          "mean_actual", "pred_minus_actual"]]
        fh.write(big.round(4).to_markdown(index=False) + "\n\n")
        fh.write("## Feature importance (XGBoost, top 20)\n\n")
        fh.write(imp.head(20).to_markdown(index=False) + "\n")
    print("\nreport:", REPORTS / "review_report.md")


if __name__ == "__main__":
    main()
