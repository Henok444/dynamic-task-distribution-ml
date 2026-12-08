"""
02 · Acceptance model — P(approval) on the submission grain.

Data: data/clean/accept_model.csv (71,047 submissions; pending-review rows
excluded from training — no valid outcome yet, but scored for "score now").
Evaluation:
  - FINAL arbiter: chronological split by submitted_at (train = earliest 80%,
    test = latest 20% of decided submissions) — mirrors production.
  - Stability: 5-fold GroupKFold by contributor on the training portion.
Models: logistic regression, random forest, XGBoost.
Metrics: ROC-AUC, PR-AUC, Brier, calibration MAE + rates vs baseline.
Outputs: artifacts/accept_{model}_pkl, accept_test_predictions.csv,
         accept_pending_predictions.csv, reports/accept_report.md,
         reports/accept_cv.csv, reports/accept_importance.csv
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
    "is_audio", "audio_duration_clean", "audio_duration_negative_flag",
    "micro_task_text_length", "micro_task_is_test", "data_set_is_test",
    "is_active", "has_logged_in", "has_score",
    "dialect_known", "language_known", "task_dialect_match",
    "contributor_completion_time_limit", "reviewer_completion_time_limit",
    "contributor_credit_per_microtask", "reviewer_credit_per_microtask",
    "req_batch", "max_micro_task_per_contributor",
    "max_contributor_per_micro_task", "max_dataset_per_reviewer",
    "minimum_seconds", "maximum_seconds",
    "minimum_characters_length", "maximum_characters_length",
    "is_dialect_specific", "is_gender_specific", "is_location_specific",
    "tenure_days", "age_years",
    "prior_submissions", "prior_7d_submissions", "prior_30d_submissions",
    "days_since_last_submission",
    "prior_decided", "prior_approved", "prior_accept_rate",
    "is_cold_start",
]
CATEGORICAL = ["gender", "task_type"]

DROPS = ["data_set_id", "contributor_id", "task_id", "submitted_at",
         "reviewed_at", "label_accepted", "user_role_name", "task_type_id",
         "max_expected_no_of_contributors", "task_prior_decided",
         "task_prior_accept_rate"]


def load():
    df = pd.read_csv(CLEAN / "accept_model.csv")
    df["submitted_at"] = pd.to_datetime(df["submitted_at"],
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
    lab = df[df["label_accepted"].notna()].copy() \
        .sort_values("submitted_at").reset_index(drop=True)
    y = lab["label_accepted"].astype(int).values
    X = make_X(lab)

    n_test = int(round(0.2 * len(lab)))
    tr_idx = np.arange(len(lab) - n_test)
    te_idx = np.arange(len(lab) - n_test, len(lab))
    Xtr, Xte = X.iloc[tr_idx], X.iloc[te_idx]
    ytr, yte = y[tr_idx], y[te_idx]
    spw = (y == 0).sum() / (y == 1).sum()
    print(f"acceptance decided={len(lab):,} train={len(tr_idx):,} "
          f"test={len(te_idx):,} | test time "
          f"{lab['submitted_at'].iloc[te_idx[0]]:%Y-%m-%d} → "
          f"{lab['submitted_at'].iloc[te_idx[-1]]:%Y-%m-%d} "
          f"| test base rate {yte.mean():.3f} | spw {spw:.3f}", flush=True)

    rows, cals, cv_rows = [], [], []
    for name, pipe in models(spw).items():
        pipe.fit(Xtr, ytr)
        p = pipe.predict_proba(Xte)[:, 1]
        rows.append({"model": name, **metrics(yte, p, yte.mean())})
        cals.append(decile_calibration(yte, p, name))
        joblib.dump(pipe, ARTIFACTS / f"accept_{name}.pkl")
        print(f"  {name}: AUC {rows[-1]['roc_auc']:.4f} | PR-AUC "
              f"{rows[-1]['pr_auc']:.4f} | Brier {rows[-1]['brier']:.4f}", flush=True)

        from sklearn.base import clone
        gkf = GroupKFold(n_splits=5)
        for fold, (tr2, va2) in enumerate(
                gkf.split(Xtr, ytr, groups=lab.iloc[tr_idx]["contributor_id"].values)):
            pipe2 = clone(pipe)
            pipe2.fit(Xtr.iloc[tr2], ytr[tr2])
            pv = pipe2.predict_proba(Xtr.iloc[va2])[:, 1]
            cv_rows.append({"model": name, "fold": fold,
                            "roc_auc": roc_auc_score(ytr[va2], pv),
                            "pr_auc": average_precision_score(ytr[va2], pv)})

    out = pd.DataFrame(rows)
    cv = pd.DataFrame(cv_rows)
    cal = pd.concat(cals)
    out.to_csv(ARTIFACTS / "accept_metrics.csv", index=False)
    cv.to_csv(ARTIFACTS / "accept_cv.csv", index=False)
    cal.to_csv(ARTIFACTS / "accept_calibration.csv", index=False)

    # test predictions (best model)
    Xte_f = make_X(lab.iloc[te_idx])
    p_acc = joblib.load(ARTIFACTS / "accept_xgboost.pkl").predict_proba(Xte_f)[:, 1]
    preds = lab.iloc[te_idx][["data_set_id", "contributor_id", "task_id",
                              "submitted_at", "label_accepted"]].copy()
    preds["p_approved"] = p_acc
    preds.to_csv(ARTIFACTS / "accept_test_predictions.csv", index=False)

    # score pending-review submissions (score-now)
    pend = df[df["label_accepted"].isna()]
    Xp = make_X(pend)
    pp = pd.DataFrame({
        "p_approved": joblib.load(ARTIFACTS / "accept_xgboost.pkl")
        .predict_proba(Xp)[:, 1],
    })
    pend[["data_set_id", "contributor_id", "task_id", "submitted_at"]].reset_index(
        drop=True).join(pp.reset_index(drop=True)).to_csv(
        ARTIFACTS / "accept_pending_predictions.csv", index=False)

    # feature importance from the XGB step
    xgb_fit = joblib.load(ARTIFACTS / "accept_xgboost.pkl").named_steps["xgb"]
    names = joblib.load(ARTIFACTS / "accept_xgboost.pkl") \
        .named_steps["prep"].get_feature_names_out()
    imp = pd.DataFrame({"feature": names,
                        "importance": xgb_fit.feature_importances_}) \
        .sort_values("importance", ascending=False)
    imp.to_csv(ARTIFACTS / "accept_importance.csv", index=False)

    with open(REPORTS / "accept_report.md", "w") as fh:
        fh.write("# Acceptance model — P(approval) per submission\n\n")
        fh.write(f"Chronological split by submitted_at: train {len(tr_idx):,} / "
                 f"test {len(te_idx):,} decided submissions "
                 f"(pending-review 24,572 scored separately).\n\n")
        fh.write("## Test metrics (base rate {:.3f})\n\n".format(yte.mean()))
        fh.write(out.to_markdown(index=False) + "\n\n")
        fh.write("### GroupKFold stability by contributor (train, mean±sd)\n\n")
        g = cv.groupby("model").agg(roc_auc_mean=("roc_auc", "mean"),
                                    roc_auc_sd=("roc_auc", "std"),
                                    pr_auc_mean=("pr_auc", "mean")).round(4)
        fh.write(g.to_markdown() + "\n\n")
        fh.write("## Feature importance (XGBoost, top 20)\n\n")
        fh.write(imp.head(20).to_markdown(index=False) + "\n")
    print("\nreport:", REPORTS / "accept_report.md")


if __name__ == "__main__":
    main()
