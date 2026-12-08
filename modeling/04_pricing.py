"""
04 · Pricing & allocation layer — batch-size recommendation + payment table.

For EVERY batch (labeled + ongoing + new), at the assignment point:
  - P(complete) and P(abandon) from the batch model (AUC 0.99 chronological).
  - Policy: batch size follows abandonment risk — p_abandon <= 0.30 -> n=25,
    0.30-0.55 -> n=10, > 0.55 -> n=2 (capped by task max per contributor).
    Fixed allocation gives everyone the same n; this tunes n per user.
  - P(acceptance) expected at batch grain = evidence-shrunk contributor
    prior acceptance vs task-level acceptance (submission-grain model in
    02_accept.py gives per-submission P(approval), AUC 0.65).
  - Price per microtask = task credit (ETB, fixed per task);
    total batch payment = n x price.
  - Suitability score = 0.6 x P(complete|n_rec) + 0.4 x P(accept).
Outputs: artifacts/recommendations.csv (deliverable table),
         reports/pricing_report.md (vs-fixed-allocation comparison).
"""

from __future__ import annotations

import pathlib
import warnings

import numpy as np
import pandas as pd

import joblib

import importlib
_batch = importlib.import_module("01_batch")
CATEGORICAL, NUMERIC = _batch.CATEGORICAL, _batch.NUMERIC
load_batch, make_X = _batch.load, _batch.make_X

HERE = pathlib.Path(__file__).resolve().parent
ARTIFACTS = HERE / "artifacts"
REPORTS = HERE / "reports"

GLOBAL_ACCEPT_RATE = 0.707  # decided submissions accepted (baseline_metrics.md)


def policy_n(p_abandon, max_n):
    """Batch size by model abandonment risk (documented thresholds)."""
    n = np.where(p_abandon <= 0.30, 25,
                 np.where(p_abandon <= 0.55, 10, 2))
    return np.maximum(np.minimum(n, max_n), 1)


def main():
    warnings.filterwarnings("ignore")
    df = load_batch()
    p_complete = joblib.load(ARTIFACTS / "batch_complete_xgboost.pkl")
    p_abandon = joblib.load(ARTIFACTS / "batch_abandon_xgboost.pkl")
    task_accept = pd.read_csv(HERE / "data" / "clean" / "accept_model.csv") \
        .groupby("task_id")["label_accepted"].agg(
            ["mean", "count"]).rename(columns={"mean": "task_accept_rate",
                                               "count": "task_decided"}).reset_index()
    df = df.merge(task_accept, on="task_id", how="left")
    max_allowed = pd.read_csv(HERE / "data" / "clean" / "task_model.csv") \
        [["task_id", "max_micro_task_per_contributor"]].set_index("task_id")
    df["max_n"] = df["task_id"].map(max_allowed["max_micro_task_per_contributor"]) \
        .fillna(df["max_micro_task_per_contributor"]).clip(lower=1)

    X_base = make_X(df)
    p_complete_cur = p_complete.predict_proba(X_base)[:, 1]
    p_ab = p_abandon.predict_proba(X_base)[:, 1]

    n_cur = df["n_micro_tasks_in_batch"].clip(lower=1).astype(int)
    n_rec = policy_n(p_ab, df["max_n"]).astype(int)

    # P(complete) at the recommended size (vectorized per policy size)
    p_complete_rec = np.full(len(df), np.nan)
    for n in sorted(set(n_rec)):
        sel = n_rec == n
        Xn = X_base.loc[sel].copy()
        Xn["n_micro_tasks_in_batch"] = float(n)
        Xn["batch_ratio"] = n / df.loc[sel, "max_micro_task_per_contributor"] \
            .replace(0, np.nan)
        p_complete_rec[sel] = p_complete.predict_proba(Xn)[:, 1]

    # expected acceptance at batch grain (shrinkage toward task/global)
    n_dec = df["prior_decided"].fillna(0)
    n_app = df["prior_approved"].fillna(0)
    t_rate = df["task_accept_rate"].fillna(GLOBAL_ACCEPT_RATE)
    p_accept = (n_app + 5.0 * t_rate) / (n_dec + 5.0)

    suit = 0.6 * p_complete_rec + 0.4 * p_accept
    price = df["contributor_credit_per_microtask"].fillna(1.0)
    out = pd.DataFrame({
        "assignment_id": df["assignment_id"],
        "contributor_id": df["contributor_id"],
        "task_id": df["task_id"],
        "task_type": df["task_type"],
        "batch_created_date": df["batch_created_date"],
        "assignment_status": df["assignment_status"],
        "is_ongoing": df["is_ongoing"],
        "n_current": n_cur,
        "n_recommended": n_rec,
        "p_complete_current": p_complete_cur,
        "p_complete_recommended": p_complete_rec,
        "p_abandon": p_ab,
        "p_accept_expected": p_accept,
        "expected_completed_current": n_cur * p_complete_cur,
        "expected_completed_recommended": n_rec * p_complete_rec,
        "price_per_microtask_etb": price,
        "total_payment_current_etb": n_cur * price,
        "total_payment_recommended_etb": n_rec * price,
        "suitability_score": suit,
        "action": np.where(n_rec < n_cur, "REDUCE",
                           np.where(n_rec > n_cur, "INCREASE", "KEEP")),
    })
    out.to_csv(ARTIFACTS / "recommendations.csv", index=False)

    # ---- vs-fixed-allocation comparison (labeled batches only) ----
    lab = out[out["is_ongoing"] == 0]
    n_alloc_cur = lab["n_current"].sum()
    n_alloc_rec = lab["n_recommended"].sum()
    exp_cur = lab["expected_completed_current"].sum()
    exp_rec = lab["expected_completed_recommended"].sum()
    pay_cur = lab["total_payment_current_etb"].sum()
    pay_rec = lab["total_payment_recommended_etb"].sum()
    with open(REPORTS / "pricing_report.md", "w") as fh:
        fh.write("# Pricing & allocation layer — recommendations vs fixed allocation\n\n")
        fh.write(f"All {len(out):,} batches scored at assignment point; "
                 f"{len(lab):,} have labels. Policy: batch size by model "
                 f"abandonment risk (p_ab<=0.30 -> n=25, 0.30-0.55 -> n=10, "
                 f">0.55 -> n=2; capped by task max).\n\n")
        fh.write("## Recommendation summary (all batches)\n\n")
        fh.write(lab["action"].value_counts().rename("count").to_frame().to_markdown() + "\n\n")
        fh.write(f"- Mean batch size: current {lab['n_current'].mean():.1f} → "
                 f"recommended {lab['n_recommended'].mean():.1f}\n")
        fh.write(f"- Microtasks allocated: {n_alloc_cur:,.0f} → {n_alloc_rec:,.0f}\n")
        fh.write(f"- Expected completed (model, all-or-nothing): {exp_cur:,.0f} → "
                 f"{exp_rec:,.0f}\n")
        fh.write(f"- **Completion efficiency per 1,000 allocated: "
                 f"{exp_cur / n_alloc_cur * 1000:.0f} → "
                 f"{exp_rec / n_alloc_rec * 1000:.0f} ({exp_rec / n_alloc_rec * 1000 / (exp_cur / n_alloc_cur * 1000):.1f}x)**\n")
        fh.write(f"- Payment exposure: {pay_cur:,.0f} → {pay_rec:,.0f} ETB "
                 f"(-{(1 - pay_rec / pay_cur) * 100:.0f}%)\n\n")
        fh.write("## Where size changes are recommended (labeled)\n\n")
        fh.write(lab.groupby("action").agg(
            n=("n_current", "size"),
            avg_p_complete_cur=("p_complete_current", "mean"),
            avg_p_complete_rec=("p_complete_recommended", "mean"),
            avg_p_abandon=("p_abandon", "mean"),
        ).round(4).to_markdown() + "\n\n")
        fh.write("## Abandonment risk (all batches)\n\n")
        fh.write(f"- Batches with p_abandon > 0.5: {(out['p_abandon'] > 0.5).sum():,} "
                 f"({(out['p_abandon'] > 0.5).mean() * 100:.0f}%) — all get n<=10 "
                 f"under the policy\n")
        fh.write(f"- Realized abandonment is 62.6% of all batches "
                 f"(baseline_metrics.md); the model ranks risk before it happens.\n\n")
        fh.write("## Highest-risk batches to fix first (top 15 by p_abandon)\n\n")
        top = out.nlargest(15, "p_abandon")[["task_type",
                                             "n_current", "n_recommended",
                                             "p_complete_current",
                                             "p_complete_recommended",
                                             "p_abandon", "p_accept_expected",
                                             "suitability_score", "action"]]
        fh.write(top.round(4).to_markdown(index=False) + "\n\n")
        fh.write("## Caveats\n\n")
        fh.write("- Expected completed uses P(complete) = probability the "
                 "whole batch is finished (all-or-nothing); partial "
                 "submissions are not counted.\n")
        fh.write("- P(complete) is calibrated on observed batch sizes "
                 "(median ~10); for extreme extrapolated sizes (n>100) it is "
                 "optimistic — realized full-completion for n>100 is 13.5% "
                 "vs the model's 80-90%.\n")
        fh.write("- Batch size and task/deadline are correlated in the data "
                 "(confounded); the policy therefore leans on the model's "
                 "user-level risk ranking, not on raw size effects.\n")
    print("report:", REPORTS / "pricing_report.md")
    print(out["action"].value_counts().to_string())
    print(f"mean n: {lab['n_current'].mean():.1f} -> {lab['n_recommended'].mean():.1f} | "
          f"efficiency {exp_cur / n_alloc_cur * 1000:.0f} -> "
          f"{exp_rec / n_alloc_rec * 1000:.0f} per 1000 | payment "
          f"{pay_cur:,.0f} -> {pay_rec:,.0f} ETB")


if __name__ == "__main__":
    main()
