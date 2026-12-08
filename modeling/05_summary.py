"""
05 · End-to-end summary — the delivery doc for the assignment.

Reads every artifact and writes reports/SUMMARY.md (the single place that
ties pipeline -> features -> models -> policy -> numbers) and
artifacts/deliverable_predictions.csv (per-batch row with every model
output + recommendation, matching the output table in the assignment brief).
"""

from __future__ import annotations

import pathlib

import pandas as pd

import joblib

HERE = pathlib.Path(__file__).resolve().parent
ARTIFACTS = HERE / "artifacts"
REPORTS = HERE / "reports"


def load_csv(p):
    return pd.read_csv(ARTIFACTS / p)


def main():
    batch = load_csv("batch_complete_metrics.csv")
    accept = load_csv("accept_metrics.csv")
    review = load_csv("review_metrics.csv")
    recs = pd.read_csv(ARTIFACTS / "recommendations.csv")

    b_cv = load_csv("batch_complete_cv.csv").groupby("model").agg(
        cv_auc=("roc_auc", "mean"), cv_auc_sd=("roc_auc", "std")).round(4)
    a_cv = load_csv("accept_cv.csv").groupby("model").agg(
        cv_auc=("roc_auc", "mean"), cv_auc_sd=("roc_auc", "std")).round(4)
    r_cv = load_csv("review_cv.csv").groupby("model").agg(
        cv_auc=("roc_auc", "mean"), cv_auc_sd=("roc_auc", "std")).round(4)

    lab = recs[recs["is_ongoing"] == 0]
    eff_cur = lab["expected_completed_current"].sum() / lab["n_current"].sum() * 1000
    eff_rec = lab["expected_completed_recommended"].sum() / \
        lab["n_recommended"].sum() * 1000

    # reviewer routing summary from per-reviewer calibration
    rev_by = load_csv("review_by_reviewer.csv")
    over = rev_by[rev_by["n"] >= 30].sort_values("pred_minus_actual").head(3)
    under = rev_by[rev_by["n"] >= 30].sort_values("pred_minus_actual").tail(3)

    with open(REPORTS / "SUMMARY.md", "w") as fh:
        fh.write("# Dynamic task distribution — model summary\n\n")
        fh.write("Grain: assignment (batch) for completion/abandonment; "
                 "submission for acceptance; review for reviewer accuracy. "
                 "Every feature uses only events strictly before the "
                 "prediction point (leak-audited, PASS in 00_prep).\n\n")
        fh.write("## 1. Batch model — P(complete) / P(abandon) (chronological test)\n\n")
        fh.write(batch[["model", "roc_auc", "pr_auc", "brier"]].round(4)
                 .to_markdown(index=False) + "\n\n")
        fh.write("GroupKFold-by-contributor stability (train):\n\n")
        fh.write(b_cv.to_markdown() + "\n\n")
        fh.write("## 2. Acceptance model — P(approval per submission)\n\n")
        fh.write(accept[["model", "roc_auc", "pr_auc", "brier"]].round(4)
                 .to_markdown(index=False) + "\n\n")
        fh.write("GroupKFold-by-contributor stability (train):\n\n")
        fh.write(a_cv.to_markdown() + "\n\n")
        fh.write("**Reading**: approval depends mostly on content quality, "
                 "unknowable at assignment — AUC ~0.65 is the honest ceiling "
                 "for profile+task features. The model still ranks risk "
                 "above random and is used as the submission-level acceptance "
                 "signal.\n\n")
        fh.write("## 3. Review model — P(approval per review at assignment)\n\n")
        fh.write(review[["model", "roc_auc", "pr_auc", "brier"]].round(4)
                 .to_markdown(index=False) + "\n\n")
        fh.write("GroupKFold-by-reviewer stability (train):\n\n")
        fh.write(r_cv.to_markdown() + "\n\n")
        fh.write("Reviewer routing (test window, reviewers with n>=30): "
                 "expected approve-rate vs realized — systematic deviators "
                 "are the QA candidates.\n\n")
        cols = ["reviewer_alias", "n", "mean_pred", "mean_actual", "pred_minus_actual"]
        fh.write("Biggest over-approvers (predicted << actual):\n\n")
        fh.write(over[cols].round(3).to_markdown(index=False) + "\n\n")
        fh.write("Closest to / above model expectation:\n\n")
        fh.write(under[cols].round(3).to_markdown(index=False) + "\n\n")
        fh.write("## 4. Allocation policy & pricing (all batches scored at "
                 "assignment point)\n\n")
        fh.write(f"- Batch size policy by model p_abandon: <=0.30 -> n=25, "
                 f"0.30-0.55 -> n=10, >0.55 -> n=2 (capped by task max).\n")
        fh.write(f"- Mean batch size: {lab['n_current'].mean():.1f} → "
                 f"{lab['n_recommended'].mean():.1f}\n")
        fh.write(f"- Completion efficiency per 1,000 allocated microtasks: "
                 f"{eff_cur:.0f} → {eff_rec:.0f} ({eff_rec / eff_cur:.1f}x)\n")
        fh.write(f"- Payment exposure: {lab['total_payment_current_etb'].sum():,.0f} → "
                 f"{lab['total_payment_recommended_etb'].sum():,.0f} ETB "
                 f"(-{(1 - lab['total_payment_recommended_etb'].sum() / lab['total_payment_current_etb'].sum()) * 100:.0f}%)\n")
        fh.write(f"- Suitability = 0.6 x P(complete|n_rec) + 0.4 x P(accept); "
                 f"price per microtask = task credit (ETB).\n\n")
        fh.write("## 5. Deliverable columns (artifacts/recommendations.csv)\n\n")
        fh.write("| column | meaning |\n|---|---|\n")
        fh.write("| assignment_id / contributor_id / task_id | ids (kept in the private artifact only) |\n")
        fh.write("| n_current / n_recommended | batch size now vs policy |\n")
        fh.write("| p_complete_current / p_complete_recommended | P(full batch done) |\n")
        fh.write("| p_abandon | P(abandonment) |\n")
        fh.write("| p_accept_expected | P(acceptance) shrunk toward task rate |\n")
        fh.write("| expected_completed_* | n x P(complete), all-or-nothing |\n")
        fh.write("| price_per_microtask_etb / total_payment_*_etb | pricing |\n")
        fh.write("| suitability_score / action | routing + change flag |\n\n")
        fh.write("## 6. Assumptions & caveats\n\n")
        fh.write("- Cold start: history features are NaN -> imputed; "
                 "is_cold_start flags first-batch users; acceptance shrinks "
                 "to the task/global rate.\n")
        fh.write("- P(complete) is all-or-nothing; partial submissions are "
                 "not counted in expected completions.\n")
        fh.write("- Extreme batch sizes (n>100) are extrapolated: the model "
                 "is optimistic there; realized full-completion for n>100 "
                 "is 13.5%.\n")
        fh.write("- Review 'accuracy' = agreement of reviewer decision with "
                 "model expectation (no ground truth in the DB); pending "
                 "reviews scored but unlabeled.\n")
        fh.write("- Payment numbers assume score_value = 1 ETB (task "
                 "credit), the platform's pricing ground truth.\n")
    print("report:", REPORTS / "SUMMARY.md")

    # deliverable predictions CSV (one row per batch, all model outputs)
    deliv = recs.merge(
        load_csv("batch_test_predictions.csv")[["assignment_id", "is_completed"]],
        on="assignment_id", how="left")
    deliv.to_csv(ARTIFACTS / "deliverable_predictions.csv", index=False)
    print("deliverable:", ARTIFACTS / "deliverable_predictions.csv",
          deliv.shape)


if __name__ == "__main__":
    main()
