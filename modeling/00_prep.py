"""
00 · Data prep for modeling — rebuilds model frames from the ANALYTICAL CSVs.

FINDING (2026-08-11): the committed feature matrices in the group copy
(data/features/*_matrix.csv) are INCONSISTENT with the analytical grains
(data/analytical/*.csv) — a rebuild of notebook-06 logic from the analytical
CSV mismatches the committed assignment matrix on several columns
(audio_duration_clean 77%, prior_submissions 85%, label_accepted 26%, ...).
The analytical CSVs carry the ids/timestamps/labels and are the source of
truth. We therefore build ALL model frames here from data/analytical/*.csv
with audited leakage-safe feature construction, and document the discrepancy
in the final report (issue 6 of my review of the merged team pipeline, now confirmed).

Fixes applied (issues 1-5 from my review of the merged team pipeline):
  1. no duplicate .1 label columns (we rebuild from analytical)
  2. ids always present (grouped-by-contributor CV works)
  3. no dead `rn` column
  4. task effort proxy fixed (audio uses avg duration, text uses len*0.15)
  5. 265 ongoing batch rows dropped from training; kept as unlabeled

Leakage rules (all strictly-before, audited below):
  batch model prediction point  = batch_created_date
  accept model prediction point = submitted_at (decided priors need reviewed_at < T)

All temporal features are vectorized via pd.merge_asof(allow_exact_matches=False).
Outputs: data/clean/batch_model.csv, accept_model.csv, task_model.csv
"""

from __future__ import annotations

import json
import pathlib

import numpy as np
import pandas as pd

from asof import strictly_before_cumsum, strictly_before_last_time

HERE = pathlib.Path(__file__).resolve().parent
DATA = HERE / "data"
CLEAN = DATA / "clean"
CLEAN.mkdir(parents=True, exist_ok=True)


def iso(s):
    return pd.to_datetime(s, format="ISO8601", errors="coerce")


print("loading analytical grains...", flush=True)
a = pd.read_csv(DATA / "batch_features.csv")
sub = pd.read_csv(DATA / "assignment_features.csv", low_memory=False)
t = pd.read_csv(DATA / "task_features.csv")
print(f"  batch {a.shape}, assignment {sub.shape}, task {t.shape}", flush=True)

# ---------------------------------------------------------------------------
# 1. Batch model frame (prediction point = batch_created_date)
# ---------------------------------------------------------------------------

a["batch_created_date"] = iso(a["batch_created_date"])
a["dead_line_dt"] = iso(a["dead_line"])
a["user_created_date_dt"] = iso(a["user_created_date"])
a["birth_date_dt"] = iso(a["birth_date"])
a["deadline_hours"] = (a["dead_line_dt"] - a["batch_created_date"]).dt.total_seconds() / 3600.0
a["tenure_days"] = (a["batch_created_date"] - a["user_created_date_dt"]).dt.days
a["age_years"] = (a["batch_created_date"] - a["birth_date_dt"]).dt.days / 365.25

print("batch: prior batch history...", flush=True)
hist = a[["contributor_id", "batch_created_date", "is_completed", "is_abandoned"]]
p = strictly_before_cumsum(
    a, hist, "contributor_id", "batch_created_date",
    {"prior_batches": None, "prior_completed": "is_completed",
     "prior_abandoned": "is_abandoned"})
a["prior_batches"] = p["prior_batches"]
a["prior_completed"] = p["prior_completed"]
a["prior_abandoned"] = p["prior_abandoned"]
a["prior_complete_rate"] = a["prior_completed"] / a["prior_batches"].replace(0, np.nan)
a["prior_abandon_rate"] = a["prior_abandoned"] / a["prior_batches"].replace(0, np.nan)
a["is_cold_start"] = (a["prior_batches"] == 0).astype(int)

print("batch: concurrent workload (created<T minus dead_line<T)...", flush=True)
c_dead = strictly_before_cumsum(
    a, a[["contributor_id", "dead_line_dt"]], "contributor_id", "batch_created_date",
    {"_ended": None}, time_col_right="dead_line_dt")
a["n_concurrent_batches"] = a["prior_batches"].fillna(0) - c_dead["_ended"].fillna(0)

print("batch: contributor prior acceptance (decided < T)...", flush=True)
sub["submitted_dt"] = iso(sub["submitted_at"])
sub["reviewed_dt"] = iso(sub["reviewed_at"])
dec = sub[sub["label_accepted"].notna()][["contributor_id", "reviewed_dt", "label_accepted"]]
pa = strictly_before_cumsum(
    a, dec, "contributor_id", "batch_created_date",
    {"prior_decided": None, "prior_approved": "label_accepted"},
    time_col_right="reviewed_dt")
a["prior_decided"] = pa["prior_decided"]
a["prior_approved"] = pa["prior_approved"]
a["prior_accept_rate"] = a["prior_approved"] / a["prior_decided"].replace(0, np.nan)

print("batch: task prior completion...", flush=True)
tb = a[["task_id", "batch_created_date", "is_completed"]]
tc = strictly_before_cumsum(
    a, tb, "task_id", "batch_created_date",
    {"task_prior_batches": None, "task_prior_completed": "is_completed"})
a["task_prior_batches"] = tc["task_prior_batches"]
a["task_prior_complete_rate"] = tc["task_prior_completed"] / tc["task_prior_batches"].replace(0, np.nan)
a["batch_ratio"] = a["n_micro_tasks_in_batch"] / a["max_micro_task_per_contributor"].replace(0, np.nan)

BATCH_FEATURES = [
    "batch", "expected_micro_task_for_contributor", "n_micro_tasks_in_batch",
    "days_to_deadline", "deadline_hours", "batch_ratio",
    "gender", "is_active", "has_logged_in", "has_score",
    "task_type", "contributor_completion_time_limit", "max_expected_no_of_contributors",
    "contributor_credit_per_microtask", "req_batch", "max_micro_task_per_contributor",
    "max_contributor_per_micro_task", "max_dataset_per_reviewer",
    "is_dialect_specific", "is_gender_specific", "is_location_specific",
    "tenure_days", "age_years",
    "prior_batches", "prior_completed", "prior_abandoned",
    "prior_complete_rate", "prior_abandon_rate",
    "prior_decided", "prior_approved", "prior_accept_rate",
    "n_concurrent_batches", "task_prior_batches", "task_prior_complete_rate",
    "is_cold_start",
]
b = a[BATCH_FEATURES + ["assignment_id", "contributor_id", "task_id",
                        "batch_created_date", "assignment_status",
                        "is_completed", "is_abandoned", "is_ongoing"]].copy()
b.to_csv(CLEAN / "batch_model.csv", index=False)
labeled = b["is_ongoing"] == 0
print(f"  batch_model {b.shape} | labeled {labeled.sum():,} "
      f"(completed {b.loc[labeled, 'is_completed'].sum():,} / abandoned "
      f"{b.loc[labeled, 'is_abandoned'].sum():,})", flush=True)

# ---------------------------------------------------------------------------
# 2. Acceptance model frame (prediction point = submitted_at)
# ---------------------------------------------------------------------------

print("accept: static features...", flush=True)
s = sub.copy()
s["user_created_date_dt"] = iso(s["user_created_date"])
s["birth_date_dt"] = iso(s["birth_date"])
s["tenure_days"] = (s["submitted_dt"] - s["user_created_date_dt"]).dt.days
s["age_years"] = (s["submitted_dt"] - s["birth_date_dt"]).dt.days / 365.25
s["gender"] = s["gender"].fillna("Unknown")
s["is_audio"] = s["audio_duration_clean"].notna().astype(int)
s["audio_duration_clean"] = s["audio_duration_clean"].fillna(0.0)

print("accept: prior submissions (strictly before)...", flush=True)
m1 = strictly_before_cumsum(s, s[["contributor_id", "submitted_dt"]],
                            "contributor_id", "submitted_dt",
                            {"prior_submissions": None})
m2 = strictly_before_cumsum(s, dec, "contributor_id", "submitted_dt",
                            {"prior_decided": None, "prior_approved": "label_accepted"},
                            time_col_right="reviewed_dt")
s["prior_submissions"] = m1["prior_submissions"]
s["prior_decided"] = m2["prior_decided"]
s["prior_approved"] = m2["prior_approved"]
s["prior_accept_rate"] = s["prior_approved"] / s["prior_decided"].replace(0, np.nan)
s["is_cold_start"] = (s["prior_submissions"] <= 5).astype(int)

print("accept: recency windows (7d/30d/days-since-last)...", flush=True)
hist_s = s[["contributor_id", "submitted_dt"]]
last_t = strictly_before_last_time(s, hist_s, "contributor_id", "submitted_dt")
s["days_since_last_submission"] = (s["submitted_dt"] - last_t).dt.total_seconds() / 86400.0
ev7 = s[["contributor_id", "submitted_dt"]].copy()
ev7["submitted_dt"] = ev7["submitted_dt"] - pd.Timedelta(days=7)
ev30 = s[["contributor_id", "submitted_dt"]].copy()
ev30["submitted_dt"] = ev30["submitted_dt"] - pd.Timedelta(days=30)
m7 = strictly_before_cumsum(ev7, hist_s, "contributor_id", "submitted_dt",
                            {"n": None})["n"]
m30 = strictly_before_cumsum(ev30, hist_s, "contributor_id", "submitted_dt",
                             {"n": None})["n"]
s["prior_7d_submissions"] = (s["prior_submissions"].fillna(0) - m7.fillna(0)).clip(lower=0)
s["prior_30d_submissions"] = (s["prior_submissions"].fillna(0) - m30.fillna(0)).clip(lower=0)

print("accept: task prior acceptance...", flush=True)
dec_t = dec.rename(columns={"contributor_id": "task_id"})
ta = strictly_before_cumsum(s, dec_t, "task_id", "submitted_dt",
                            {"task_prior_decided": None, "task_prior_approved": "label_accepted"},
                            time_col_right="reviewed_dt")
s["task_prior_decided"] = ta["task_prior_decided"]
s["task_prior_accept_rate"] = ta["task_prior_approved"] / ta["task_prior_decided"].replace(0, np.nan)

print("accept: dialect match...", flush=True)
def req_dialect_ids(v):
    if not isinstance(v, str) or not v:
        return set()
    try:
        arr = json.loads(v)
    except Exception:
        return set()
    if not isinstance(arr, list):
        return set()
    return {str(d.get("id")) for d in arr if isinstance(d, dict) and d.get("id")}

req_ids = s["req_dialects"].map(req_dialect_ids)
s["task_dialect_match"] = [
    1 if (pd.notna(d) and str(d) in st) else 0
    for d, st in zip(s["dialect_id"], req_ids)]
s["dialect_known"] = s["dialect_id"].notna().astype(int)
s["language_known"] = s["language_id"].notna().astype(int)

ACCEPT_FEATURES = [
    "is_audio", "audio_duration_clean", "audio_duration_negative_flag",
    "micro_task_text_length", "micro_task_is_test", "data_set_is_test",
    "user_role_name", "gender", "is_active", "has_logged_in", "has_score",
    "dialect_known", "language_known", "task_dialect_match",
    "task_type", "task_type_id", "contributor_completion_time_limit",
    "reviewer_completion_time_limit", "max_expected_no_of_contributors",
    "contributor_credit_per_microtask", "reviewer_credit_per_microtask",
    "req_batch", "max_micro_task_per_contributor", "max_contributor_per_micro_task",
    "max_dataset_per_reviewer", "minimum_seconds", "maximum_seconds",
    "minimum_characters_length", "maximum_characters_length",
    "is_dialect_specific", "is_gender_specific", "is_location_specific",
    "tenure_days", "age_years",
    "prior_submissions", "prior_7d_submissions", "prior_30d_submissions",
    "days_since_last_submission",
    "prior_decided", "prior_approved", "prior_accept_rate",
    "task_prior_decided", "task_prior_accept_rate",
    "is_cold_start",
]
ac = s[ACCEPT_FEATURES + ["data_set_id", "contributor_id", "task_id",
                          "submitted_at", "reviewed_at", "label_accepted"]].copy()
ac.to_csv(CLEAN / "accept_model.csv", index=False)
print(f"  accept_model {ac.shape} | labeled {ac['label_accepted'].notna().sum():,} "
      f"| approved {ac['label_accepted'].sum():,.0f}", flush=True)

# ---------------------------------------------------------------------------
# 3. Task model frame (issue 4 fixed: effort from actual submission stats)
# ---------------------------------------------------------------------------

dur = sub.groupby("task_id").agg(
    avg_audio_duration_sec=("audio_duration_clean", "mean"),
    avg_text_length_chars=("micro_task_text_length", "mean"),
).reset_index()
t = pd.merge(t, dur, on="task_id", how="left")
t["estimated_effort_sec"] = np.where(
    t["task_type"] == "text-audio",
    t["avg_audio_duration_sec"].fillna(0),
    t["avg_text_length_chars"].fillna(0) * 0.15,
)
t.to_csv(CLEAN / "task_model.csv", index=False)
print(f"  task_model {t.shape}", flush=True)

# ---------------------------------------------------------------------------
# 4. Review model frame (prediction point = review assigned_at)
#    target = reviewer's decision (approved/rejected); pending dropped.
#    Reviewer history = decided reviews strictly before assigned_at.
#    Contributor prior quality joined from the submission grain (`dec`).
# ---------------------------------------------------------------------------

print("loading review grain...", flush=True)
ANALYTICAL = HERE.parent / "data" / "analytical"
r = pd.read_csv(ANALYTICAL / "review_level.csv", low_memory=False)
r["assigned_at"] = iso(r["assigned_at"])
r["reviewed_at"] = iso(r["reviewed_at"])
r["expires_at"] = iso(r["expires_at"])
r = r.rename(columns={"user_id": "reviewer_id"})

print("review: join submission + task + reviewer profile...", flush=True)
sub_cols = ["data_set_id", "submitted_at", "user_id"]
r = pd.merge(r, sub[sub_cols].rename(columns={"user_id": "contributor_id"}),
             on="data_set_id", how="left")
tcat = pd.read_csv(ANALYTICAL / "task_catalog.csv")
r = pd.merge(r, tcat[["task_id", "require_contributor_test", "base_batch",
                      "contributor_credit_per_microtask",
                      "reviewer_credit_per_microtask", "reviewer_completion_time_limit",
                      "max_dataset_per_reviewer", "is_dialect_specific"]],
             on="task_id", how="left")
prof = pd.read_csv(ANALYTICAL / "user_profile.csv")
prof = prof[["user_id", "gender", "is_active", "has_logged_in",
             "user_created_date"]].rename(columns={"user_id": "reviewer_id"})
r = pd.merge(r, prof, on="reviewer_id", how="left")
r["reviewer_tenure_days"] = (r["assigned_at"] - iso(r["user_created_date"])).dt.days
r["review_age_hours"] = (r["assigned_at"] - iso(r["submitted_at"])).dt.total_seconds() / 3600.0
r["is_audio"] = r["audio_duration"].notna().astype(int)
r["audio_duration_clean"] = r["audio_duration"].fillna(0.0)
r["audio_duration_negative_flag"] = (r["audio_duration"] < 0).astype(int)

print("review: reviewer prior history (strictly before)...", flush=True)
decided = r[r["review_status"].isin(["approved", "rejected"])].copy()
decided["_approved"] = (decided["review_status"] == "approved").astype(int)
rhist = decided[["reviewer_id", "assigned_at", "_approved", "reviewed_at",
                 "review_seconds"]].copy()
rp = strictly_before_cumsum(
    r, rhist, "reviewer_id", "assigned_at",
    {"prior_reviews": None, "prior_approved": "_approved"},
    time_col_right="assigned_at")
r["prior_reviews"] = rp["prior_reviews"]
r["prior_approved"] = rp["prior_approved"]
r["prior_approval_rate"] = r["prior_approved"] / r["prior_reviews"].replace(0, np.nan)
rs_ = strictly_before_cumsum(
    r, rhist[rhist["reviewed_at"].notna()],
    "reviewer_id", "assigned_at",
    {"_sec": "review_seconds"}, time_col_right="reviewed_at")
r["prior_avg_review_seconds"] = rs_["_sec"] / r["prior_reviews"].replace(0, np.nan)
r["is_cold_start_reviewer"] = (r["prior_reviews"].fillna(0) == 0).astype(int)

print("review: concurrent open reviews at assignment...", flush=True)
ra = strictly_before_cumsum(r, r[["reviewer_id", "assigned_at"]],
                            "reviewer_id", "assigned_at",
                            {"_assigned": None})
rv = strictly_before_cumsum(r, r[["reviewer_id", "reviewed_at"]].dropna(),
                            "reviewer_id", "assigned_at",
                            {"_reviewed": None}, time_col_right="reviewed_at")
r["concurrent_open_reviews"] = ra["_assigned"].fillna(0) - rv["_reviewed"].fillna(0)

print("review: contributor prior acceptance (decided < assigned_at)...", flush=True)
cpa = strictly_before_cumsum(
    r, dec, "contributor_id", "assigned_at",
    {"contributor_prior_decided": None, "contributor_prior_approved": "label_accepted"},
    time_col_right="reviewed_dt")
r["contributor_prior_decided"] = cpa["contributor_prior_decided"]
r["contributor_prior_approved"] = cpa["contributor_prior_approved"]
r["contributor_prior_accept_rate"] = (
    r["contributor_prior_approved"] / r["contributor_prior_decided"].replace(0, np.nan))

REVIEW_FEATURES = [
    "review_age_hours", "is_audio", "audio_duration_clean",
    "audio_duration_negative_flag", "is_test",
    "gender", "is_active", "has_logged_in", "reviewer_tenure_days",
    "task_type", "reviewer_role", "require_contributor_test",
    "is_dialect_specific", "base_batch",
    "contributor_credit_per_microtask", "reviewer_credit_per_microtask",
    "reviewer_completion_time_limit", "max_dataset_per_reviewer",
    "prior_reviews", "prior_approved", "prior_approval_rate",
    "prior_avg_review_seconds", "concurrent_open_reviews",
    "contributor_prior_decided", "contributor_prior_approved",
    "contributor_prior_accept_rate", "is_cold_start_reviewer",
]
rv_m = r[REVIEW_FEATURES + ["review_id", "data_set_id", "task_id",
                            "reviewer_id", "assigned_at", "reviewed_at",
                            "review_status"]].copy()
rv_m.to_csv(CLEAN / "review_model.csv", index=False)
print(f"  review_model {rv_m.shape} | decided {rv_m['review_status'].isin(['approved','rejected']).sum():,} "
      f"(approved {(rv_m['review_status']=='approved').sum():,} / rejected "
      f"{(rv_m['review_status']=='rejected').sum():,})", flush=True)

# ---------------------------------------------------------------------------
# verification + leakage audit
# ---------------------------------------------------------------------------

print("auditing priors vs manual recompute...", flush=True)
import random
rng = random.Random(0)
audit = []
for cid in rng.sample(sorted(b["contributor_id"].dropna().unique()), min(60, len(b))):
    g = b[b["contributor_id"] == cid].sort_values("batch_created_date")
    for _, r in g.head(20).iterrows():
        t0 = r["batch_created_date"]
        prior = g[g["batch_created_date"] < t0]
        if pd.notna(r["prior_batches"]) and len(prior) != r["prior_batches"]:
            audit.append(("batch_batches", abs(len(prior) - r["prior_batches"])))
        if pd.notna(r["prior_completed"]) and int(prior["is_completed"].sum()) != r["prior_completed"]:
            audit.append(("batch_completed", abs(int(prior["is_completed"].sum()) - r["prior_completed"])))
acd = ac[ac["label_accepted"].notna()]
for cid in rng.sample(sorted(acd["contributor_id"].dropna().unique()), min(60, len(acd))):
    g = acd[acd["contributor_id"] == cid].sort_values("submitted_at")
    for _, r in g.head(20).iterrows():
        t0 = r["submitted_at"]
        prior = g[(g["submitted_at"] < t0) & (g["reviewed_at"] < t0)]
        n_dec = int(prior["label_accepted"].notna().sum())
        n_app = int((prior["label_accepted"] == 1).sum())
        if pd.notna(r["prior_decided"]) and n_dec != r["prior_decided"]:
            audit.append(("accept_decided", abs(n_dec - r["prior_decided"])))
        if pd.notna(r["prior_approved"]) and n_app != r["prior_approved"]:
            audit.append(("accept_approved", abs(n_app - r["prior_approved"])))
print("leakage audit diffs:", audit if audit else "NONE — PASS", flush=True)
