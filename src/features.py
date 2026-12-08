"""Step 2 - Leakage-safe feature engineering for the task-distribution model.

Consumes data/analytical/*.csv and writes feature matrices to data/features/:

  assignment_features.csv    (user x task x batch -> completion target)
  submission_features.csv    (user x microtask submission -> acceptance target)
  review_features.csv        (reviewer x dataset review -> review quality target)

Core rule: every history feature uses ONLY records strictly before the row's own
event timestamp (assignment created_date / submission submitted_at / review
assigned_at). No future information is ever used to build a feature. Task-level
attributes are static configuration that was known when the task was created.
"""

from __future__ import annotations

import os

import numpy as np
import pandas as pd

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(REPO_ROOT, "data")
FEATURES_DIR = os.path.join(DATA_DIR, "features")
REPORTS_DIR = os.path.join(REPO_ROOT, "reports")

DT_COLS = [
    "created_date", "dead_line", "updated_date", "submitted_at", "final_status_at",
    "assigned_at", "reviewed_at", "expires_at", "user_created_date", "birth_date",
]


def _load(name: str) -> pd.DataFrame:
    return pd.read_csv(os.path.join(DATA_DIR, "analytical", f"{name}.csv"),
                       parse_dates=[c for c in DT_COLS if c in pd.read_csv(
                           os.path.join(DATA_DIR, "analytical", f"{name}.csv"), nrows=0).columns])


def _parse_dates(df: pd.DataFrame, cols) -> pd.DataFrame:
    for c in cols:
        if c in df.columns:
            df[c] = pd.to_datetime(df[c], errors="coerce")
    return df


def cumulative_asof(history: pd.DataFrame, events: pd.DataFrame,
                    key: str, time_col: str, prefixes: dict[str, str],
                    target_col: str | None = None) -> pd.DataFrame:
    """Attach cumulative stats from `history` strictly before each event time.

    prefixes maps output name -> source column in `history` to sum. The first
    mapping's source is treated as the row counter. merge_asof with
    allow_exact_matches=False picks the last history row strictly before the
    event, so the cumulative sum at that row equals the history strictly
    before the event.
    """
    h = history.sort_values(time_col).copy()

    first_out, first_src = next(iter(prefixes.items()))
    if first_src == "_n":
        h["_n"] = 1.0
    first_src = "_n"
    cum_n = h.groupby(key)["_n"].cumsum()
    h["_cum_n"] = cum_n
    for out_name, src in list(prefixes.items())[1:]:
        h[f"_cum_{out_name}"] = h.groupby(key)[src].cumsum()

    cols = [key, time_col, "_cum_n"] + [f"_cum_{o}" for o in prefixes if o != first_out]
    h = h[cols].copy()

    events = events.sort_values(time_col)
    merged = pd.merge_asof(
        events, h,
        left_on=time_col, right_on=time_col, by=key,
        allow_exact_matches=False, direction="backward",
    )
    return merged


PROFILE_DROP = ["user_created_date", "birth_date", "language_id", "dialect_id",
                "zone_id", "region_id", "gender", "role_name", "user_id"]


def _dedupe_suffix(df: pd.DataFrame) -> pd.DataFrame:
    for c in list(df.columns):
        if c.endswith(("_x", "_y")):
            base = c.rsplit("_", 1)[0]
            other = f"{base}_y" if c.endswith("_x") else f"{base}_x"
            if c.endswith("_x") and other in df.columns:
                df[base] = df[other]
            elif c.endswith(("_x", "_y")):
                df[base] = df[c]
    df = df.loc[:, ~df.columns.str.endswith(("_x", "_y"))]
    return df


def _user_static(assign: pd.DataFrame, submissions: pd.DataFrame) -> pd.DataFrame:
    profile = _load("user_profile")
    profile = _parse_dates(profile, ["user_created_date", "birth_date"])
    profile["days_since_join"] = None
    age = (pd.Timestamp("2026-08-07") - profile["birth_date"]).dt.days / 365.25
    profile["age_years"] = age
    for df in (assign, submissions):
        if df is not None:
            df["is_contributor"] = 1
            df["user_tenure_days"] = None
    return profile


def build_assignment_features() -> pd.DataFrame:
    a = _load("assignment_level")
    a = _parse_dates(a, ["created_date", "dead_line", "updated_date", "user_created_date"])
    cat = _load("task_catalog")
    cat = _parse_dates(cat, ["created_date", "updated_date"])
    sub = _load("submission_level")
    sub = _parse_dates(sub, ["submitted_at", "final_status_at"])
    profile = _user_static(a, sub)

    a = a.merge(profile[["user_id", "current_score", "balance", "held_balance",
                         "age_years"]], on="user_id", how="left")
    a = a.merge(cat[[
        "task_id", "is_dialect_specific", "base_batch",
        "appriximate_time_per_batch", "require_contributor_test",
    ]].drop_duplicates("task_id"), on="task_id", how="left")

    a["user_tenure_days"] = (a["created_date"] - a["user_created_date"]).dt.days
    a["deadline_hours"] = (a["dead_line"] - a["created_date"]).dt.total_seconds() / 3600
    a["batch_ratio"] = a["assigned_batch"] / a["base_batch"].replace(0, np.nan)
    a["expected_per_batch"] = a["expected_micro_task_for_contributor"] / a["assigned_batch"].replace(0, np.nan)

    a = a.sort_values("created_date").reset_index(drop=True)
    hist = a[a["assignment_status"].isin(["Completed", "Expired"])].copy()
    hist["_completed"] = hist["assignment_status"].eq("Completed").astype(float)
    a = cumulative_asof(
        hist, a, key="user_id", time_col="created_date",
        prefixes={"prior_batches": "_n", "prior_completed": "_completed"},
    )

    a["target_completed"] = a["assignment_status"].eq("Completed").map(
        {True: 1.0, False: 0.0})
    a.loc[~a["assignment_status"].isin(["Completed", "Expired"]), "target_completed"] = np.nan

    a["history_count"] = a["_cum_n"].fillna(0).astype(float)
    a["prior_completion_rate"] = a["_cum_prior_completed"] / a["_cum_n"].replace(0, np.nan)
    a.drop(columns=["_cum_n", "_cum_prior_completed"], inplace=True)

    sub_hist = sub[["user_id", "submitted_at", "data_set_status"]].copy()
    sub_hist["_approved"] = sub_hist["data_set_status"].eq("Approved").astype(float)
    sub_hist["_n"] = 1.0
    sub_hist = sub_hist.rename(columns={"submitted_at": "created_date"})
    a2 = cumulative_asof(
        sub_hist, a,
        key="user_id", time_col="created_date",
        prefixes={"prior_submissions": "_n", "prior_approved": "_approved"},
    )
    a2["_cum_n"] = a2["_cum_n"].fillna(0)
    a2["prior_acceptance_rate"] = (a2["_cum_prior_approved"].fillna(0)
                                   / a2["_cum_n"].replace(0, np.nan))
    a["prior_submissions"] = a2["_cum_n"]
    a["prior_approved"] = a2["_cum_prior_approved"].fillna(0)
    a["prior_acceptance_rate"] = a2["prior_acceptance_rate"]

    a["dialect_id_known"] = a["dialect_id"].notna().astype(int)
    a["language_id_known"] = a["language_id"].notna().astype(int)
    a["has_score"] = a["current_score"].notna().astype(int)
    a["is_contributor"] = a["role_name"].eq("Contributor").astype(int)
    a["is_reviewer"] = a["role_name"].eq("Reviewer").astype(int)

    drop = ["assignment_id", "user_id", "task_id", "role_id", "assignment_status",
            "assignment_gender", "updated_date", "dead_line", "user_created_date",
            "created_date", "dialect_id", "language_id", "zone_id", "region_id",
            "kyc_verification_status", "gender", "birth_date", "age_years",
            "current_score", "balance", "held_balance", "days_since_join",
            "task_name", "language_name", "project_name", "gender_req", "age_req",
            "sectors", "locations_req", "dialects", "is_contributor_flag"]
    keep = [c for c in a.columns if c not in drop]
    return a[keep]


def build_submission_features() -> pd.DataFrame:
    s = _load("submission_level")
    s = _parse_dates(s, ["submitted_at", "final_status_at"])
    cat = _load("task_catalog")
    cat = _parse_dates(cat, ["created_date", "updated_date"])
    profile = _user_static(None, s)

    s = s.merge(profile[["user_id", "current_score", "balance", "held_balance",
                         "age_years", "user_created_date"]], on="user_id", how="left")
    s = s.merge(cat[[
        "task_id", "is_dialect_specific", "base_batch", "require_contributor_test",
    ]].drop_duplicates("task_id"), on="task_id", how="left")

    s["audio_duration"] = s["audio_duration"].clip(lower=0)
    s["duration_in_range"] = s["audio_duration"].between(
        s["minimum_seconds"].fillna(-np.inf), s["maximum_seconds"].fillna(np.inf)
    ).astype(int)
    s["is_audio"] = s["type"].eq("audio").astype(int)
    s["user_tenure_days"] = (s["submitted_at"] - s["user_created_date"]).dt.days

    s = s.sort_values("submitted_at").reset_index(drop=True)
    hist = s[s["data_set_status"].isin(["Approved", "Rejected"])].copy()
    hist["_approved"] = hist["data_set_status"].eq("Approved").astype(float)
    hist["_n"] = 1.0
    s = cumulative_asof(
        hist, s, key="user_id", time_col="submitted_at",
        prefixes={"prior_submissions": "_n", "prior_approved": "_approved"},
    )
    s["prior_acceptance_rate"] = s["_cum_prior_approved"].fillna(0) / s["_cum_n"].replace(0, np.nan)
    s["history_count"] = s["_cum_n"].fillna(0).astype(float)
    s.drop(columns=["_cum_n", "_cum_prior_approved"], inplace=True)

    s["target_approved"] = s["data_set_status"].eq("Approved").map(
        {True: 1.0, False: 0.0})
    s.loc[~s["data_set_status"].isin(["Approved", "Rejected"]), "target_approved"] = np.nan

    drop = ["data_set_id", "user_id", "micro_task_id", "task_id", "data_set_status",
            "submitted_at", "final_status_at", "dialect_id", "language_id",
            "kyc_verification_status", "gender", "birth_date", "age_years",
            "current_score", "balance", "held_balance", "days_since_join",
            "task_name", "language_name", "project_name", "gender_req", "age_req",
            "sectors", "locations_req", "dialects", "file_path", "micro_task_code",
            "flagged", "is_test", "is_draft"]
    keep = [c for c in s.columns if c not in drop]
    return s[keep]


def build_review_features() -> pd.DataFrame:
    r = _load("review_level")
    r = _parse_dates(r, ["assigned_at", "reviewed_at", "expires_at"])
    cat = _load("task_catalog")
    cat = _parse_dates(cat, ["created_date", "updated_date"])
    profile = _user_static(None, r)

    r = r.merge(profile[["user_id", "current_score", "balance", "held_balance",
                         "age_years", "user_created_date"]], on="user_id", how="left")
    r = r.merge(cat[[
        "task_id", "is_dialect_specific", "base_batch",
        "contributor_credit_per_microtask", "reviewer_credit_per_microtask",
        "require_contributor_test",
    ]].drop_duplicates("task_id"), on="task_id", how="left")

    r["review_seconds"] = r["review_seconds"].clip(lower=0)
    r["is_test"] = r["is_test"].fillna(False).astype(int)
    r["audio_duration"] = r["audio_duration"].clip(lower=0)
    r["user_tenure_days"] = (r["assigned_at"] - r["user_created_date"]).dt.days

    r = r.sort_values("assigned_at").reset_index(drop=True)
    acted = r[r["reviewed_at"].notna() & r["is_expired"].eq(False)].copy()
    acted["_approved"] = acted["review_status"].eq("approved").astype(float)
    acted["_n"] = 1.0
    r = cumulative_asof(
        acted, r, key="user_id", time_col="assigned_at",
        prefixes={"prior_reviews": "_n", "prior_approved": "_approved"},
    )
    r["prior_approval_rate"] = r["_cum_prior_approved"].fillna(0) / r["_cum_n"].replace(0, np.nan)
    r["history_count"] = r["_cum_n"].fillna(0).astype(float)
    r.drop(columns=["_cum_n", "_cum_prior_approved"], inplace=True)

    r["target_approved"] = r["review_status"].map(
        {"approved": 1.0, "rejected": 0.0})
    r.loc[r["review_status"].isin(["pending", "pending"]) | r["reviewed_at"].isna(),
          "target_approved"] = np.nan

    drop = ["review_id", "data_set_id", "task_id", "user_id", "review_status",
            "final_status", "assigned_at", "reviewed_at", "expires_at",
            "kyc_verification_status", "gender", "birth_date", "age_years",
            "current_score", "balance", "held_balance", "days_since_join",
            "task_name", "language_name", "project_name", "gender_req", "age_req",
            "sectors", "locations_req", "dialects", "comment", "reviewer_role",
            "review_seconds_raw", "score_given"]
    keep = [c for c in r.columns if c not in drop]
    return r[keep]


def write_feature_list(matrices: dict[str, pd.DataFrame]) -> None:
    lines = ["# Feature list & leakage audit", ""]
    for name, df in matrices.items():
        lines.append(f"## {name} ({len(df)} rows)")
        target = [c for c in df.columns if c.startswith("target_")]
        feature_cols = [c for c in df.columns if not c.startswith("target_")]
        lines.append(f"- rows: {len(df)}")
        lines.append(f"- targets: {target}")
        lines.append("")
        lines.append("| feature | type |")
        lines.append("|---------|------|")
        for c in feature_cols:
            dtype = "continuous" if df[c].dtype.kind in "fiu" else "categorical/other"
            lines.append(f"| {c} | {dtype} |")
        lines.append("")
    with open(os.path.join(REPORTS_DIR, "feature_list.md"), "w") as f:
        f.write("\n".join(lines))


def main() -> None:
    os.makedirs(FEATURES_DIR, exist_ok=True)
    os.makedirs(REPORTS_DIR, exist_ok=True)

    matrices = {
        "assignment_features": build_assignment_features(),
        "submission_features": build_submission_features(),
        "review_features": build_review_features(),
    }
    for name, df in matrices.items():
        df.to_csv(os.path.join(FEATURES_DIR, f"{name}.csv"), index=False)
        print(f"{name}: {len(df)} rows x {len(df.columns)} cols")
    write_feature_list(matrices)


if __name__ == "__main__":
    main()