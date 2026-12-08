"""Step 1 - Data & Analytics extraction for the task-distribution ML model.

Extracts the analytical datasets from the platform PostgreSQL database:

  data/analytical/task_catalog.csv        task x requirement x payment x type
  data/analytical/assignment_level.csv    one row per batch handed to a contributor
  data/analytical/submission_level.csv    one row per microtask submission (data_set)
  data/analytical/review_level.csv        one row per review action by a reviewer

Also evaluates baseline (fixed allocation) metrics and writes the cleaning log
to reports/. All output rows are raw extracts; leakage-safe, time-bounded
features are built later in features.py (only using records strictly before the
row's own event timestamp).
"""

from __future__ import annotations

import argparse
import json
import os
from datetime import datetime

import pandas as pd

from src.db import get_engine

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(REPO_ROOT, "data")
REPORTS_DIR = os.path.join(REPO_ROOT, "reports")


def _query(engine, sql: str) -> pd.DataFrame:
    return pd.read_sql(sql, engine)


def extract_task_catalog(engine) -> pd.DataFrame:
    return _query(engine, """
        SELECT
            t.id::text                                  AS task_id,
            t.name                                      AS task_name,
            p.name                                      AS project_name,
            tt.task_type                                AS task_type,
            l.name                                      AS language_name,
            t.require_contributor_test,
            t.is_closed,
            t.distribution_started,
            t.contributor_completion_time_limit,
            t.reviewer_completion_time_limit,
            t.max_expected_no_of_contributors,
            tp.contributor_credit_per_microtask,
            tp.reviewer_credit_per_microtask,
            CASE WHEN tr.is_dialect_specific THEN 1 ELSE 0 END AS is_dialect_specific,
            COALESCE(tr.dialects, '[]'::jsonb)::text    AS dialects,
            CASE WHEN tr.is_gender_specific THEN 1 ELSE 0 END AS is_gender_specific,
            COALESCE(tr.gender, '[]'::jsonb)::text      AS gender_req,
            CASE WHEN tr.is_age_specific THEN 1 ELSE 0 END AS is_age_specific,
            COALESCE(tr.age, '[]'::jsonb)::text         AS age_req,
            CASE WHEN tr.is_sector_specific THEN 1 ELSE 0 END AS is_sector_specific,
            COALESCE(array_to_string(tr.sectors, '|'), '') AS sectors,
            CASE WHEN tr.is_location_specific THEN 1 ELSE 0 END AS is_location_specific,
            COALESCE(tr.locations, '[]'::jsonb)::text   AS locations_req,
            tr.batch                                    AS base_batch,
            tr.appriximate_time_per_batch,
            tr.minimum_seconds,
            tr.maximum_seconds,
            tr.minimum_characters_length,
            tr.maximum_characters_length,
            tr.max_micro_task_per_contributor,
            tr.max_dataset_per_reviewer,
            tr.max_contributor_per_micro_task,
            tr.max_retry_per_task,
            t.created_date,
            t.updated_date
        FROM task t
        JOIN task_type tt ON tt.id = t.task_type_id
        LEFT JOIN setting.language l ON l.id = t.language_id
        LEFT JOIN task_requirement tr ON tr.task_id = t.id
        LEFT JOIN task_payment tp ON tp.task_id = t.id
        LEFT JOIN project p ON p.id = t.project_id
        ORDER BY t.created_date
    """)


def extract_assignments(engine) -> pd.DataFrame:
    return _query(engine, """
        SELECT
            cmt.id                              AS assignment_id,
            cmt.contributor_id                  AS user_id,
            cmt.task_id,
            cmt.status                          AS assignment_status,
            cmt.gender                          AS assignment_gender,
            cmt.batch                           AS assigned_batch,
            cmt.current_batch,
            cmt.total_micro_tasks,
            cmt.expected_micro_task_for_contributor,
            cmt.created_date,
            cmt.dead_line,
            cmt.updated_date,
            u.role_id, r.name                   AS role_name,
            u.language_id,
            u.dialect_id,
            u.zone_id,
            u.region_id,
            u.gender                            AS user_gender,
            u.kyc_verification_status,
            u.is_active,
            u.has_logged_in,
            u.created_date                      AS user_created_date,
            tt.task_type,
            t.name                              AS task_name,
            tp.contributor_credit_per_microtask,
            tp.reviewer_credit_per_microtask
        FROM task_distribution.contributor_micro_tasks cmt
        JOIN users u ON u.id = cmt.contributor_id
        JOIN role r ON r.id = u.role_id
        JOIN task t ON t.id = cmt.task_id
        JOIN task_type tt ON tt.id = t.task_type_id
        LEFT JOIN task_requirement tr ON tr.task_id = t.id
        LEFT JOIN task_payment tp ON tp.task_id = t.id
        ORDER BY cmt.created_date
    """)


def extract_submissions(engine) -> pd.DataFrame:
    return _query(engine, """
        SELECT
            ds.id                                   AS data_set_id,
            ds.status                               AS data_set_status,
            ds.is_test,
            ds.is_flagged                           AS flagged,
            ds.audio_duration,
            ds.type                                 AS type,
            ds.created_date                         AS submitted_at,
            ds.updated_date                         AS final_status_at,
            ds.contributor_id                       AS user_id,
            ds.micro_task_id,
            ds.dialect_id,
            ds.language_id,
            mt.task_id,
            tt.task_type,
            t.name                                  AS task_name,
            tp.contributor_credit_per_microtask,
            tp.reviewer_credit_per_microtask,
            tr.minimum_seconds, tr.maximum_seconds,
            tr.minimum_characters_length, tr.maximum_characters_length
        FROM data_set ds
        JOIN micro_task mt ON mt.id = ds.micro_task_id
        JOIN task t ON t.id = mt.task_id
        JOIN task_type tt ON tt.id = t.task_type_id
        LEFT JOIN task_requirement tr ON tr.task_id = t.id
        LEFT JOIN task_payment tp ON tp.task_id = t.id
        ORDER BY ds.created_date
    """)


def extract_reviews(engine) -> pd.DataFrame:
    return _query(engine, """
        SELECT
            dsr.id                         AS review_id,
            dsr.data_set_id,
            dsr.task_id,
            dsr.reviewer_id                AS user_id,
            dsr.status                     AS review_status,
            dsr.is_flagged,
            dsr.is_uncertain,
            dsr.is_expired,
            dsr.score_given,
            dsr.assigned_at,
            dsr.reviewed_at,
            dsr.expires_at,
            CASE WHEN dsr.reviewed_at IS NOT NULL
                 THEN EXTRACT(EPOCH FROM (dsr.reviewed_at - dsr.assigned_at)) ELSE NULL END
                                           AS review_seconds,
            ds.status                      AS final_status,
            ds.is_test,
            ds.audio_duration,
            tt.task_type,
            t.name                         AS task_name,
            r.name                         AS reviewer_role
        FROM data_set_review dsr
        JOIN data_set ds ON ds.id = dsr.data_set_id
        JOIN task t ON t.id = dsr.task_id
        JOIN task_type tt ON tt.id = t.task_type_id
        LEFT JOIN users u ON u.id = dsr.reviewer_id
        LEFT JOIN role r ON r.id = u.role_id
        ORDER BY dsr.assigned_at
    """)


def extract_users(engine) -> pd.DataFrame:
    return _query(engine, """
        SELECT
            u.id::text                             AS user_id,
            r.name                                 AS role_name,
            u.language_id::text,
            u.dialect_id::text,
            u.zone_id::text,
            u.region_id::text,
            u.gender,
            u.birth_date,
            u.kyc_verification_status,
            u.is_active,
            u.has_logged_in,
            u.created_date                          AS user_created_date,
            us.score                                AS current_score,
            w.balance,
            w.held_balance
        FROM users u
        LEFT JOIN role r ON r.id = u.role_id
        LEFT JOIN task_distribution.user_score us ON us.user_id = u.id
        LEFT JOIN wallet w ON w.user_id = u.id
    """)


def extract_settings(engine) -> pd.DataFrame:
    out = {}
    out["language"] = _query(engine, "SELECT id, name, code FROM setting.language")
    out["dialect"] = _query(engine, """
        SELECT d.id, d.name, l.name AS language_name
        FROM setting.dialect d LEFT JOIN setting.language l ON l.id = d.language_id""")
    out["region"] = _query(engine, "SELECT id, name FROM setting.region")
    out["rejection_type"] = _query(engine, "SELECT id, name FROM setting.rejection_type")
    out["annotation"] = _query(engine, "SELECT id, name FROM setting.annotation")
    out["flag_type"] = _query(engine, "SELECT id, name FROM setting.flag_type")
    return out


def build_baselines(engine) -> pd.DataFrame:
    q = _query(engine, """
        SELECT
            (SELECT count(*) FROM task_distribution.contributor_micro_tasks) AS assignments_total,
            (SELECT count(*) FROM task_distribution.contributor_micro_tasks WHERE status='Completed') AS assignments_completed,
            (SELECT count(*) FROM task_distribution.contributor_micro_tasks WHERE status='Expired') AS assignments_expired,
            (SELECT count(*) FROM data_set) AS submissions_total,
            (SELECT count(*) FROM data_set WHERE status='Approved') AS submissions_approved,
            (SELECT count(*) FROM data_set WHERE status='Rejected') AS submissions_rejected,
            (SELECT count(*) FROM data_set WHERE status='Pending') AS submissions_pending,
            (SELECT count(*) FROM data_set_review WHERE status='approved') AS reviews_approved,
            (SELECT count(*) FROM data_set_review WHERE status='rejected') AS reviews_rejected
    """)
    row = q.iloc[0].astype(float)
    decided = row["submissions_approved"] + row["submissions_rejected"]
    return pd.DataFrame([{
        "metric": "assignment completion rate",
        "fixed_allocation_rate": row["assignments_completed"] / row["assignments_total"],
        "n_events": int(row["assignments_total"]),
    }, {
        "metric": "assignment abandonment rate",
        "fixed_allocation_rate": row["assignments_expired"] / row["assignments_total"],
        "n_events": int(row["assignments_total"]),
    }, {
        "metric": "submission acceptance rate",
        "fixed_allocation_rate": row["submissions_approved"] / decided,
        "n_events": int(decided),
    }])


def write_cleaning_log(tables, out_path: str) -> None:
    lines = []
    lines.append("# Cleaning / extraction log\n")
    for name, df in tables.items():
        lines.append(f"## {name}")
        lines.append(f"- rows: {len(df):,}")
        lines.append(f"- columns: {len(df.columns)}")
        dup = int(df.duplicated().sum())
        lines.append(f"- duplicate rows: {dup:,}")
        null_info = df.isna().sum()
        null_cols = null_info[null_info > 0]
        if len(null_cols):
            lines.append("- columns with nulls (top 10):")
            for c, n in null_cols.sort_values(ascending=False).head(10).items():
                lines.append(f"  - {c}: {int(n):,} ({100*n/len(df):.1f}%)")
        lines.append("")
    with open(out_path, "w") as f:
        f.write("\n".join(lines))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default=None, help="SQLAlchemy URL (default reads env DATABASE_URL)")
    args = ap.parse_args()

    engine = get_engine(args.db)
    os.makedirs(DATA_DIR, exist_ok=True)
    os.makedirs(os.path.join(DATA_DIR, "analytical"), exist_ok=True)

    catalog = extract_task_catalog(engine)
    assignments = extract_assignments(engine)
    submissions = extract_submissions(engine)
    reviews = extract_reviews(engine)
    users = extract_users(engine)
    settings = extract_settings(engine)

    out_dir = os.path.join(DATA_DIR, "analytical")
    catalog.to_csv(os.path.join(out_dir, "task_catalog.csv"), index=False)
    assignments.to_csv(os.path.join(out_dir, "assignment_level.csv"), index=False)
    submissions.to_csv(os.path.join(out_dir, "submission_level.csv"), index=False)
    reviews.to_csv(os.path.join(out_dir, "review_level.csv"), index=False)
    users.to_csv(os.path.join(out_dir, "user_profile.csv"), index=False)
    settings["language"].to_csv(os.path.join(out_dir, "dim_language.csv"), index=False)
    settings["dialect"].to_csv(os.path.join(out_dir, "dim_dialect.csv"), index=False)
    settings["region"].to_csv(os.path.join(out_dir, "dim_region.csv"), index=False)

    tables = {
        "task_catalog": catalog,
        "assignment_level": assignments,
        "submission_level": submissions,
        "review_level": reviews,
    }
    os.makedirs(REPORTS_DIR, exist_ok=True)
    log_path = os.path.join(REPORTS_DIR, "cleaning_log.md")
    write_cleaning_log(tables, log_path)

    base = build_baselines(engine)
    base.to_csv(os.path.join(REPORTS_DIR, "baseline_metrics.csv"), index=False)
    with open(os.path.join(REPORTS_DIR, "baseline_metrics.md"), "w") as f:
        f.write("# Baseline metrics (fixed allocation)\n\n")
        f.write(base.to_markdown(index=False))

    print("wrote analytical datasets ->", out_dir)
    for n, df in tables.items():
        print(f"  {n}: {len(df):,}")


if __name__ == "__main__":
    main()