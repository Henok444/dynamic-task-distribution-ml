"""Checks that need the private platform extract; skipped when it is absent."""

import pathlib

import pandas as pd
import pytest

CLEAN = pathlib.Path(__file__).resolve().parents[1] / "modeling" / "data" / "clean"
needs_data = pytest.mark.skipif(
    not (CLEAN / "batch_model.csv").exists(),
    reason="private data not available (modeling/data/clean/*.csv is gitignored)")


@needs_data
def test_batch_frame_has_labels_and_no_ongoing_leak():
    df = pd.read_csv(CLEAN / "batch_model.csv")
    lab = df[df["is_ongoing"] == 0]
    assert set(lab["is_completed"].unique()) <= {0, 1}
    assert (lab["is_completed"] + lab["is_abandoned"] == 1).all()


@needs_data
def test_prior_counts_never_exceed_earlier_rows():
    df = pd.read_csv(CLEAN / "batch_model.csv", parse_dates=["batch_created_date"])
    df = df.sort_values("batch_created_date")
    earlier = df.groupby("contributor_id").cumcount()
    assert (df["prior_batches"].fillna(0) <= earlier).all()
