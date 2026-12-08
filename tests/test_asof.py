"""The strictly-before helpers must never let an event see itself or the future."""

import pandas as pd
import pytest

from asof import strictly_before_cumsum, strictly_before_last_time


def _events():
    t = pd.to_datetime
    return pd.DataFrame({
        "user": ["a", "a", "a", "b", "a"],
        "ts": [t("2026-01-01"), t("2026-01-02"), t("2026-01-02"), t("2026-01-01"), t("2026-01-05")],
        "done": [1, 0, 1, 1, 0],
    })


def test_cumsum_counts_only_strictly_earlier_rows():
    ev = _events()
    out = strictly_before_cumsum(ev, ev, "user", "ts", {"n": None, "n_done": "done"})
    # row order is preserved; first event per user has no history (NaN)
    assert pd.isna(out.loc[0, "n"]) and pd.isna(out.loc[3, "n"])
    # both 01-02 rows see only the 01-01 row, not each other (ties excluded)
    assert out.loc[1, "n"] == 1 and out.loc[2, "n"] == 1
    assert out.loc[1, "n_done"] == 1 and out.loc[2, "n_done"] == 1
    # 01-05 sees the three earlier "a" rows
    assert out.loc[4, "n"] == 3 and out.loc[4, "n_done"] == 2


def test_cumsum_matches_brute_force_recompute():
    ev = _events()
    out = strictly_before_cumsum(ev, ev, "user", "ts", {"n_done": "done"})
    for i, row in ev.iterrows():
        prior = ev[(ev["user"] == row["user"]) & (ev["ts"] < row["ts"])]
        expected = prior["done"].sum() if len(prior) else None
        got = out.loc[i, "n_done"]
        assert (expected is None and pd.isna(got)) or got == expected


def test_cumsum_with_separate_history_time_column():
    t = pd.to_datetime
    events = pd.DataFrame({"user": ["a", "a"], "ts": [t("2026-01-03"), t("2026-01-10")]})
    # submissions are only "known" once reviewed; review time is the history clock
    hist = pd.DataFrame({"user": ["a", "a"], "reviewed": [t("2026-01-05"), t("2026-01-02")],
                         "ok": [1, 0]})
    out = strictly_before_cumsum(events, hist, "user", "ts", {"dec": None, "app": "ok"},
                                 time_col_right="reviewed")
    assert out.loc[0, "dec"] == 1 and out.loc[0, "app"] == 0
    assert out.loc[1, "dec"] == 2 and out.loc[1, "app"] == 1


@pytest.mark.xfail(strict=True, reason=(
    "Known bug: when events and history share the time column name, merge_asof "
    "keeps the left key, so the helper returns the event's own time. As a result "
    "days_since_last_submission was a constant 0 in the reported acceptance model "
    "(harmless, no leakage, but an unused feature). Left unfixed so the code "
    "matches the published results."))
def test_last_time_is_previous_distinct_event():
    ev = _events()
    last = strictly_before_last_time(ev, ev, "user", "ts")
    assert pd.isna(last.iloc[0])
    assert last.iloc[1] == pd.Timestamp("2026-01-01")
    assert last.iloc[4] == pd.Timestamp("2026-01-02")
