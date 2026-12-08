"""Leakage-safe "strictly before" history features via pandas.merge_asof.

Every history feature for an event at time T is computed only from history
rows with timestamp < T (allow_exact_matches=False), so the event itself and
anything simultaneous or later can never leak into its own features.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def strictly_before_cumsum(events, history, key, time_col, sums, time_col_right=None):
    """merge_asof strictly-before cumulative stats (allow_exact_matches=False).

    Returns a DataFrame with the SAME row order as `events` (original index
    carried through the merge via a _row marker).
    """
    time_col_right = time_col_right or time_col
    src_cols = list(dict.fromkeys(s for s in sums.values() if s is not None))
    h = history[[key, time_col_right] + src_cols].copy()
    h["_n"] = 1.0
    for out, src in sums.items():
        h[out] = 1.0 if src is None else h[src].astype(float)
    h = h.sort_values(time_col_right)
    for out in sums:
        h[out] = h.groupby(key)[out].cumsum()
    ev = events[[key, time_col]].copy()
    ev["_row"] = np.arange(len(ev))
    merged = pd.merge_asof(
        ev.sort_values(time_col),
        h.sort_values(time_col_right),
        left_on=time_col, right_on=time_col_right,
        by=key, allow_exact_matches=False, direction="backward",
    )
    return merged.sort_values("_row").reset_index(drop=True)[[out for out in sums]]


def strictly_before_last_time(events, history, key, time_col, time_col_right=None):
    """Time of the most recent strictly-before event per row (vectorized)."""
    time_col_right = time_col_right or time_col
    h = history[[key, time_col_right]].copy()
    ev = events[[key, time_col]].copy()
    ev["_row"] = np.arange(len(ev))
    merged = pd.merge_asof(
        ev.sort_values(time_col),
        h.sort_values(time_col_right),
        left_on=time_col, right_on=time_col_right,
        by=key, allow_exact_matches=False, direction="backward",
    )
    return merged.sort_values("_row").reset_index(drop=True)[time_col_right]
