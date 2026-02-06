# app/utils.py
"""Utility functions."""

from typing import List, Dict, Any
import pandas as pd

from .data_loader import cache


def remove_consecutive_dups(items: List[int]) -> List[int]:
    """Remove consecutive duplicate items from a list."""
    out = []
    prev = None
    for x in items:
        if prev is None or x != prev:
            out.append(x)
        prev = x
    return out


def history_for_user_course(user_id: int, course: str) -> List[int]:
    """Get user interaction history for a specific course, removing consecutive duplicates."""
    assert cache.interactions is not None
    df = cache.interactions
    part = df[(df["user_id"] == user_id) & (df["course_session_id"] == course)].sort_values("timestamp")
    items = part["item_id"].astype(int).tolist()
    return remove_consecutive_dups(items)


def meta_for(course: str, item_id: int) -> Dict[str, Any]:
    """Get metadata (activity type, week) for an item in a course."""
    m = cache.meta_by_course.get(course)
    if m is None or item_id not in m.index:
        return {"activity_type": "unknown", "week": "N/A"}

    row = m.loc[item_id]
    at = str(row["activity_type"]) if "activity_type" in row else "unknown"

    wf = row.get("week_from", None)
    wt = row.get("week_to", None)

    def _safe_int(x):
        try:
            if pd.isna(x):
                return None
            return int(x)
        except Exception:
            return None

    wf_i = _safe_int(wf)
    wt_i = _safe_int(wt)

    if wf_i is None or wt_i is None:
        wk = "N/A"
    else:
        wk = f"Week {wf_i}–{wt_i}"

    return {"activity_type": at, "week": wk}
