"""Strava segments on a ride: which segments, their efforts, and each effort's points."""

from __future__ import annotations

import pandas as pd


def segments_table(efforts: pd.DataFrame) -> pd.DataFrame:
    """One row per segment on the ride, in the order they are first reached.

    Columns: ``segment_id, segment, distance_km, avg_grade, efforts, best_s, first_index``.
    """
    cols = ["segment_id", "segment", "distance_km", "avg_grade", "efforts", "best_s", "first_index"]
    if efforts.empty:
        return pd.DataFrame(columns=cols)
    g = efforts.groupby("segment_id", sort=False)
    out = pd.DataFrame(
        {
            "segment": g["segment"].first(),
            "distance_km": g["distance_km"].first(),
            "avg_grade": g["avg_grade"].first(),
            "efforts": g.size(),
            "best_s": g["duration_s"].min(),
            "first_index": g["start_index"].min(),
        }
    ).reset_index()
    return out.sort_values("first_index", ignore_index=True)[cols]


def cut_effort(points: pd.DataFrame, start_index: int, end_index: int) -> pd.DataFrame:
    """The ride's points for one effort, with distance and time counted from its start.

    Adds ``seg_distance_m`` and ``seg_elapsed_s`` (both 0 at the first point) and
    keeps the ride's own columns.
    """
    start, end = int(start_index), int(end_index)
    if not 0 <= start <= end < len(points):
        raise IndexError(f"Effort indices {start}..{end} are outside the ride (0..{len(points) - 1}).")
    seg = points.iloc[start : end + 1].copy()
    seg.insert(0, "seg_distance_m", seg["distance_m"] - seg["distance_m"].iloc[0])
    seg.insert(1, "seg_elapsed_s", seg["elapsed_s"] - seg["elapsed_s"].iloc[0])
    return seg


def segment_efforts(efforts: pd.DataFrame, segment_id: int, points: pd.DataFrame) -> pd.DataFrame:
    """This ride's efforts on one segment, one row per effort, in ride order.

    Columns: ``effort, duration_s, avg_speed_kmh, start_km, start_ride_s, pr_rank,
    start_index, end_index``. ``start_km`` and ``start_ride_s`` say where in the
    ride the effort began.
    """
    e = efforts[efforts["segment_id"] == segment_id].sort_values("start_index")
    start_idx = e["start_index"].astype(int).to_numpy()
    return pd.DataFrame(
        {
            "effort": range(1, len(e) + 1),
            "duration_s": e["duration_s"].to_numpy(),
            "avg_speed_kmh": e["avg_speed_kmh"].to_numpy(),
            "start_km": points["distance_m"].to_numpy()[start_idx] / 1000,
            "start_ride_s": points["elapsed_s"].to_numpy()[start_idx],
            "pr_rank": e["pr_rank"].to_numpy(),
            "start_index": start_idx,
            "end_index": e["end_index"].astype(int).to_numpy(),
        }
    )


def format_duration(seconds: float) -> str:
    """``m:ss`` under an hour, ``h:mm:ss`` from an hour."""
    s = int(round(seconds))
    h, rest = divmod(s, 3600)
    m, s = divmod(rest, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"
