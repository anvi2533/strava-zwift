"""Strava segments on a ride: which segments, their efforts, and each effort's points."""

from __future__ import annotations

import numpy as np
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


def resample_effort(seg: pd.DataFrame, length_m: float, step_m: float = 10) -> pd.Series:
    """Elapsed time at every ``step_m`` metres along a segment, from :func:`cut_effort`.

    The effort's recorded distance is stretched to ``length_m`` (the segment's
    official length), so efforts recorded a few metres shorter or longer still
    start and finish at the same points. Time between samples is interpolated.
    Returns a Series of seconds indexed by ``distance_m`` (0, 10, ..., length_m).
    """
    d = np.maximum.accumulate(seg["seg_distance_m"].to_numpy(dtype=float))
    t = seg["seg_elapsed_s"].to_numpy(dtype=float)
    d, first = np.unique(d, return_index=True)  # when stopped, keep the first time at each distance
    t = t[first]
    if len(d) < 2 or d[-1] <= 0:
        raise ValueError("Effort has no distance to resample.")
    d = d * (length_m / d[-1])
    grid = np.append(np.arange(0, length_m, step_m), length_m)
    return pd.Series(np.interp(grid, d, t), index=pd.Index(grid, name="distance_m"), name="elapsed_s")


def effort_curves(
    efforts: pd.DataFrame, segment_id: int, points: pd.DataFrame, step_m: float = 10
) -> pd.DataFrame:
    """Every effort on one segment, resampled by distance.

    One column per effort (``Effort 1``, ``Effort 2``, ... in ride order), elapsed
    seconds indexed by distance along the segment.
    """
    e = efforts[efforts["segment_id"] == segment_id].sort_values("start_index")
    if e.empty:
        raise KeyError(f"No efforts on segment {segment_id}.")
    length_m = float(e["segment_distance_km"].iloc[0]) * 1000
    curves = {
        f"Effort {i}": resample_effort(cut_effort(points, row.start_index, row.end_index), length_m, step_m)
        for i, row in enumerate(e.itertuples(), start=1)
    }
    return pd.DataFrame(curves)


def average_curve(curves: pd.DataFrame) -> pd.Series:
    """The mean elapsed time at each distance across efforts."""
    return curves.mean(axis=1).rename("Average")


def format_duration(seconds: float) -> str:
    """``m:ss`` under an hour, ``h:mm:ss`` from an hour."""
    s = int(round(seconds))
    h, rest = divmod(s, 3600)
    m, s = divmod(rest, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"
