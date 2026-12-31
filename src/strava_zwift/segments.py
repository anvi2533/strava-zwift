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
    start_index, end_index, hr_start, hr_end``. ``start_km`` and ``start_ride_s``
    say where in the ride the effort began; ``hr_start``/``hr_end`` are the heart
    rate (bpm) when it began and ended (see :func:`hr_at`).
    """
    e = efforts[efforts["segment_id"] == segment_id].sort_values("start_index")
    start_idx = e["start_index"].astype(int).to_numpy()
    end_idx = e["end_index"].astype(int).to_numpy()
    return pd.DataFrame(
        {
            "effort": range(1, len(e) + 1),
            "duration_s": e["duration_s"].to_numpy(),
            "avg_speed_kmh": e["avg_speed_kmh"].to_numpy(),
            "start_km": points["distance_m"].to_numpy()[start_idx] / 1000,
            "start_ride_s": points["elapsed_s"].to_numpy()[start_idx],
            "pr_rank": e["pr_rank"].to_numpy(),
            "start_index": start_idx,
            "end_index": end_idx,
            "hr_start": [hr_at(points, i) for i in start_idx],
            "hr_end": [hr_at(points, i) for i in end_idx],
        }
    )


def hr_at(points: pd.DataFrame, index: int, window: int = 5) -> float:
    """Heart rate (bpm) at a point of the ride, NaN if there is none.

    Readings of 0 or below are sensor dropouts and count as missing; then the
    nearest valid reading within ``window`` points (about seconds) is used.
    """
    if "hr" not in points:
        return np.nan
    hr = points["hr"].to_numpy(dtype=float)
    index = int(index)
    for offset in range(window + 1):
        for i in (index - offset, index + offset):
            if 0 <= i < len(hr) and hr[i] > 0:
                return float(hr[i])
    return np.nan


def find_effort(efforts: pd.DataFrame, segment_id: int, duration_s: float):
    """The effort on ``segment_id`` whose time is closest to ``duration_s`` (a row tuple)."""
    e = efforts[efforts["segment_id"] == segment_id]
    if e.empty:
        raise KeyError(f"No efforts on segment {segment_id}.")
    return next(e.iloc[[(e["duration_s"] - duration_s).abs().argmin()]].itertuples())


def choose_reference(pr, cached: pd.DataFrame) -> dict | None:
    """The default reference effort for a segment.

    ``pr`` is a :class:`~strava_zwift.strava_api.SegmentPR` (or None) and
    ``cached`` the downloaded efforts, fastest first. The Strava PR wins unless a
    downloaded effort is faster (a PR Strava hasn't counted yet) or there is no
    PR. Returns a dict with ``kind`` ("pr" or "best"), ``label``,
    ``activity_id``, ``duration_s``, ``date`` and ``start_index`` (None for the
    PR: its effort is found by time once its ride is loaded); None if there is
    nothing to compare with.
    """
    best = cached.iloc[0] if cached is not None and not cached.empty else None
    if pr is not None and pr.activity_id and (best is None or pr.duration_s <= best.duration_s):
        date = f" · {pr.date:%Y-%m-%d}" if pr.date is not None else ""
        return {
            "kind": "pr", "label": f"All-time PR · {format_duration(pr.duration_s)}{date}",
            "activity_id": int(pr.activity_id), "duration_s": float(pr.duration_s),
            "date": pr.date, "start_index": None,
        }  # fmt: skip
    if best is not None:
        return {
            "kind": "best",
            "label": f"Best downloaded effort · {format_duration(best.duration_s)} · {best.start_time:%Y-%m-%d}",
            "activity_id": int(best.activity_id), "duration_s": float(best.duration_s),
            "date": best.start_time, "start_index": int(best.start_index),
        }  # fmt: skip
    return None


def average_by_ride(cached: pd.DataFrame) -> pd.DataFrame:
    """Each downloaded ride's average time on a segment, best average first.

    ``cached`` comes from :func:`~strava_zwift.strava_api.cached_segment_efforts`.
    Columns: ``activity_id, ride, start_time, laps, mean_s``.
    """
    cols = ["activity_id", "ride", "start_time", "laps", "mean_s"]
    if cached.empty:
        return pd.DataFrame(columns=cols)
    g = cached.groupby("activity_id")
    out = pd.DataFrame(
        {
            "ride": g["ride"].first(),
            "start_time": g["start_time"].min(),
            "laps": g.size(),
            "mean_s": g["duration_s"].mean(),
        }
    ).reset_index()
    return out.sort_values(["mean_s", "start_time"], ignore_index=True)[cols]


def previous_rides(cached: pd.DataFrame, before: pd.Timestamp, n: int = 3) -> pd.DataFrame:
    """The ``n`` most recent downloaded rides on a segment that started before ``before``.

    ``cached`` comes from :func:`~strava_zwift.strava_api.cached_segment_efforts`;
    ``before`` is the start of the ride being viewed. Newest first. Columns:
    ``activity_id, start_time, laps, mean_s, best_s, best_start_index``.
    """
    cols = ["activity_id", "start_time", "laps", "mean_s", "best_s", "best_start_index"]
    if cached.empty:
        return pd.DataFrame(columns=cols)
    rows = []
    for activity_id, e in cached.groupby("activity_id"):
        start = e["start_time"].min()
        if start >= before:
            continue
        best = e.loc[e["duration_s"].idxmin()]
        rows.append(
            {"activity_id": int(activity_id), "start_time": start, "laps": len(e),
             "mean_s": e["duration_s"].mean(), "best_s": best["duration_s"],
             "best_start_index": int(best["start_index"])}
        )  # fmt: skip
    out = pd.DataFrame(rows, columns=cols)
    return out.sort_values("start_time", ascending=False, ignore_index=True).head(n)


def ride_overview(efforts: pd.DataFrame, reference_s: dict) -> pd.DataFrame:
    """Every segment on the ride against its reference, in ride order.

    ``reference_s`` maps segment id to the reference time in seconds (missing or
    None: no reference). "My time" is the mean of the ride's efforts on the
    segment, the same as the M4 average's finish. Columns: ``segment_id,
    segment, efforts, my_s, best_s, reference_s, gap_s, gap_pct``.
    """
    segs = segments_table(efforts)
    if segs.empty:
        return pd.DataFrame(
            columns=["segment_id", "segment", "efforts", "my_s", "best_s", "reference_s", "gap_s", "gap_pct"]
        )
    mean_s = efforts.groupby("segment_id")["duration_s"].mean()
    out = pd.DataFrame(
        {
            "segment_id": segs["segment_id"],
            "segment": segs["segment"],
            "efforts": segs["efforts"],
            "my_s": segs["segment_id"].map(mean_s).astype(float),
            "best_s": segs["best_s"].astype(float),
            "reference_s": segs["segment_id"].map(lambda s: reference_s.get(s)).astype(float),
        }
    )
    out["gap_s"] = out["my_s"] - out["reference_s"]
    out["gap_pct"] = out["gap_s"] / out["reference_s"] * 100
    return out


def format_gap(seconds: float) -> str:
    """Signed gap, e.g. ``+12.3 s`` (behind) or ``-4.0 s`` (ahead)."""
    return f"{seconds:+.1f} s"


def format_duration(seconds: float) -> str:
    """``m:ss`` under an hour, ``h:mm:ss`` from an hour."""
    s = int(round(seconds))
    h, rest = divmod(s, 3600)
    m, s = divmod(rest, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"
