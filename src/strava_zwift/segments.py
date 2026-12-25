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


def hr_summary(efforts: pd.DataFrame, average: bool) -> pd.DataFrame:
    """Heart rate at the start and end of efforts, following the chart's mode.

    ``efforts`` comes from :func:`segment_efforts`. With ``average`` one row
    ("Average") holds the mean start and end HR across the efforts; otherwise
    there is one row per effort ("Effort 1", ...). Columns: ``name, hr_start,
    hr_end, hr_rise``. Missing readings are skipped in the mean.
    """
    if average:
        out = pd.DataFrame(
            {"name": ["Average"], "hr_start": [efforts["hr_start"].mean()], "hr_end": [efforts["hr_end"].mean()]}
        )
    else:
        out = pd.DataFrame(
            {
                "name": [f"Effort {n}" for n in efforts["effort"]],
                "hr_start": efforts["hr_start"].to_numpy(dtype=float),
                "hr_end": efforts["hr_end"].to_numpy(dtype=float),
            }
        )
    out["hr_rise"] = out["hr_end"] - out["hr_start"]
    return out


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


def find_effort(efforts: pd.DataFrame, segment_id: int, duration_s: float):
    """The effort on ``segment_id`` whose time is closest to ``duration_s`` (a row tuple)."""
    e = efforts[efforts["segment_id"] == segment_id]
    if e.empty:
        raise KeyError(f"No efforts on segment {segment_id}.")
    return next(e.iloc[[(e["duration_s"] - duration_s).abs().argmin()]].itertuples())


def time_gap(curves: pd.DataFrame | pd.Series, reference: pd.Series) -> pd.DataFrame:
    """Seconds behind the reference at each distance (negative: ahead).

    ``curves`` and ``reference`` come from :func:`resample_effort` on the same
    segment, so they share the distance index.
    """
    if isinstance(curves, pd.Series):
        curves = curves.to_frame()
    if not curves.index.equals(reference.index):
        raise ValueError("Curves and reference are on different distance grids.")
    return curves.sub(reference, axis=0)


def worst_stretches(gap: pd.Series, n: int = 3, window_m: float | None = None) -> pd.DataFrame:
    """The ``n`` stretches where the most time is lost against the reference.

    The segment is cut into equal windows (by default 1/20 of its length,
    rounded up to 10 m, at least 20 m). The ``2 * n`` windows where most time
    is lost are taken, neighbouring ones are joined into one stretch (so one
    long bad stretch isn't reported as several), and the ``n`` stretches with
    the most time lost are returned, worst first. Only windows where time is
    lost count. Columns: ``start_m, end_m, lost_s``.
    """
    length = float(gap.index[-1])
    if window_m is None:
        window_m = max(20.0, np.ceil(length / 20 / 10) * 10)
    edges = np.append(np.arange(0, length, window_m), length)
    edges = edges[np.append(np.diff(edges) > window_m / 4, True)]  # fold a tiny last window into the one before
    at_edges = np.interp(edges, gap.index.to_numpy(dtype=float), gap.to_numpy(dtype=float))
    lost = np.diff(at_edges)

    worst = sorted(np.flatnonzero(lost > 0), key=lambda i: -lost[i])[: 2 * n]
    joined: list[list[int]] = []  # [first window, last window]
    for w in sorted(worst):
        if joined and w == joined[-1][1] + 1:
            joined[-1][1] = w
        else:
            joined.append([w, w])
    out = pd.DataFrame(
        {
            "start_m": [edges[a] for a, _ in joined],
            "end_m": [edges[b + 1] for _, b in joined],
            "lost_s": [lost[a : b + 1].sum() for a, b in joined],
        }
    )
    return out.sort_values("lost_s", ascending=False, ignore_index=True).head(n)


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
