"""Segment analysis: speed, power, heart rate, cadence and time gap from before to after a segment or section."""

from __future__ import annotations

import numpy as np
import pandas as pd

from strava_zwift.segments import average_by_ride

STREAMS = {"speed_kmh": "Speed (km/h)", "power": "Power (W)", "hr": "Heart rate (bpm)", "cad": "Cadence (rpm)"}
METRICS = {**STREAMS, "gap_s": "Time gap (s)"}
MARGIN_M = 300.0


def window(start_m: float, end_m: float, margin_m: float = MARGIN_M) -> tuple[float, float]:
    """The stretch a chart shows: ``margin_m`` before the section to ``margin_m`` after it."""
    return start_m - margin_m, end_m + margin_m


def _segment_distance(points: pd.DataFrame, start_index: int, end_index: int, length_m: float) -> np.ndarray:
    """Every ride point's distance from the effort's start line, stretched like the effort to ``length_m``.

    Negative before the line and beyond ``length_m`` after the finish.
    """
    d = points["distance_m"].to_numpy(dtype=float)
    d0, recorded = d[int(start_index)], d[int(end_index)] - d[int(start_index)]
    return (d - d0) * (length_m / recorded if recorded > 0 else 1.0)


def _streams(points: pd.DataFrame, smooth_s: int = 5) -> dict[str, np.ndarray]:
    """The streams to show: power and cadence smoothed over ``smooth_s`` seconds; HR of 0 (dropouts) missing."""
    out = {}
    for col in [*STREAMS, "elapsed_s"]:
        v = points[col].astype(float) if col in points else pd.Series(np.nan, index=points.index)
        if col in ("power", "cad"):
            v = v.rolling(smooth_s, center=True, min_periods=1).mean()
        if col == "hr":
            v = v.where(v > 0)
        out[col] = v.to_numpy(dtype=float)
    return out


def effort_window(
    points: pd.DataFrame,
    start_index: int,
    end_index: int,
    length_m: float,
    start_m: float,
    end_m: float,
    margin_m: float = MARGIN_M,
    step_m: float = 10,
) -> pd.DataFrame:
    """One effort's streams from ``margin_m`` before a section to ``margin_m`` after it.

    Distance is counted from the effort's own start line (see
    :func:`_segment_distance`), so the section runs from ``start_m`` to
    ``end_m``. Indexed by distance every ``step_m``. Columns: ``speed_kmh,
    power, hr, cad`` and ``time_s``, the elapsed time since ``start_m``
    (negative before it). NaN where the ride has no data, e.g. before it starts.
    """
    lo, hi = window(start_m, end_m, margin_m)
    grid = np.append(np.arange(lo, hi, step_m), hi)
    rel = _segment_distance(points, start_index, end_index, length_m)
    rel_u, first = np.unique(np.maximum.accumulate(rel), return_index=True)  # when stopped, keep the first sample
    streams = _streams(points)
    out = {}
    for col, v in streams.items():
        v = v[first]
        ok = ~np.isnan(v)
        out[col] = np.interp(grid, rel_u[ok], v[ok], left=np.nan, right=np.nan) if ok.sum() >= 2 else np.full(len(grid), np.nan)
    t = streams["elapsed_s"][first]
    t0 = np.interp(start_m, rel_u, t)
    df = pd.DataFrame(out, index=pd.Index(grid, name="distance_m"))
    return df.drop(columns="elapsed_s").assign(time_s=df["elapsed_s"] - t0)


def ride_lines(
    points: pd.DataFrame,
    efforts: pd.DataFrame,
    length_m: float,
    start_m: float,
    end_m: float,
    average: bool,
    label: str,
) -> dict[str, pd.DataFrame]:
    """One ride's lines for a section: per stream (and ``time_s``), a frame with one column per line.

    ``efforts`` are the ride's efforts on the segment (``start_index``,
    ``end_index``). With ``average`` there is one column, ``"<label> average"``
    (or just ``label`` for a single effort): the mean at each step. Otherwise
    one column per effort in ride order: ``"<label> effort 1"``, ...
    """
    rows = efforts.sort_values("start_index")
    frames = [effort_window(points, r.start_index, r.end_index, length_m, start_m, end_m) for r in rows.itertuples()]
    out = {}
    for col in [*STREAMS, "time_s"]:
        df = pd.concat([f[col] for f in frames], axis=1)
        if len(frames) == 1:
            df.columns = [label]
        elif average:
            df = df.mean(axis=1).to_frame(f"{label} average")
        else:
            df.columns = [f"{label} effort {n}" for n in range(1, len(frames) + 1)]
        out[col] = df
    return out


def time_gap(time_s: pd.DataFrame, baseline_s: pd.Series) -> pd.DataFrame:
    """Each line's elapsed time minus the baseline's, step by step (positive: behind). 0 at the section start."""
    return time_s.sub(baseline_s, axis=0)


def section_summary(values: pd.DataFrame, start_m: float, end_m: float, gap: bool = False) -> pd.Series:
    """One number per line for a section: the mean over the section, or for a time gap its value at the end."""
    inside = values.loc[(values.index >= start_m - 1e-9) & (values.index <= end_m + 1e-9)]
    return inside.iloc[-1] if gap else inside.mean()


def best_average_ride(
    cached: pd.DataFrame, after: pd.Timestamp | None = None, before: pd.Timestamp | None = None
) -> pd.Series | None:
    """The downloaded ride with the best average time on a segment, optionally only rides starting in a window.

    ``cached`` comes from :func:`~strava_zwift.strava_api.cached_segment_efforts`.
    Returns a row of :func:`~strava_zwift.segments.average_by_ride`, or None.
    """
    rides = average_by_ride(cached)
    if after is not None:
        rides = rides[rides["start_time"] >= after]
    if before is not None:
        rides = rides[rides["start_time"] < before]
    return None if rides.empty else rides.iloc[0]
