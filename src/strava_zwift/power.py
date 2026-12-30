"""Power on segment efforts, compared across rides.

Every number comes from the streams already downloaded with each ride (no API
calls): power, speed and elapsed time, one sample per second in Zwift.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from strava_zwift.segments import cut_effort

POWER_COLUMNS = ["avg_w", "pre_w"]  # power columns besides the parts that can also be shown as W/kg


def _profile(seg: pd.DataFrame, length_m: float, step_m: float) -> tuple[np.ndarray, np.ndarray] | None:
    """Elevation every ``step_m`` along the segment (distance stretched to ``length_m``), None without elevation."""
    d = np.maximum.accumulate(seg["seg_distance_m"].to_numpy(dtype=float))
    ele = seg["ele"].to_numpy(dtype=float)
    d, first = np.unique(d, return_index=True)
    ele = ele[first]
    ok = ~np.isnan(ele)
    if ok.sum() < 2 or d[-1] <= 0:
        return None
    grid = np.append(np.arange(0, length_m, step_m), length_m)
    return grid, np.interp(grid, d[ok] * (length_m / d[-1]), ele[ok])


def elevation_profile(seg: pd.DataFrame, length_m: float, step_m: float = 10, smooth_m: float = 50) -> pd.DataFrame:
    """The segment's elevation and smoothed grade every ``step_m`` along it.

    ``seg`` is one effort from :func:`~strava_zwift.segments.cut_effort`; its
    distance is stretched to ``length_m``. Columns ``ele`` (m) and ``grade``
    (%, averaged over ``smooth_m``), indexed by ``distance_m``. Empty when the
    effort has no elevation.
    """
    profile = _profile(seg, length_m, step_m)
    if profile is None:
        return pd.DataFrame(columns=["ele", "grade"], index=pd.Index([], name="distance_m"))
    grid, ele = profile
    k = max(1, int(round(smooth_m / step_m)))
    grade = pd.Series(np.gradient(ele, grid) * 100).rolling(k, center=True, min_periods=1).mean().to_numpy()
    return pd.DataFrame({"ele": ele, "grade": grade}, index=pd.Index(grid, name="distance_m"))


def part_kind(name: str) -> str | None:
    """The terrain kind in a part name from :func:`terrain_parts` (``"2 · Steep ..."`` → ``"Steep"``), else None."""
    words = name.split(" ")
    return words[2] if len(words) > 2 and words[1] == "·" and words[2] in TERRAIN_KINDS else None


TERRAIN_KINDS = ("Flat", "Uphill", "Steep", "Downhill", "Whole")


def terrain_kind(grade: float) -> str:
    """Flat (under ±2 %), Uphill (2–6 %), Steep (6 % or more) or Downhill (−2 % or less)."""
    if grade >= 6:
        return "Steep"
    if grade >= 2:
        return "Uphill"
    if grade <= -2:
        return "Downhill"
    return "Flat"


def _even_grade_split(grade: np.ndarray, k: int, min_len: int) -> tuple[float, list[int]]:
    """The best split of ``grade`` into ``k`` stretches, each of nearly even grade.

    Minimises the squared difference between each sample and its stretch's
    mean (dynamic programming). Stretches are at least ``min_len`` samples.
    Returns the error and the first sample of each stretch (inf, [] if impossible).
    """
    n = len(grade)
    c1, c2 = np.r_[0, np.cumsum(grade)], np.r_[0, np.cumsum(grade**2)]

    def cost(i: int, j: int) -> float:  # stretch grade[i:j]
        m = j - i
        return np.inf if m < min_len else c2[j] - c2[i] - (c1[j] - c1[i]) ** 2 / m

    best = {(1, j): (cost(0, j), [0]) for j in range(1, n + 1)}
    for m in range(2, k + 1):
        for j in range(m, n + 1):
            best[(m, j)] = min(
                ((best[(m - 1, i)][0] + cost(i, j), best[(m - 1, i)][1] + [i]) for i in range(m - 1, j)),
                key=lambda t: t[0],
            )
    err, starts = best[(k, n)]
    return (err, starts) if np.isfinite(err) else (np.inf, [])


def _span(a: float, b: float, length_m: float) -> str:
    """``440–590 m``, or ``1.3–2.3 km`` on segments of 2 km or more."""
    return f"{a / 1000:.1f}–{b / 1000:.1f} km" if length_m >= 2000 else f"{a:.0f}–{b:.0f} m"


def terrain_parts(
    seg: pd.DataFrame,
    length_m: float,
    max_parts: int = 4,
    min_share: float = 0.12,
    tolerance: float = 1.0,
    smooth_m: float = 50,
) -> dict[str, tuple[float, float]]:
    """Split a segment into at most ``max_parts`` stretches of even grade, from its own profile.

    ``seg`` is one effort from :func:`~strava_zwift.segments.cut_effort`. The
    smoothed grade is cut where it changes most, so each part's grade is as
    even as possible. Parts are added while the current ones still hide grade
    changes of more than ``tolerance`` % (RMS), and each is at least
    ``min_share`` of the segment. Each part is then labelled by its average
    grade (see :func:`terrain_kind`) and neighbours with the same label are
    joined. Returns ``{"1 · Uphill 0–440 m (+2.3%)": (0, 440), ...}`` in
    segment order; a segment without elevation is one "Whole segment" part.
    """
    step_m = max(10.0, length_m / 150)  # at most ~150 steps, so the split stays fast on long segments
    prof = elevation_profile(seg, length_m, step_m, smooth_m)
    if prof.empty:
        return {f"1 · Whole segment {_span(0, length_m, length_m)}": (0.0, length_m)}
    grid, ele, grade = prof.index.to_numpy(dtype=float), prof["ele"].to_numpy(), prof["grade"].to_numpy()

    n = len(grade)
    min_len = max(2, int(min_share * n))
    starts = [0]
    for k in range(2, max_parts + 1):
        if np.sqrt(_even_grade_split(grade, k - 1, min_len)[0] / n) <= tolerance:
            break  # the parts so far already follow the grade closely
        err, s = _even_grade_split(grade, k, min_len)
        if np.isfinite(err):
            starts = s

    # Edges in metres; the last part runs to the finish.
    edges = [float(grid[i]) for i in starts] + [float(length_m)]
    ele_at = lambda m: float(np.interp(m, grid, ele))  # noqa: E731
    spans = [(a, b, terrain_kind((ele_at(b) - ele_at(a)) / (b - a) * 100)) for a, b in zip(edges[:-1], edges[1:])]
    joined: list[list] = []
    for a, b, kind in spans:
        if joined and joined[-1][2] == kind:
            joined[-1][1] = b
        else:
            joined.append([a, b, kind])
    out = {}
    for i, (a, b, kind) in enumerate(joined, start=1):
        g = (ele_at(b) - ele_at(a)) / (b - a) * 100
        out[f"{i} · {kind} {_span(a, b, length_m)} ({g:+.1f}%)"] = (a, b)
    return out


def _mean(values: np.ndarray) -> float:
    values = values[~np.isnan(values)]
    return float(values.mean()) if len(values) else np.nan


def effort_power(
    points: pd.DataFrame,
    start_index: int,
    end_index: int,
    length_m: float,
    parts: dict[str, tuple[float, float] | None],
    lead_s: float = 30,
) -> dict[str, float]:
    """Power figures for one effort.

    Keys: ``duration_s``, ``avg_w`` (mean power over the effort), ``entry_kmh``
    (speed at the start line), ``pre_w`` (mean power in the ``lead_s`` seconds
    before the line) and one key per part in ``parts`` (mean power in that
    stretch, NaN when the part isn't on the segment). Means are over the
    samples, which is per second in Zwift.
    """
    seg = cut_effort(points, start_index, end_index)
    power = seg["power"].to_numpy(dtype=float)
    d = seg["seg_distance_m"].to_numpy(dtype=float)
    if d[-1] > 0:
        d = d * (length_m / d[-1])  # the same stretch to official length as the time curves

    t0 = float(points["elapsed_s"].iloc[int(start_index)])
    elapsed = points["elapsed_s"].to_numpy(dtype=float)
    before = (elapsed >= t0 - lead_s) & (elapsed < t0)

    out = {
        "duration_s": float(seg["seg_elapsed_s"].iloc[-1]),
        "avg_w": _mean(power),
        "entry_kmh": float(points["speed_kmh"].iloc[int(start_index)]),
        "pre_w": _mean(points["power"].to_numpy(dtype=float)[before]),
    }
    for name, span in parts.items():
        if span is None:
            out[name] = np.nan
            continue
        a, b = span
        out[name] = _mean(power[(d >= a) & (d <= b)])
    return out


def rides_power_table(rides, segment_id: int, parts: dict[str, tuple[float, float] | None]) -> pd.DataFrame:
    """One row per effort on a segment across rides, oldest ride first.

    ``rides`` are :class:`~strava_zwift.strava_api.Ride` objects. Columns:
    ``activity_id, ride_start, effort, rest_s`` (seconds since the previous
    effort on the same ride ended, NaN for the first) and the keys of
    :func:`effort_power`.
    """
    rows = []
    for ride in rides:
        e = ride.efforts
        if e.empty:
            continue
        e = e[e["segment_id"] == segment_id].sort_values("start_index")
        if e.empty:
            continue
        length_m = float(e["segment_distance_km"].iloc[0]) * 1000
        elapsed = ride.points["elapsed_s"].to_numpy(dtype=float)
        prev_end = None
        for n, row in enumerate(e.itertuples(), start=1):
            start, end = int(row.start_index), int(row.end_index)
            rows.append(
                {
                    "activity_id": int(ride.id), "ride_start": ride.start_time, "effort": n,
                    "rest_s": elapsed[start] - elapsed[prev_end] if prev_end is not None else np.nan,
                    **effort_power(ride.points, start, end, length_m, parts),
                }
            )  # fmt: skip
            prev_end = end
    cols = ["activity_id", "ride_start", "effort", "rest_s", "duration_s", "avg_w", "entry_kmh", "pre_w", *parts]
    out = pd.DataFrame(rows, columns=cols)
    return out.sort_values(["ride_start", "effort"], ignore_index=True)


def ride_fade(table: pd.DataFrame) -> pd.DataFrame:
    """Per ride, how much the first effort's power and time fade by the last effort.

    ``table`` comes from :func:`rides_power_table`. Columns: ``activity_id,
    ride_start, efforts, fade_pct`` (last effort's power against the first's,
    in %, negative means less power), ``fade_s`` (seconds slower) and
    ``mean_rest_s``. Rides with one effort have NaN fades.
    """
    rows = []
    for activity_id, g in table.groupby("activity_id", sort=False):
        first, last = g.iloc[0], g.iloc[-1]
        many = len(g) > 1
        rows.append(
            {
                "activity_id": activity_id, "ride_start": first["ride_start"], "efforts": len(g),
                "fade_pct": (last["avg_w"] / first["avg_w"] - 1) * 100 if many else np.nan,
                "fade_s": last["duration_s"] - first["duration_s"] if many else np.nan,
                "mean_rest_s": g["rest_s"].mean(),
            }
        )  # fmt: skip
    return pd.DataFrame(rows, columns=["activity_id", "ride_start", "efforts", "fade_pct", "fade_s", "mean_rest_s"])


def per_kg(table: pd.DataFrame, weight_kg: float, parts=()) -> pd.DataFrame:
    """The table with its power columns (average, lead-in and ``parts``) divided by the rider's weight (W/kg)."""
    out = table.copy()
    cols = [c for c in [*POWER_COLUMNS, *parts] if c in out]
    out[cols] = out[cols] / weight_kg
    return out


def ride_means(table: pd.DataFrame) -> pd.DataFrame:
    """Each ride's efforts averaged into one row, oldest ride first.

    ``table`` comes from :func:`rides_power_table`. Every figure is the mean
    over the ride's efforts; ``rest_s`` is the mean rest between them (NaN for
    a single effort) and ``effort`` becomes ``efforts``, the number averaged.
    """
    value_cols = [c for c in table.columns if c not in ("activity_id", "ride_start", "effort")]
    g = table.groupby("activity_id", sort=False)
    out = g[value_cols].mean()
    out.insert(0, "ride_start", g["ride_start"].first())
    out.insert(1, "efforts", g.size())
    return out.reset_index().sort_values("ride_start", ignore_index=True)


# Ride streams shown around a part, with their labels.
FOCUS_METRICS = {"speed_kmh": "Speed (km/h)", "power": "Power (W)", "cad": "Cadence (rpm)", "hr": "Heart rate (bpm)"}
PHASES = ("Before", "During", "After")


def focus_margin(start_m: float, end_m: float) -> float:
    """How far before and after a part to look: half its length, at least 100 m."""
    return max(100.0, 0.5 * (end_m - start_m))


def _segment_distance(points: pd.DataFrame, start_index: int, end_index: int, length_m: float) -> np.ndarray:
    """Every ride point's distance from the effort's start line, stretched like the effort to ``length_m``.

    Negative before the line and beyond ``length_m`` after the finish.
    """
    d = points["distance_m"].to_numpy(dtype=float)
    d0, recorded = d[int(start_index)], d[int(end_index)] - d[int(start_index)]
    return (d - d0) * (length_m / recorded if recorded > 0 else 1.0)


def _focus_streams(points: pd.DataFrame, smooth_s: int = 5) -> dict[str, np.ndarray]:
    """The streams to show: power and cadence smoothed over ``smooth_s`` seconds; HR of 0 (dropouts) missing."""
    out = {}
    for col in FOCUS_METRICS:
        v = points[col].astype(float) if col in points else pd.Series(np.nan, index=points.index)
        if col in ("power", "cad"):
            v = v.rolling(smooth_s, center=True, min_periods=1).mean()
        if col == "hr":
            v = v.where(v > 0)
        out[col] = v.to_numpy(dtype=float)
    return out


def part_focus(
    points: pd.DataFrame,
    efforts: pd.DataFrame,
    length_m: float,
    start_m: float,
    end_m: float,
    margin_m: float | None = None,
    step_m: float = 10,
) -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
    """Speed, power, cadence and heart rate before, during and after one part, for each effort.

    ``efforts`` are one ride's efforts on the segment (``start_index``,
    ``end_index``), in ride order, named ``Effort 1``, ``Effort 2``, ... The
    part runs from ``start_m`` to ``end_m`` along the segment; before and after
    are the ``margin_m`` (default :func:`focus_margin`) either side, which may
    reach outside the segment. Returns:

    - ``curves``: per metric, a frame indexed by distance along the segment
      (every ``step_m``, from ``start_m - margin_m`` to ``end_m + margin_m``),
      one column per effort; power and cadence are smoothed over 5 s. NaN where
      the ride has no data.
    - ``means``: one row per effort, columns ``(metric, phase)``: the mean of
      the raw samples (one per second, so a time average) in each phase.
    """
    margin_m = focus_margin(start_m, end_m) if margin_m is None else margin_m
    lo, hi = start_m - margin_m, end_m + margin_m
    grid = np.append(np.arange(lo, hi, step_m), hi)
    curves = {m: {} for m in FOCUS_METRICS}
    rows = {}
    smooth = _focus_streams(points)
    raw = {m: (points[m].astype(float).where(points[m] > 0) if m == "hr" else points[m].astype(float)).to_numpy()
           if m in points else np.full(len(points), np.nan) for m in FOCUS_METRICS}  # fmt: skip
    for n, row in enumerate(efforts.sort_values("start_index").itertuples(), start=1):
        name = f"Effort {n}"
        rel = _segment_distance(points, row.start_index, row.end_index, length_m)
        rel_u, first = np.unique(np.maximum.accumulate(rel), return_index=True)  # when stopped, keep the first sample
        phases = {"Before": (rel >= lo) & (rel < start_m), "During": (rel >= start_m) & (rel <= end_m),
                  "After": (rel > end_m) & (rel <= hi)}  # fmt: skip
        means = {}
        for m in FOCUS_METRICS:
            v = smooth[m][first]
            ok = ~np.isnan(v)
            curves[m][name] = (
                np.interp(grid, rel_u[ok], v[ok], left=np.nan, right=np.nan) if ok.sum() >= 2 else np.full(len(grid), np.nan)
            )
            for phase, mask in phases.items():
                means[(m, phase)] = _mean(raw[m][mask])
        rows[name] = means
    index = pd.Index(grid, name="distance_m")
    frames = {m: pd.DataFrame(c, index=index) for m, c in curves.items()}
    table = pd.DataFrame.from_dict(rows, orient="index")
    table.columns = pd.MultiIndex.from_tuples(table.columns, names=["metric", "phase"])
    return frames, table


def average_focus(curves: dict[str, pd.DataFrame], means: pd.DataFrame) -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
    """:func:`part_focus` for the ride as a whole: every effort averaged into one "Ride average"."""
    avg_curves = {m: c.mean(axis=1).to_frame("Ride average") for m, c in curves.items()}
    avg_means = means.mean().to_frame("Ride average").T
    avg_means.columns = means.columns
    return avg_curves, avg_means
