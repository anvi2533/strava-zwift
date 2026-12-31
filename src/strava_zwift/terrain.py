"""A segment's elevation profile and its split into terrain parts of even grade."""

from __future__ import annotations

import numpy as np
import pandas as pd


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
