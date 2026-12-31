import numpy as np
import pandas as pd
import pytest

from strava_zwift.charts import KIND_COLORS, analysis_figure, parts_profile_figure
from strava_zwift.terrain import elevation_profile, part_kind, terrain_kind, terrain_parts




def elevation(length_m, grades):
    """A segment's points (10 m apart) whose grade is ``grades[i]`` % on stretch i: [(end_m, grade), ...]."""
    d = np.arange(0, length_m + 10, 10, dtype=float)
    g = np.zeros_like(d)
    start = 0
    for end, grade in grades:
        g[(d > start) & (d <= end)] = grade
        start = end
    ele = np.cumsum(g * 10 / 100)
    return pd.DataFrame({"seg_distance_m": d, "seg_elapsed_s": np.arange(len(d), dtype=float), "ele": ele})


def kinds(parts):
    return [name.split(" ")[2] for name in parts]


@pytest.mark.parametrize("grade, kind", [(0, "Flat"), (1.9, "Flat"), (3, "Uphill"), (7, "Steep"), (-3, "Downhill")])
def test_terrain_kind(grade, kind):
    assert terrain_kind(grade) == kind


def test_terrain_split_finds_flat_climb_flat():
    parts = terrain_parts(elevation(1000, [(400, 0), (600, 8), (1000, 0)]), 1000)
    assert kinds(parts) == ["Flat", "Steep", "Flat"]
    (a1, b1), (a2, b2), (a3, b3) = parts.values()
    assert a1 == 0 and b3 == 1000
    assert b1 == a2 == pytest.approx(400, abs=40) and b2 == a3 == pytest.approx(600, abs=40)


def test_flat_segment_is_one_part():
    parts = terrain_parts(elevation(500, [(500, 0.5)]), 500)
    assert list(parts) == ["1 · Flat 0–500 m (+0.5%)"]


def test_terrain_split_has_at_most_four_parts():
    zigzag = [(100 * (i + 1), 6 if i % 2 else -6) for i in range(12)]
    parts = terrain_parts(elevation(1200, zigzag), 1200)
    assert 1 <= len(parts) <= 4
    edges = [e for span in parts.values() for e in span]
    assert edges[0] == 0 and edges[-1] == 1200 and edges == sorted(edges)


def test_neighbouring_parts_of_the_same_kind_are_joined():
    # 2 % and 5 % are both "Uphill", so the split between them disappears.
    parts = terrain_parts(elevation(1000, [(500, 2.5), (1000, 5.5)]), 1000)
    assert kinds(parts) == ["Uphill"]


def test_long_segment_labels_use_km():
    parts = terrain_parts(elevation(5000, [(2500, 0), (5000, 4)]), 5000)
    assert kinds(parts) == ["Flat", "Uphill"]
    assert list(parts)[1].startswith("2 · Uphill 2.5–5.0 km")


def test_segment_without_elevation_is_one_part():
    seg = elevation(500, [(500, 0)]).assign(ele=np.nan)
    assert list(terrain_parts(seg, 500).values()) == [(0.0, 500)]



def test_elevation_profile_every_10_m():
    prof = elevation_profile(elevation(1000, [(500, 0), (1000, 4)]), 1000)
    assert prof.index[0] == 0 and prof.index[-1] == 1000 and np.allclose(np.diff(prof.index), 10)
    assert prof["ele"].iloc[-1] == pytest.approx(20)
    assert prof["grade"].loc[200] == pytest.approx(0) and prof["grade"].loc[800] == pytest.approx(4)


def test_elevation_profile_without_elevation_is_empty():
    assert elevation_profile(elevation(500, [(500, 0)]).assign(ele=np.nan), 500).empty


@pytest.mark.parametrize("name, kind", [("2 · Steep 440–590 m (+6.6%)", "Steep"), ("Flat", None),
                                        ("1 · Whole segment 0–500 m", "Whole")])  # fmt: skip
def test_part_kind(name, kind):
    assert part_kind(name) == kind


def test_profile_figure_shades_each_part_in_its_terrain_colour():
    seg = elevation(1000, [(400, 0), (600, 8), (1000, 0)])
    parts = terrain_parts(seg, 1000)
    fig = parts_profile_figure(elevation_profile(seg, 1000), parts)
    filled = [tr for tr in fig.data if tr.fill == "tonexty"]
    assert [tr.name for tr in filled] == list(parts)
    assert [tr.line.color for tr in filled] == [KIND_COLORS[k] for k in kinds(parts)]
    assert [a.text for a in fig.layout.annotations] == ["1 · Flat", "2 · Steep", "3 · Flat"]



def test_profile_figure_without_a_split_shades_nothing():
    seg = elevation(1000, [(400, 0), (600, 8), (1000, 0)])
    fig = parts_profile_figure(elevation_profile(seg, 1000), {})
    assert not [tr for tr in fig.data if tr.fill == "tonexty"]
    assert [tr.name for tr in fig.data] == ["Elevation", "Grade (%)"]


def lines_frame(*names, lo=-300, hi=1300):
    index = pd.Index(np.arange(lo, hi + 10, 10.0), name="distance_m")
    return pd.DataFrame({n: np.full(len(index), 30.0) for n in names}, index=index)


def test_analysis_figure_draws_recent_then_baseline_then_this_ride():
    current = lines_frame("This ride effort 1", "This ride effort 2")
    baseline = lines_frame("PR effort")["PR effort"]
    recent = lines_frame("Dec 27 effort 1", "Dec 27 effort 2")
    fig = analysis_figure(current, baseline, recent, 0, 1000, "Speed (km/h)")
    assert [tr.name for tr in fig.data] == ["Recent rides (2 lines)", "Recent rides (2 lines)", "PR effort",
                                            "This ride effort 1", "This ride effort 2"]  # fmt: skip
    assert [tr.showlegend for tr in fig.data[:2]] == [True, False]  # one legend entry for the recent rides
    assert "Dec 27 effort 2" in fig.data[1].hovertemplate
    assert fig.data[2].line.dash == "dash"
    assert tuple(fig.layout.xaxis.range) == (-300, 1300)
    shade = fig.layout.shapes[0]
    assert (shade.x0, shade.x1) == (0, 1000)


def test_analysis_figure_time_gap_has_a_zero_line_instead_of_the_baseline():
    current = lines_frame("This ride average")
    baseline = lines_frame("PR")["PR"]
    fig = analysis_figure(current, baseline, None, 400, 850, "Time gap (s)", gap=True)
    assert [tr.name for tr in fig.data] == ["This ride average"]
    assert any(s.type == "line" and s.y0 == 0 for s in fig.layout.shapes)
