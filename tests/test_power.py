from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from strava_zwift.charts import KIND_COLORS, across_rides_figure, part_focus_figure, parts_profile_figure, ride_labels
from strava_zwift.power import (
    FOCUS_METRICS,
    average_focus,
    effort_power,
    focus_margin,
    part_focus,
    elevation_profile,
    part_kind,
    per_kg,
    ride_fade,
    ride_means,
    rides_power_table,
    terrain_kind,
    terrain_parts,
)


def ride_points(power, n=400, speed_ms=10.0, ele=None):
    """One point per second at a steady speed; ``power`` is a constant or an array."""
    t = np.arange(n, dtype=float)
    return pd.DataFrame(
        {
            "elapsed_s": t,
            "distance_m": t * speed_ms,
            "speed_kmh": np.full(n, speed_ms * 3.6),
            "power": np.broadcast_to(np.asarray(power, dtype=float), (n,)).copy(),
            "ele": np.zeros(n) if ele is None else ele,
        }
    )


def test_effort_power_averages_and_lead_in():
    power = np.r_[np.full(100, 150.0), np.full(300, 300.0)]  # effort starts at second 100
    p = ride_points(power)
    parts = {"1 · Flat": (0, 400), "2 · Steep": None, "3 · Uphill": (700, 1000)}
    out = effort_power(p, 100, 200, 1000, parts)
    assert out["duration_s"] == 100
    assert out["avg_w"] == 300
    assert out["pre_w"] == 150  # the 30 s before the line
    assert out["entry_kmh"] == pytest.approx(36)
    assert out["1 · Flat"] == 300 and out["3 · Uphill"] == 300
    assert np.isnan(out["2 · Steep"])


def test_part_power_uses_only_that_stretch():
    power = np.r_[np.full(170, 200.0), np.full(230, 500.0)]  # last 300 m of a 1 km effort from 100 s
    out = effort_power(ride_points(power), 100, 200, 1000, {"2 · Uphill": (700, 1000)})
    assert out["2 · Uphill"] == 500


def test_power_ignores_missing_samples():
    power = np.full(400, 250.0)
    power[120:130] = np.nan
    out = effort_power(ride_points(power), 100, 200, 1000, {"2 · Uphill": (700, 1000)})
    assert out["avg_w"] == 250


def fake_ride(ride_id, day, starts, power=250.0, segment_id=7):
    p = ride_points(power, n=1000)
    efforts = pd.DataFrame(
        {"segment_id": segment_id, "start_index": starts, "end_index": [s + 100 for s in starts],
         "segment_distance_km": 1.0}
    )  # fmt: skip
    return SimpleNamespace(id=ride_id, start_time=pd.Timestamp(day, tz="UTC"), points=p, efforts=efforts)


PARTS_1K = {"1 · Flat": (0, 400), "2 · Steep": (400, 500), "3 · Flat": (500, 1000)}


def test_table_has_one_row_per_effort_oldest_ride_first():
    rides = [fake_ride(2, "2026-12-20", [100, 400, 700]), fake_ride(1, "2026-12-10", [50])]
    t = rides_power_table(rides, 7, PARTS_1K)
    assert list(t["activity_id"]) == [1, 2, 2, 2]
    assert list(t["effort"]) == [1, 1, 2, 3]
    assert list(t["rest_s"].iloc[2:]) == [200, 200]  # end at 200 → start at 400, end at 500 → start at 700
    assert t["rest_s"].iloc[:2].isna().all()


def test_rides_without_the_segment_are_skipped():
    rides = [fake_ride(1, "2026-12-10", [50]), fake_ride(2, "2026-12-11", [50], segment_id=99)]
    assert list(rides_power_table(rides, 7, PARTS_1K)["activity_id"]) == [1]


def test_fade_compares_last_effort_with_first():
    table = pd.DataFrame(
        {"activity_id": [1, 1, 1, 2], "ride_start": pd.Timestamp("2026-12-01", tz="UTC"), "effort": [1, 2, 3, 1],
         "rest_s": [np.nan, 300, 340, np.nan], "duration_s": [200, 205, 210, 200], "avg_w": [300, 290, 270, 300]}
    )  # fmt: skip
    f = ride_fade(table).set_index("activity_id")
    assert f.loc[1, "fade_pct"] == pytest.approx(-10)
    assert f.loc[1, "fade_s"] == 10
    assert f.loc[1, "mean_rest_s"] == 320
    assert np.isnan(f.loc[2, "fade_pct"])


def test_ride_labels_add_time_only_when_days_repeat():
    starts = pd.Series(pd.to_datetime(["2026-12-01 08:00", "2026-12-01 18:00", "2026-12-02 08:00"]))
    assert ride_labels(starts) == ["2026-12-01 08:00", "2026-12-01 18:00", "2026-12-02"]


def test_across_rides_figure_has_a_line_per_effort_in_each_panel():
    rides = [fake_ride(1, "2026-12-10", [100, 400, 700]), fake_ride(2, "2026-12-20", [100, 400, 700])]
    t = rides_power_table(rides, 7, PARTS_1K)
    fig = across_rides_figure(t, ride_fade(t), current_id=2, parts=list(PARTS_1K))
    lines = [tr for tr in fig.data if tr.type == "scatter"]
    assert len(lines) == 6 * 3 + 2  # 6 power/speed panels × 3 efforts, plus rest before efforts 2 and 3
    assert sum(tr.type == "bar" for tr in fig.data) == 2


def test_ride_means_average_each_rides_efforts():
    table = pd.DataFrame(
        {"activity_id": [2, 2, 2, 1], "ride_start": pd.to_datetime(["2026-12-20"] * 3 + ["2026-12-10"], utc=True),
         "effort": [1, 2, 3, 1], "rest_s": [np.nan, 300, 340, np.nan], "duration_s": [200, 205, 210, 220],
         "avg_w": [300, 290, 280, 250]}
    )  # fmt: skip
    m = ride_means(table)
    assert list(m["activity_id"]) == [1, 2]  # oldest first
    assert list(m["efforts"]) == [1, 3]
    assert m.loc[1, "avg_w"] == 290 and m.loc[1, "duration_s"] == 205 and m.loc[1, "rest_s"] == 320
    assert np.isnan(m.loc[0, "rest_s"])
    assert "effort" not in m


def test_across_rides_figure_by_ride_draws_one_line_per_panel():
    rides = [fake_ride(1, "2026-12-10", [100, 400, 700]), fake_ride(2, "2026-12-20", [100, 400, 700])]
    t = rides_power_table(rides, 7, PARTS_1K)
    fig = across_rides_figure(ride_means(t), ride_fade(t), current_id=2, parts=list(PARTS_1K))
    lines = [tr for tr in fig.data if tr.type == "scatter"]
    assert len(lines) == 6 + 1  # one ride-average line in each of the 6 panels, plus mean rest
    assert {tr.name for tr in lines} == {"Ride average"}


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


def test_per_kg_divides_the_given_parts():
    table = pd.DataFrame({"avg_w": [300.0], "pre_w": [150.0], "entry_kmh": [36.0], "1 · Flat": [225.0]})
    out = per_kg(table, 75, parts=["1 · Flat"])
    assert out["avg_w"].iloc[0] == 4 and out["pre_w"].iloc[0] == 2 and out["1 · Flat"].iloc[0] == 3
    assert out["entry_kmh"].iloc[0] == 36  # not power
    assert per_kg(table, 75)["1 · Flat"].iloc[0] == 225  # no split: parts are left alone


@pytest.mark.parametrize("n_parts, rows", [(0, 2), (1, 3), (3, 3), (4, 4)])
def test_across_rides_grid_grows_with_the_parts(n_parts, rows):
    spans = [(i * 250, (i + 1) * 250) for i in range(n_parts)]
    parts = {f"{i + 1} · Flat": span for i, span in enumerate(spans)}
    rides = [fake_ride(1, "2026-12-10", [100, 400, 700]), fake_ride(2, "2026-12-20", [100, 400, 700])]
    t = rides_power_table(rides, 7, parts)
    fig = across_rides_figure(t, ride_fade(t), current_id=2, parts=list(parts))
    titles = [a.text for a in fig.layout.annotations]
    assert all(p + " (W)" in titles for p in parts)
    assert titles[-3].startswith("Power fade")  # fades are in the last row
    assert len(fig._grid_ref) == rows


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



def focus_ride(n=1000):
    """A ride at 10 m/s, one point per second: 200 W and 80 rpm, but 400 W and 60 rpm from 500 to 700 m."""
    p = ride_points(200.0, n=n)
    in_part = (p["distance_m"] >= 500) & (p["distance_m"] <= 700)
    p["power"] = np.where(in_part, 400.0, 200.0)
    p["cad"] = np.where(in_part, 60.0, 80.0)
    p["hr"] = 150.0
    return p


def test_focus_margin_is_half_the_part_but_at_least_100_m():
    assert focus_margin(0, 100) == 100 and focus_margin(0, 600) == 300


def test_part_focus_phase_means():
    p = focus_ride()
    efforts = pd.DataFrame({"start_index": [0], "end_index": [100]})  # a 1 km segment
    curves, means = part_focus(p, efforts, 1000, 500, 700)
    row = means.loc["Effort 1"]
    assert row[("power", "Before")] == 200 and row[("power", "During")] == 400 and row[("power", "After")] == 200
    assert row[("cad", "During")] == 60 and row[("speed_kmh", "During")] == pytest.approx(36)
    assert row[("hr", "After")] == 150
    assert curves["power"].index[0] == 400 and curves["power"].index[-1] == 800  # 100 m either side
    assert curves["power"].loc[600, "Effort 1"] == pytest.approx(400)


def test_part_focus_counts_distance_from_each_efforts_start():
    p = focus_ride(n=2000)
    p["power"] = np.where((p["distance_m"] >= 5500) & (p["distance_m"] <= 5700), 400.0, 200.0)
    efforts = pd.DataFrame({"start_index": [0, 500], "end_index": [100, 600]})  # second lap starts at 5 km
    _, means = part_focus(p, efforts, 1000, 500, 700)
    assert list(means.index) == ["Effort 1", "Effort 2"]
    assert means.loc["Effort 1", ("power", "During")] == 200
    assert means.loc["Effort 2", ("power", "During")] == 400


def test_part_focus_before_the_ride_starts_is_missing():
    efforts = pd.DataFrame({"start_index": [0], "end_index": [100]})
    curves, means = part_focus(focus_ride(), efforts, 1000, 0, 200)  # "before" lies before the ride
    assert curves["power"].loc[-50].isna().all()
    assert np.isnan(means.loc["Effort 1", ("power", "Before")])


def test_heart_rate_dropouts_are_skipped():
    p = focus_ride()
    p.loc[p.index[55:65], "hr"] = 0  # 550–640 m: sensor dropouts
    _, means = part_focus(p, pd.DataFrame({"start_index": [0], "end_index": [100]}), 1000, 500, 700)
    assert means.loc["Effort 1", ("hr", "During")] == 150


def test_average_focus_is_one_ride_average():
    p = focus_ride(n=2000)
    efforts = pd.DataFrame({"start_index": [0, 500], "end_index": [100, 600]})
    curves, means = part_focus(p, efforts, 1000, 500, 700)
    avg_curves, avg_means = average_focus(curves, means)
    assert list(avg_means.index) == ["Ride average"]
    assert avg_means.loc["Ride average", ("power", "During")] == means[("power", "During")].mean()
    assert list(avg_curves["hr"].columns) == ["Ride average"]


def test_part_focus_figure_has_lines_and_phase_means_per_effort_and_metric():
    p = focus_ride(n=2000)
    efforts = pd.DataFrame({"start_index": [0, 500], "end_index": [100, 600]})
    curves, means = part_focus(p, efforts, 1000, 500, 700)
    fig = part_focus_figure(curves, means, 500, 700, FOCUS_METRICS)
    lines = [tr for tr in fig.data if tr.type == "scatter"]
    assert len(lines) == 4 * 2 * 2  # per metric and effort: a line over distance and its phase means
    means_traces = [tr for tr in lines if tr.mode == "lines+markers"]
    assert len(means_traces) == 4 * 2 and list(means_traces[0].x) == ["Before", "During", "After"]
