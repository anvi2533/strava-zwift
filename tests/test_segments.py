import numpy as np
import pandas as pd
import pytest

from strava_zwift.maps import Highlight, WorldMap, ride_figure
from strava_zwift.charts import effort_time_figure
from strava_zwift.segments import (
    average_curve,
    cut_effort,
    effort_curves,
    format_duration,
    resample_effort,
    segment_efforts,
    segments_table,
)


@pytest.fixture
def points():
    n = 101  # one point per second at 10 m/s
    return pd.DataFrame(
        {
            "elapsed_s": np.arange(n, dtype=float),
            "distance_m": np.arange(n, dtype=float) * 10,
            "lat": np.linspace(-11.64, -11.65, n),
            "lon": np.linspace(166.93, 166.94, n),
        }
    )


def effort(segment_id, name, start, end, lap=1, distance_km=0.2):
    duration = float(end - start)
    return {
        "segment_id": segment_id, "segment": name, "lap": lap,
        "duration_s": duration, "distance_km": distance_km, "segment_distance_km": distance_km,
        "avg_speed_kmh": distance_km * 1000 / duration * 3.6, "avg_grade": 1.0,
        "pr_rank": None, "start_index": start, "end_index": end,
    }  # fmt: skip


@pytest.fixture
def efforts():
    # A sprint ridden three times (laps) and a climb once, in ride order.
    return pd.DataFrame(
        [
            effort(1, "Sprint", 10, 30, lap=1),
            effort(2, "Climb", 20, 60, distance_km=0.4),
            effort(1, "Sprint", 40, 58, lap=2),
            effort(1, "Sprint", 70, 92, lap=3),
        ]
    )


def test_cut_effort_counts_distance_and_time_from_its_start(points):
    seg = cut_effort(points, 40, 58)
    assert len(seg) == 19
    assert seg["seg_distance_m"].iloc[0] == 0 and seg["seg_elapsed_s"].iloc[0] == 0
    assert seg["seg_distance_m"].iloc[-1] == 180
    assert seg["seg_elapsed_s"].iloc[-1] == 18
    assert seg["distance_m"].iloc[0] == 400  # ride columns are kept


def test_cut_effort_rejects_indices_outside_the_ride(points):
    with pytest.raises(IndexError):
        cut_effort(points, 90, 200)


def test_repeated_efforts_give_one_row_each(efforts, points):
    sprint = segment_efforts(efforts, 1, points)
    assert list(sprint["effort"]) == [1, 2, 3]
    assert list(sprint["duration_s"]) == [20, 18, 22]
    assert list(sprint["start_km"]) == [0.1, 0.4, 0.7]
    assert list(sprint["start_ride_s"]) == [10, 40, 70]


def test_segments_table_has_one_row_per_segment_in_ride_order(efforts):
    segs = segments_table(efforts)
    assert list(segs["segment"]) == ["Sprint", "Climb"]
    assert list(segs["efforts"]) == [3, 1]
    assert list(segs["best_s"]) == [18, 40]


def test_segments_table_of_a_ride_without_segments():
    assert segments_table(pd.DataFrame()).empty


@pytest.mark.parametrize("seconds, text", [(5, "0:05"), (65, "1:05"), (3600, "1:00:00"), (3725.4, "1:02:05")])
def test_format_duration(seconds, text):
    assert format_duration(seconds) == text


def test_selected_segment_is_drawn_last_under_the_route(points):
    wm = WorldMap(world="w", image_path=None, width=100, height=100,
                  north=-11.6, west=166.9, south=-11.7, east=167.0)  # fmt: skip
    highlights = [
        Highlight("Climb", points["lat"][20:61], points["lon"][20:61], selected=True),
        Highlight("Sprint", points["lat"][10:31], points["lon"][10:31]),
    ]
    fig, _ = ride_figure(points, "Ride", [wm], highlights)
    assert [t.name for t in fig.data] == ["Sprint", "Climb", "Route"]
    assert fig.data[1].line.width > fig.data[0].line.width


def effort_points(distance_m, elapsed_s):
    return pd.DataFrame({"seg_distance_m": distance_m, "seg_elapsed_s": elapsed_s})


def test_resample_gives_10_m_steps_and_rising_time():
    rng = np.random.default_rng(1)
    speed = rng.uniform(5, 12, 60)  # m/s, one point per second
    seg = effort_points(np.concatenate([[0], np.cumsum(speed)]), np.arange(61.0))
    length = seg["seg_distance_m"].iloc[-1]
    curve = resample_effort(seg, length)
    assert curve.index[0] == 0 and curve.index[-1] == length
    assert np.allclose(np.diff(curve.index[:-1]), 10)
    assert curve.iloc[0] == 0 and curve.iloc[-1] == pytest.approx(60)
    assert (np.diff(curve.to_numpy()) > 0).all()


def test_resample_interpolates_between_points():
    seg = effort_points([0, 20, 40], [0, 2, 6])  # 10 m/s, then 5 m/s
    curve = resample_effort(seg, 40)
    assert list(curve) == [0, 1, 2, 4, 6]


def test_resample_keeps_first_time_when_stopped():
    seg = effort_points([0, 10, 10, 10, 20], [0, 1, 2, 3, 4])
    curve = resample_effort(seg, 20)
    assert list(curve) == [0, 1, 4]


def test_efforts_of_different_recorded_lengths_align_at_the_finish():
    short = effort_points([0, 50, 100, 150, 194], [0, 5, 10, 15, 20])
    long = effort_points([0, 50, 100, 150, 206], [0, 5, 10, 15, 21])
    a, b = resample_effort(short, 200), resample_effort(long, 200)
    assert list(a.index) == list(b.index)
    assert a.iloc[-1] == 20 and b.iloc[-1] == 21


def test_average_of_identical_efforts_is_the_effort():
    curve = resample_effort(effort_points([0, 30, 60, 100], [0, 3, 7, 12]), 100)
    curves = pd.DataFrame({"Effort 1": curve, "Effort 2": curve})
    pd.testing.assert_series_equal(average_curve(curves), curve.rename("Average"))


def test_average_is_the_mean_time_at_each_distance():
    a = resample_effort(effort_points([0, 100], [0, 10]), 100)
    b = resample_effort(effort_points([0, 100], [0, 20]), 100)
    avg = average_curve(pd.DataFrame({"Effort 1": a, "Effort 2": b}))
    assert list(avg) == [0, 1.5, 3, 4.5, 6, 7.5, 9, 10.5, 12, 13.5, 15]


def test_effort_curves_has_one_column_per_effort(efforts, points):
    curves = effort_curves(efforts, 1, points)
    assert list(curves.columns) == ["Effort 1", "Effort 2", "Effort 3"]
    assert curves.index[-1] == 200  # the segment's official length
    assert list(curves.iloc[-1]) == [20, 18, 22]


def test_effort_time_figure_draws_a_line_per_curve(efforts, points):
    curves = effort_curves(efforts, 1, points)
    assert len(effort_time_figure(curves).data) == 3
    assert len(effort_time_figure(average_curve(curves)).data) == 1
