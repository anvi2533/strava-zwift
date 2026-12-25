import numpy as np
import pandas as pd
import pytest

from strava_zwift.maps import Highlight, WorldMap, ride_figure
from strava_zwift.segments import cut_effort, format_duration, segment_efforts, segments_table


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
        "duration_s": duration, "distance_km": distance_km,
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
