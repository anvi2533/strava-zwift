import numpy as np
import pandas as pd
import pytest

from strava_zwift.maps import Highlight, WorldMap, gap_color, ride_figure
from strava_zwift.segments import (
    average_by_ride,
    choose_reference,
    cut_effort,
    find_effort,
    format_duration,
    hr_at,
    previous_rides,
    ride_overview,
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


def test_find_effort_picks_closest_time(efforts):
    row = find_effort(efforts, 1, 17.5)
    assert row.start_index == 40  # the 18 s lap is closest to 17.5 s


def test_overview_has_one_row_per_segment_in_ride_order(efforts):
    ov = ride_overview(efforts, {1: 16.0, 2: 50.0})
    assert list(ov["segment"]) == ["Sprint", "Climb"]
    assert list(ov["efforts"]) == [3, 1]
    assert list(ov["my_s"]) == [20, 40]  # the sprint's three efforts average 20 s
    assert list(ov["best_s"]) == [18, 40]


def test_overview_without_a_reference_has_no_gap(efforts):
    ov = ride_overview(efforts, {1: 16.0})
    climb = ov[ov["segment"] == "Climb"].iloc[0]
    assert np.isnan(climb["reference_s"]) and np.isnan(climb["gap_s"])


class PR:
    def __init__(self, duration_s, activity_id=99, date=None):
        self.duration_s, self.activity_id, self.date = duration_s, activity_id, date or pd.Timestamp("2025-11-02")


def downloaded(*durations):
    return pd.DataFrame(
        {
            "activity_id": range(1, len(durations) + 1), "duration_s": sorted(durations),
            "start_time": pd.Timestamp("2026-12-24", tz="UTC"), "start_index": 100, "lap": 1,
        }
    )  # fmt: skip


def test_reference_is_the_strava_pr_by_default():
    ref = choose_reference(PR(161), downloaded(197, 198))
    assert ref["kind"] == "pr" and ref["duration_s"] == 161 and ref["activity_id"] == 99
    assert ref["label"] == "All-time PR · 2:41 · 2025-11-02"


def test_faster_downloaded_effort_beats_a_stale_pr():
    ref = choose_reference(PR(161), downloaded(150, 198))
    assert ref["kind"] == "best" and ref["duration_s"] == 150


def test_reference_without_pr_or_downloads():
    assert choose_reference(None, downloaded(197))["kind"] == "best"
    assert choose_reference(None, downloaded()) is None


@pytest.mark.parametrize("pct, color", [(-20, "#1a9850"), (-50, "#1a9850"), (0, "#fee08b"), (20, "#d73027"), (35, "#d73027")])
def test_gap_colour_runs_from_green_to_red(pct, color):
    assert gap_color(pct) == color


def test_gap_colour_is_grey_without_a_gap():
    assert gap_color(np.nan) == "#9e9e9e"


def test_selected_coloured_segment_gets_an_outline(points):
    wm = WorldMap(world="w", image_path=None, width=100, height=100,
                  north=-11.6, west=166.9, south=-11.7, east=167.0)  # fmt: skip
    hl = [
        Highlight("Climb", points["lat"][20:61], points["lon"][20:61], selected=True, color="#d73027"),
        Highlight("Sprint", points["lat"][10:31], points["lon"][10:31], color="#1a9850"),
    ]
    fig, _ = ride_figure(points, "Ride", [wm], hl)
    assert [t.name for t in fig.data] == ["Sprint", "Climb", "Climb", "Route"]
    assert fig.data[1].line.color == "#222222" and fig.data[2].line.color == "#d73027"


def test_average_by_ride_groups_laps_best_average_first():
    cached = pd.DataFrame(
        {
            "activity_id": [1, 1, 1, 2, 2, 3],
            "ride": ["A", "A", "A", "B", "B", "C"],
            "start_time": pd.to_datetime(["2026-12-01 10:00", "2026-12-01 10:10", "2026-12-01 10:20",
                                          "2026-12-05 10:00", "2026-12-05 10:10", "2026-12-09 10:00"], utc=True),
            "lap": [1, 2, 3, 1, 2, 1],
            "duration_s": [200.0, 210.0, 220.0, 190.0, 200.0, 199.0],
        }
    )  # fmt: skip
    avg = average_by_ride(cached)
    assert list(avg["activity_id"]) == [2, 3, 1]
    assert list(avg["laps"]) == [2, 1, 3]
    assert list(avg["mean_s"]) == [195, 199, 210]
    assert avg["start_time"].iloc[2] == pd.Timestamp("2026-12-01 10:00", tz="UTC")


def test_average_by_ride_of_no_efforts():
    assert average_by_ride(pd.DataFrame(columns=["activity_id", "ride", "start_time", "lap", "duration_s"])).empty


def efforts_on_days(*days_and_times):
    rows = []
    for activity_id, (day, times) in enumerate(days_and_times, start=1):
        for lap, t in enumerate(times, start=1):
            rows.append({"activity_id": activity_id, "ride": f"Ride {activity_id}",
                         "start_time": pd.Timestamp(f"2026-12-{day:02d} 10:{lap:02d}", tz="UTC"),
                         "lap": lap, "duration_s": float(t), "start_index": 100 * lap})  # fmt: skip
    return pd.DataFrame(rows)


def test_previous_rides_are_the_3_most_recent_before_this_ride():
    cached = efforts_on_days((1, [200]), (5, [210, 190, 220]), (9, [205]), (12, [199, 201]), (20, [180]))
    prev = previous_rides(cached, before=pd.Timestamp("2026-12-20 09:00", tz="UTC"))
    assert [t.day for t in prev["start_time"]] == [12, 9, 5]
    assert list(prev["laps"]) == [2, 1, 3]
    assert list(prev["mean_s"]) == pytest.approx([200, 205, 620 / 3])
    assert list(prev["best_s"]) == [199, 205, 190]
    assert list(prev["best_start_index"]) == [100, 100, 200]  # the 190 s lap was lap 2


def test_previous_rides_skips_this_ride_and_later_ones():
    cached = efforts_on_days((1, [200]), (20, [180]), (24, [170]))
    prev = previous_rides(cached, before=pd.Timestamp("2026-12-20 09:00", tz="UTC"))
    assert [t.day for t in prev["start_time"]] == [1]


def test_previous_rides_when_there_are_none():
    cached = efforts_on_days((20, [180]))
    assert previous_rides(cached, before=pd.Timestamp("2026-12-20 09:00", tz="UTC")).empty


def hr_points(hr):
    return pd.DataFrame({"hr": np.array(hr, dtype=float)})


def test_hr_at_reads_the_point():
    assert hr_at(hr_points([120, 130, 140]), 1) == 130


def test_hr_at_skips_dropouts_to_the_nearest_reading():
    points = hr_points([120, 0, 0, 0, 150])
    assert hr_at(points, 1) == 120  # 1 point back beats 3 forward
    assert hr_at(points, 3) == 150


def test_hr_at_is_missing_beyond_the_window_or_without_a_sensor():
    assert np.isnan(hr_at(hr_points([0] * 20 + [150]), 5))
    assert np.isnan(hr_at(pd.DataFrame({"distance_m": [0.0, 10.0]}), 0))


def test_segment_efforts_have_hr_at_start_and_end(efforts, points):
    points = points.assign(hr=100 + np.arange(len(points), dtype=float))
    sprint = segment_efforts(efforts, 1, points)
    assert list(sprint["hr_start"]) == [110, 140, 170]
    assert list(sprint["hr_end"]) == [130, 158, 192]


def test_segment_efforts_without_hr_are_missing(efforts, points):
    sprint = segment_efforts(efforts, 1, points)
    assert sprint["hr_start"].isna().all() and sprint["hr_end"].isna().all()


