import numpy as np
import pandas as pd
import pytest

from strava_zwift.maps import Highlight, WorldMap, gap_color, ride_figure
from strava_zwift.charts import effort_time_figure, gap_figure
from strava_zwift.segments import (
    average_by_ride,
    average_curve,
    choose_reference,
    cut_effort,
    effort_curves,
    find_effort,
    format_duration,
    hr_at,
    hr_summary,
    previous_rides,
    resample_effort,
    ride_overview,
    segment_efforts,
    segments_table,
    time_gap,
    worst_stretches,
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


def test_gap_against_itself_is_zero_everywhere():
    curve = resample_effort(effort_points([0, 30, 60, 100], [0, 3, 7, 12]), 100)
    gap = time_gap(curve.rename("Effort 1"), curve)
    assert (gap["Effort 1"] == 0).all()
    assert worst_stretches(gap["Effort 1"]).empty


def test_uniformly_slower_effort_has_steadily_growing_gap():
    distance = np.arange(0, 1001, 10.0)
    ref = resample_effort(effort_points(distance, distance / 10), 1000)  # 10 m/s
    slow = resample_effort(effort_points(distance, distance / 10 * 1.1), 1000)  # 10% slower
    gap = time_gap(slow.rename("Effort 1"), ref)["Effort 1"]
    assert gap.iloc[-1] == pytest.approx(10)
    assert np.allclose(np.diff(gap.to_numpy()), 0.1)


def test_gap_has_one_column_per_effort():
    ref = resample_effort(effort_points([0, 100], [0, 10]), 100)
    curves = pd.DataFrame({"Effort 1": ref + 1, "Effort 2": ref * 2})
    gap = time_gap(curves, ref)
    assert list(gap.columns) == ["Effort 1", "Effort 2"]
    assert gap["Effort 1"].iloc[-1] == 1 and gap["Effort 2"].iloc[-1] == 10


def test_gap_needs_the_same_distance_grid():
    a = resample_effort(effort_points([0, 100], [0, 10]), 100)
    b = resample_effort(effort_points([0, 200], [0, 20]), 200)
    with pytest.raises(ValueError):
        time_gap(a, b)


def test_worst_stretches_finds_where_time_is_lost():
    distance = np.arange(0, 1001, 10.0)
    # Lose 5 s between 300 and 350 m, 2 s between 700 and 750 m, gain 3 s at 500-550 m.
    gap = pd.Series(np.interp(distance, [0, 300, 350, 500, 550, 700, 750, 1000], [0, 0, 5, 5, 2, 2, 4, 4]), index=distance)
    worst = worst_stretches(gap, n=3, window_m=50)
    assert list(worst["start_m"]) == [300, 700]
    assert list(worst["lost_s"]) == pytest.approx([5, 2])


def test_worst_stretches_default_window_is_a_twentieth_of_the_segment():
    distance = np.arange(0, 1291, 10.0)
    gap = pd.Series(np.where(distance >= 700, 3.0, 0.0), index=distance)  # 3 s lost between 690 and 700 m
    worst = worst_stretches(gap)
    assert list(worst["start_m"]) == [630]  # 1290 / 20 = 64.5, rounded up to 70 m windows
    assert list(worst["end_m"]) == [700]


def test_neighbouring_windows_merge_into_one_stretch():
    distance = np.arange(0, 1001, 10.0)
    # Lose 4 s over 100-200 m (two 50 m windows), then 1 s at 500-550 m and 0.5 s at 800-850 m.
    gap = pd.Series(np.interp(distance, [0, 100, 150, 200, 500, 550, 800, 850, 1000],
                              [0, 0, 2.5, 4, 4, 5, 5, 5.5, 5.5]), index=distance)  # fmt: skip
    worst = worst_stretches(gap, n=3, window_m=50)
    assert list(zip(worst["start_m"], worst["end_m"])) == [(100, 200), (500, 550), (800, 850)]
    assert list(worst["lost_s"]) == pytest.approx([4, 1, 0.5])


def test_steady_loss_does_not_mark_the_whole_segment():
    distance = np.arange(0, 1001, 10.0)
    worst = worst_stretches(pd.Series(distance / 100, index=distance), window_m=50)
    # Every window loses 0.5 s; only the 6 first-ranked windows are joined.
    assert list(zip(worst["start_m"], worst["end_m"])) == [(0, 300)]
    assert worst["lost_s"].iloc[0] == pytest.approx(3)


def test_at_most_n_stretches():
    distance = np.arange(0, 1001, 10.0)
    bumps = np.zeros_like(distance)
    for start in (0, 200, 400, 600, 800):
        bumps[distance > start + 20] += 1  # 1 s lost in each of five separate windows
    worst = worst_stretches(pd.Series(bumps, index=distance), n=3, window_m=50)
    assert len(worst) == 3


def test_find_effort_picks_closest_time(efforts):
    row = find_effort(efforts, 1, 17.5)
    assert row.start_index == 40  # the 18 s lap is closest to 17.5 s


def test_gap_figure_marks_zero_line_and_stretches():
    distance = np.arange(0, 101, 10.0)
    gaps = pd.DataFrame({"Effort 1": distance / 10}, index=distance)
    stretches = pd.DataFrame({"start_m": [0, 40, 80], "end_m": [20, 60, 100], "lost_s": [2.0, 2.0, 2.0]})
    fig = gap_figure(gaps, stretches)
    assert len(fig.data) == 1
    assert fig.data[0].name == "Effort 1 (+10.0 s)"
    assert len(fig.layout.shapes) == 4  # 3 stretches and the zero line


def test_overview_has_one_row_per_segment_in_ride_order(efforts):
    ov = ride_overview(efforts, {1: 16.0, 2: 50.0})
    assert list(ov["segment"]) == ["Sprint", "Climb"]
    assert list(ov["efforts"]) == [3, 1]
    assert list(ov["my_s"]) == [20, 40]  # the sprint's three efforts average 20 s
    assert list(ov["best_s"]) == [18, 40]


def test_overview_gaps_match_the_m4_calculation(efforts, points):
    # The reference: an effort on the Sprint taking 16 s.
    ref_points = pd.DataFrame({"elapsed_s": np.arange(17.0), "distance_m": np.linspace(0, 200, 17)})
    ref = resample_effort(cut_effort(ref_points, 0, 16), 200)
    m4_gap = time_gap(average_curve(effort_curves(efforts, 1, points)), ref).iloc[-1, 0]
    ov = ride_overview(efforts, {1: ref.iloc[-1]})
    assert ov.loc[ov["segment"] == "Sprint", "gap_s"].item() == pytest.approx(m4_gap)
    assert ov.loc[ov["segment"] == "Sprint", "gap_pct"].item() == pytest.approx(25)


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


def test_average_against_average_reference(efforts, points):
    # Comparing a ride's average with another ride's average uses the same distance grid.
    mine = average_curve(effort_curves(efforts, 1, points))
    ref = mine - 2  # a reference average 2 s faster throughout
    gap = time_gap(mine, ref)
    assert list(gap.columns) == ["Average"]
    assert (gap["Average"] == 2).all()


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


def test_previous_rides_are_dashed_lines_in_both_charts():
    distance = np.arange(0, 101, 10.0)
    mine = pd.DataFrame({"Effort 1": distance / 10}, index=distance)
    previous = pd.DataFrame({"12 Dec": distance / 9, "09 Dec": distance / 8}, index=distance)
    fig = effort_time_figure(mine, previous)
    assert [t.name for t in fig.data] == ["12 Dec (0:11)", "09 Dec (0:12)", "Effort 1 (0:10)"]
    assert fig.data[0].line.dash == "dash" and fig.data[2].line.dash is None
    ref = pd.Series(distance / 20, index=distance)
    gaps = gap_figure(mine.sub(ref, axis=0), previous=previous.sub(ref, axis=0))
    assert [t.name for t in gaps.data][:2] == ["12 Dec (+6.1 s)", "09 Dec (+7.5 s)"]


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


def test_hr_summary_follows_the_mode():
    efforts = pd.DataFrame({"effort": [1, 2], "hr_start": [150.0, 160.0], "hr_end": [170.0, np.nan]})
    each = hr_summary(efforts, average=False)
    assert list(each["name"]) == ["Effort 1", "Effort 2"]
    assert each["hr_rise"].iloc[0] == 20 and np.isnan(each["hr_rise"].iloc[1])
    avg = hr_summary(efforts, average=True)
    assert list(avg["name"]) == ["Average"]
    assert avg["hr_start"].iloc[0] == 155 and avg["hr_end"].iloc[0] == 170
