import numpy as np
import pandas as pd
import pytest

from strava_zwift.analysis import (
    best_average_ride,
    effort_window,
    ride_lines,
    section_summary,
    time_gap,
    window,
)


def ride_points(n=600, speed_ms=10.0, power=250.0, hr=150.0, cad=90.0):
    """One point per second at a steady speed."""
    t = np.arange(n, dtype=float)
    return pd.DataFrame(
        {
            "elapsed_s": t,
            "distance_m": t * speed_ms,
            "speed_kmh": np.full(n, speed_ms * 3.6),
            "power": np.broadcast_to(np.asarray(power, dtype=float), (n,)).copy(),
            "hr": np.broadcast_to(np.asarray(hr, dtype=float), (n,)).copy(),
            "cad": np.full(n, cad),
        }
    )


def efforts(*starts, length_s=100):
    return pd.DataFrame({"start_index": list(starts), "end_index": [s + length_s for s in starts]})


def test_window_is_300_m_either_side():
    assert window(400, 850) == (100, 1150)


def test_effort_window_spans_the_margins_and_counts_time_from_the_section_start():
    # Effort from second 100 (1000 m) to 200: a 1000 m segment; section 400-850 m.
    w = effort_window(ride_points(), 100, 200, 1000, 400, 850)
    assert w.index[0] == 100 and w.index[-1] == 1150
    assert w["speed_kmh"].eq(36).all() and w["power"].eq(250).all()
    assert w.loc[400, "time_s"] == pytest.approx(0)
    assert w.loc[850, "time_s"] == pytest.approx(45)
    assert w.loc[100, "time_s"] == pytest.approx(-30)


def test_effort_window_reaches_past_the_segment_end():
    w = effort_window(ride_points(), 100, 200, 1000, 0, 1000)
    assert w.index[-1] == 1300 and not np.isnan(w.loc[1300, "power"])


def test_effort_window_is_missing_before_the_ride_starts():
    w = effort_window(ride_points(), 10, 110, 1000, 0, 1000)  # only 100 m of ride before the line
    assert w.loc[-300, "power"] != w.loc[-300, "power"]  # NaN
    assert w.loc[-100, "power"] == 250


def test_effort_window_skips_hr_dropouts():
    hr = np.full(600, 150.0)
    hr[140:160] = 0
    w = effort_window(ride_points(hr=hr), 100, 200, 1000, 0, 1000)
    assert w["hr"].dropna().eq(150).all()


def test_ride_lines_one_column_per_effort_or_the_average():
    power = np.r_[np.full(300, 200.0), np.full(300, 300.0)]
    p = ride_points(power=power)
    e = efforts(100, 350)
    lines = ride_lines(p, e, 1000, 0, 1000, average=False, label="This ride")
    assert list(lines["power"].columns) == ["This ride effort 1", "This ride effort 2"]
    avg = ride_lines(p, e, 1000, 0, 1000, average=True, label="This ride")
    assert list(avg["power"].columns) == ["This ride average"]
    assert avg["power"].loc[500].iloc[0] == pytest.approx(250)


def test_ride_lines_single_effort_is_named_by_the_label():
    lines = ride_lines(ride_points(), efforts(100), 1000, 0, 1000, average=True, label="Dec 27")
    assert list(lines["speed_kmh"].columns) == ["Dec 27"]


def test_time_gap_against_itself_is_zero():
    lines = ride_lines(ride_points(), efforts(100), 1000, 400, 850, average=False, label="x")
    gap = time_gap(lines["time_s"], lines["time_s"].iloc[:, 0])
    assert gap.abs().max().max() == pytest.approx(0)


def test_time_gap_grows_for_a_slower_effort_and_starts_at_zero():
    fast = ride_lines(ride_points(speed_ms=10), efforts(100), 1000, 400, 850, average=False, label="fast")
    slow = ride_lines(ride_points(speed_ms=8), efforts(100, length_s=125), 1000, 400, 850, average=False, label="slow")
    gap = time_gap(slow["time_s"], fast["time_s"].iloc[:, 0]).iloc[:, 0]
    assert gap.loc[400] == pytest.approx(0)
    assert gap.loc[850] == pytest.approx(450 / 8 - 45)
    assert gap.loc[850] > gap.loc[600] > 0


def test_section_summary_mean_or_final_gap():
    values = pd.DataFrame({"a": np.arange(11.0)}, index=np.arange(0, 110, 10.0))
    assert section_summary(values, 20, 40)["a"] == 3
    assert section_summary(values, 20, 40, gap=True)["a"] == 4


def cached(rows):
    return pd.DataFrame(
        [{"activity_id": a, "ride": "", "start_time": pd.Timestamp(d, tz="UTC"), "lap": 1, "duration_s": s,
          "start_index": 0, "end_index": 1} for a, d, s in rows]
    )  # fmt: skip


def test_best_average_ride_overall_and_in_a_window():
    c = cached([(1, "2026-03-14", 300), (1, "2026-03-14", 320), (2, "2026-12-05", 330), (2, "2026-12-05", 330),
                (3, "2026-12-20", 340)])  # fmt: skip
    assert best_average_ride(c)["activity_id"] == 1
    ride_start = pd.Timestamp("2026-12-30", tz="UTC")
    in_90 = best_average_ride(c, after=ride_start - pd.Timedelta(days=90), before=ride_start)
    assert in_90["activity_id"] == 2


def test_best_average_ride_none_when_nothing_in_the_window():
    c = cached([(1, "2026-03-14", 300)])
    assert best_average_ride(c, after=pd.Timestamp("2026-10-01", tz="UTC")) is None
