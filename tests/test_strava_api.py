import json

import pandas as pd

from strava_zwift.strava_api import best_effort_between, cached_rides, cached_segment_efforts, recent_rides, segment_pr


def activity(i, sport_type="VirtualRide", day=1):
    return {
        "id": i, "name": f"Ride {i}", "sport_type": sport_type,
        "start_date": f"2026-12-{day:02d}T10:00:00Z", "distance": 20000.0,
        "moving_time": 3600, "total_elevation_gain": 100.0,
    }  # fmt: skip


class FakeClient:
    def __init__(self, items):
        self.items = items
        self.requests = 0

    def list_activities(self, n=30):
        self.requests += 1
        return self.items[:n]


ITEMS = [
    activity(1, day=1), activity(2, "Run", day=2), activity(3, "Ride", day=3),
    activity(4, day=4), activity(5, "GravelRide", day=5), activity(6, day=6),
    activity(7, "Walk", day=7), activity(8, day=8),
]  # fmt: skip


def test_recent_rides_keeps_rides_of_any_type_newest_first(tmp_path):
    client = FakeClient(ITEMS)
    df = recent_rides(5, client=client, cache_file=tmp_path / "recent.json", now=1000)
    assert list(df["id"]) == [8, 6, 5, 4, 3]


def test_recent_rides_uses_cache_within_max_age(tmp_path):
    client = FakeClient(ITEMS)
    cache = tmp_path / "recent.json"
    recent_rides(client=client, cache_file=cache, now=1000)
    recent_rides(client=client, cache_file=cache, now=1000 + 3599)
    assert client.requests == 1


def test_recent_rides_fetches_again_when_stale_or_refreshed(tmp_path):
    client = FakeClient(ITEMS)
    cache = tmp_path / "recent.json"
    recent_rides(client=client, cache_file=cache, now=1000)
    recent_rides(client=client, cache_file=cache, now=1000 + 3601)
    recent_rides(client=client, cache_file=cache, now=1000 + 3602, refresh=True)
    assert client.requests == 3


def test_recent_rides_reads_cache_without_a_client(tmp_path):
    cache = tmp_path / "recent.json"
    cache.write_text(json.dumps({"fetched_at": 1000, "items": ITEMS}))
    df = recent_rides(client=None, cache_file=cache, now=1001)
    assert len(df) == 5


def test_cached_rides_lists_downloaded_rides_only(tmp_path):
    for i, day in [(11, 3), (12, 9)]:
        (tmp_path / f"{i}.json").write_text(json.dumps({"activity": activity(i, day=day), "streams": {}}))
    (tmp_path / "notes.json").write_text("{}")
    assert list(cached_rides(tmp_path)["id"]) == [12, 11]


def test_cached_rides_empty_folder(tmp_path):
    assert cached_rides(tmp_path).empty


class FakeSegmentClient:
    def __init__(self, details):
        self.details = details
        self.requests = 0

    def get(self, path, **params):
        self.requests += 1
        return self.details


SEGMENT = {
    "id": 7, "name": "Climb",
    "athlete_segment_stats": {"pr_elapsed_time": 161, "pr_date": "2025-11-02", "pr_activity_id": 99},
}  # fmt: skip


def test_segment_pr_reads_strava_stats(tmp_path):
    pr = segment_pr(7, client=FakeSegmentClient(SEGMENT), cache_dir=tmp_path, now=1000)
    assert (pr.duration_s, pr.activity_id, f"{pr.date:%Y-%m-%d}") == (161, 99, "2025-11-02")


def test_segment_pr_uses_the_cache(tmp_path):
    client = FakeSegmentClient(SEGMENT)
    segment_pr(7, client=client, cache_dir=tmp_path, now=1000)
    segment_pr(7, client=client, cache_dir=tmp_path, now=1000 + 3600)
    segment_pr(7, client=None, cache_dir=tmp_path, now=1000 + 3600)  # no client needed when cached
    assert client.requests == 1


def test_segment_pr_fetches_again_when_stale(tmp_path):
    client = FakeSegmentClient(SEGMENT)
    segment_pr(7, client=client, cache_dir=tmp_path, now=1000, max_age_s=60)
    segment_pr(7, client=client, cache_dir=tmp_path, now=1100, max_age_s=60)
    assert client.requests == 2


def test_segment_pr_is_none_without_a_pr(tmp_path):
    no_pr = {"id": 8, "athlete_segment_stats": {"effort_count": 0}}
    assert segment_pr(8, client=FakeSegmentClient(no_pr), cache_dir=tmp_path, now=1000) is None


def test_cached_segment_efforts_lists_efforts_across_rides_fastest_first(tmp_path):
    def ride(i, day, times):
        a = activity(i, day=day)
        a["segment_efforts"] = [
            {"segment": {"id": 7, "name": "Climb", "distance": 1000}, "name": "Climb",
             "start_date": f"2026-12-{day:02d}T10:{m:02d}:00Z", "elapsed_time": t, "distance": 1000,
             "start_index": m * 60, "end_index": m * 60 + t}
            for m, t in enumerate(times)
        ]  # fmt: skip
        return {"activity": a, "streams": {}}

    (tmp_path / "1.json").write_text(json.dumps(ride(1, 3, [200, 190])))
    (tmp_path / "2.json").write_text(json.dumps(ride(2, 5, [185])))
    df = cached_segment_efforts(7, tmp_path)
    assert list(df["duration_s"]) == [185, 190, 200]
    assert list(df["activity_id"]) == [2, 1, 1]
    assert list(df["lap"]) == [1, 2, 1]
    assert cached_segment_efforts(8, tmp_path).empty


class FakeEffortsClient:
    def __init__(self, efforts):
        self.efforts = efforts
        self.calls = []

    def get(self, path, **params):
        self.calls.append((path, params))
        start = (params["page"] - 1) * params["per_page"]
        return self.efforts[start : start + params["per_page"]]


def effort(activity_id, seconds, day=1):
    return {"elapsed_time": seconds, "start_date": f"2026-11-{day:02d}T10:00:00Z", "activity": {"id": activity_id}}


START, END = pd.Timestamp("2026-10-01 10:00"), pd.Timestamp("2026-12-30 10:00")


def test_best_effort_between_picks_the_fastest_in_the_window(tmp_path):
    client = FakeEffortsClient([effort(1, 300, 3), effort(2, 280, 5), effort(3, 290, 7)])
    best = best_effort_between(7, START, END, client=client, cache_dir=tmp_path)
    assert (best.activity_id, best.duration_s) == (2, 280)
    path, params = client.calls[0]
    assert path == "/segment_efforts" and params["segment_id"] == 7
    assert params["start_date_local"] == "2026-10-01T10:00:00" and params["end_date_local"] == "2026-12-30T10:00:00"


def test_best_effort_between_is_cached_for_good(tmp_path):
    client = FakeEffortsClient([effort(1, 300)])
    best_effort_between(7, START, END, client=client, cache_dir=tmp_path)
    best_effort_between(7, START, END, client=None, cache_dir=tmp_path)  # no client needed when cached
    assert len(client.calls) == 1


def test_best_effort_between_pages_and_skips_the_viewed_ride(tmp_path):
    efforts = [effort(1, 400)] * 200 + [effort(9, 250), effort(2, 260)]
    client = FakeEffortsClient(efforts)
    best = best_effort_between(7, START, END, exclude_activity=9, client=client, cache_dir=tmp_path)
    assert len(client.calls) == 2
    assert (best.activity_id, best.duration_s) == (2, 260)


def test_best_effort_between_none_without_efforts(tmp_path):
    assert best_effort_between(7, START, END, client=FakeEffortsClient([]), cache_dir=tmp_path) is None
