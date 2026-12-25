import json

from strava_zwift.strava_api import cached_rides, recent_rides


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
