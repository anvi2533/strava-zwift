"""Load rides from the Strava API into pandas.

Setup, once:

1. Create an API application at https://www.strava.com/settings/api with
   "Authorization Callback Domain" set to ``localhost``.
2. Put its Client ID and Client Secret in ``STRAVA_CLIENT_ID`` and
   ``STRAVA_CLIENT_SECRET``, as environment variables or in a ``.env`` file in
   the project folder (git-ignored).
3. Run ``python -m strava_zwift.strava_api login`` and approve access in the
   browser. Tokens go to ``.strava_token.json`` (git-ignored) and are refreshed
   automatically.

Then:

    python -m strava_zwift.strava_api list [-n 30] [--type VirtualRide]
    python -m strava_zwift.strava_api load 1234567890 [...]

In Python:

    from strava_zwift.strava_api import load_ride
    ride = load_ride(1234567890)
    ride.points    # one row per second: lat, lon, ele, power, hr, cad, ...
    ride.efforts   # Strava segments matched on the ride (sprints, KOMs)

Each ride's API responses are cached in ``data/strava/<id>.json``, so loading
it again costs no requests. Strava allows 100 reads per 15 minutes and 1,000
per day; loading a new ride costs two (details + streams).
"""

from __future__ import annotations

import argparse
import http.server
import json
import os
import secrets
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import webbrowser
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

API_URL = "https://www.strava.com/api/v3"
AUTHORIZE_URL = "https://www.strava.com/oauth/authorize"
TOKEN_URL = "https://www.strava.com/oauth/token"
SCOPE = "read,activity:read_all"  # read_all also covers rides visible to "Only You"
STREAM_KEYS = [
    "time", "latlng", "distance", "altitude", "velocity_smooth",
    "watts", "heartrate", "cadence", "grade_smooth", "moving",
]  # fmt: skip
USER_AGENT = "strava-zwift/0.1 (personal ride analysis)"

PROJECT_DIR = Path(__file__).resolve().parents[2]
TOKEN_FILE = PROJECT_DIR / ".strava_token.json"
ENV_FILE = PROJECT_DIR / ".env"
CACHE_DIR = PROJECT_DIR / "data" / "strava"
REDIRECT_PORT = 8723


class StravaError(RuntimeError):
    pass


# --------------------------------------------------------------------------
# Credentials and login
# --------------------------------------------------------------------------


def client_credentials() -> tuple[str, str]:
    """Client ID and secret from the environment or the project's .env file."""
    env: dict[str, str] = {}
    if ENV_FILE.exists():
        for line in ENV_FILE.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                key, value = line.split("=", 1)
                env[key.strip()] = value.strip().strip("'\"")
    env.update(os.environ)
    client_id, secret = env.get("STRAVA_CLIENT_ID"), env.get("STRAVA_CLIENT_SECRET")
    if not client_id or not secret:
        raise StravaError(
            "Set STRAVA_CLIENT_ID and STRAVA_CLIENT_SECRET (environment or .env file). "
            "Create an app at https://www.strava.com/settings/api to get them."
        )
    return client_id, secret


def _post_form(url: str, data: dict[str, str]) -> dict[str, Any]:
    req = urllib.request.Request(
        url, data=urllib.parse.urlencode(data).encode(), headers={"User-Agent": USER_AGENT}
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            return json.load(resp)
    except urllib.error.HTTPError as e:
        raise StravaError(f"{url} failed: HTTP {e.code} {e.read().decode(errors='replace')}") from e


def _save_token(token: dict[str, Any], path: Path) -> None:
    keep = {k: token[k] for k in ("access_token", "refresh_token", "expires_at", "scope") if k in token}
    path.write_text(json.dumps(keep, indent=2), encoding="utf-8")


def login(port: int = REDIRECT_PORT, token_file: Path = TOKEN_FILE) -> None:
    """Approve access in the browser; a one-off localhost server receives Strava's reply."""
    client_id, secret = client_credentials()
    state = secrets.token_urlsafe(16)
    url = AUTHORIZE_URL + "?" + urllib.parse.urlencode(
        {
            "client_id": client_id,
            "redirect_uri": f"http://localhost:{port}/callback",
            "response_type": "code",
            "approval_prompt": "auto",
            "scope": SCOPE,
            "state": state,
        }
    )
    reply: dict[str, str] = {}

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802 (http.server API)
            parsed = urllib.parse.urlparse(self.path)
            if parsed.path != "/callback":
                self.send_error(404)
                return
            reply.update({k: v[0] for k, v in urllib.parse.parse_qs(parsed.query).items()})
            ok = "code" in reply and reply.get("state") == state
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.end_headers()
            msg = "Strava access granted. You can close this tab." if ok else "Login failed."
            self.wfile.write(f"<p>{msg}</p>".encode())
            threading.Thread(target=self.server.shutdown, daemon=True).start()

        def log_message(self, *args):
            pass

    with http.server.HTTPServer(("127.0.0.1", port), Handler) as server:
        print(f"Opening Strava to approve access. If the browser doesn't open, go to:\n{url}")
        webbrowser.open(url)
        server.serve_forever()

    if reply.get("state") != state:
        raise StravaError("Login failed: the reply did not match this login (state mismatch).")
    if "code" not in reply:
        raise StravaError(f"Login failed: {reply.get('error', 'no code returned')}")
    if "activity:read" not in reply.get("scope", ""):
        raise StravaError("Access to activities was not granted. Log in again and keep it ticked.")

    token = _post_form(
        TOKEN_URL,
        {
            "client_id": client_id,
            "client_secret": secret,
            "code": reply["code"],
            "grant_type": "authorization_code",
        },
    )
    token["scope"] = reply["scope"]
    _save_token(token, token_file)
    print(f"Logged in. Tokens saved to {token_file.name}.")


# --------------------------------------------------------------------------
# API client
# --------------------------------------------------------------------------


class StravaClient:
    """Read-only Strava API client with automatic token refresh."""

    def __init__(self, token_file: Path = TOKEN_FILE):
        self.token_file = Path(token_file)
        if not self.token_file.exists():
            raise StravaError("Not logged in. Run: python -m strava_zwift.strava_api login")
        self.token = json.loads(self.token_file.read_text(encoding="utf-8"))
        self.requests = 0
        self.rate_usage: str | None = None

    def _access_token(self) -> str:
        # Refresh a minute early. Strava may rotate the refresh token, so always
        # save what comes back.
        if self.token["expires_at"] - 60 < time.time():
            client_id, secret = client_credentials()
            new = _post_form(
                TOKEN_URL,
                {
                    "client_id": client_id,
                    "client_secret": secret,
                    "grant_type": "refresh_token",
                    "refresh_token": self.token["refresh_token"],
                },
            )
            new.setdefault("scope", self.token.get("scope"))
            self.token = new
            _save_token(new, self.token_file)
        return self.token["access_token"]

    def get(self, path: str, **params: Any) -> Any:
        query = urllib.parse.urlencode({k: v for k, v in params.items() if v is not None})
        req = urllib.request.Request(
            f"{API_URL}{path}" + (f"?{query}" if query else ""),
            headers={"Authorization": f"Bearer {self._access_token()}", "User-Agent": USER_AGENT},
        )
        self.requests += 1
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                self.rate_usage = _rate_usage(resp.headers) or self.rate_usage
                return json.load(resp)
        except urllib.error.HTTPError as e:
            detail = e.read().decode(errors="replace")
            if e.code == 429:
                raise StravaError(
                    f"Strava rate limit reached (used 15 min, day: {_rate_usage(e.headers)}). "
                    "Limits reset every 15 minutes and at midnight UTC."
                ) from e
            if e.code == 401:
                raise StravaError(f"Not authorized ({detail}). Run login again.") from e
            if e.code == 404:
                raise StravaError(f"Not found: {path}") from e
            raise StravaError(f"GET {path} failed: HTTP {e.code} {detail}") from e

    def list_activities(
        self, n: int = 30, after: datetime | None = None, before: datetime | None = None
    ) -> list[dict[str, Any]]:
        """Your latest ``n`` activities, newest first (one request per 200)."""
        items: list[dict[str, Any]] = []
        page, per_page = 1, min(200, n)  # same size on every page, so pages line up
        while len(items) < n:
            batch = self.get(
                "/athlete/activities",
                after=int(after.timestamp()) if after else None,
                before=int(before.timestamp()) if before else None,
                per_page=per_page,
                page=page,
            )
            items += batch
            if len(batch) < per_page:
                break
            page += 1
        return items[:n]

    def get_activity(self, activity_id: int) -> dict[str, Any]:
        """Ride details, including every Strava segment matched on it."""
        return self.get(f"/activities/{activity_id}", include_all_efforts="true")

    def get_streams(self, activity_id: int, keys: list[str] = STREAM_KEYS) -> dict[str, list]:
        """Per-second data by type, e.g. ``{"time": [...], "watts": [...]}``."""
        raw = self.get(f"/activities/{activity_id}/streams", keys=",".join(keys), key_by_type="true")
        if isinstance(raw, dict):
            return {k: v["data"] for k, v in raw.items() if isinstance(v, dict) and "data" in v}
        return {s["type"]: s["data"] for s in raw}


def _rate_usage(headers) -> str | None:
    # Strava has sent both names over time.
    return headers.get("X-ReadRateLimit-Usage") or headers.get("X-RateLimit-Usage")


# --------------------------------------------------------------------------
# Rides as DataFrames
# --------------------------------------------------------------------------


@dataclass
class Ride:
    id: int
    name: str
    sport_type: str
    start_time: pd.Timestamp
    info: dict[str, Any]  # the full activity details from Strava
    points: pd.DataFrame
    efforts: pd.DataFrame


def activities_frame(items: list[dict[str, Any]]) -> pd.DataFrame:
    """Activity summaries (from :meth:`StravaClient.list_activities`) as a table."""
    df = pd.DataFrame(items)
    if df.empty:
        return df
    out = pd.DataFrame(
        {
            "id": df["id"],
            "start": pd.to_datetime(df["start_date"], utc=True),
            "name": df["name"],
            "sport_type": df["sport_type"],
            "device": df.get("device_name"),
            "km": (df["distance"] / 1000).round(2),
            "moving_min": (df["moving_time"] / 60).round(1),
            "elev_m": df["total_elevation_gain"],
        }
    )
    for col, src in [("avg_w", "average_watts"), ("np_w", "weighted_average_watts"),
                     ("max_w", "max_watts"), ("kj", "kilojoules"),
                     ("avg_hr", "average_heartrate"), ("max_hr", "max_heartrate")]:  # fmt: skip
        out[col] = df[src] if src in df else np.nan
    return out


def points_frame(streams: dict[str, list], start_time: pd.Timestamp) -> pd.DataFrame:
    """Streams as one row per sample, indexed by UTC time.

    Columns: ``elapsed_s, lat, lon, ele, distance_m, speed_kmh, power, hr, cad,
    grade, moving``. Streams the ride doesn't have are NaN. Distance and speed
    are Strava's (in Zwift, the game's own values), not worked out from GPS.
    """
    if "time" not in streams:
        raise StravaError("Ride has no time stream.")
    n = len(streams["time"])

    def col(key: str) -> np.ndarray:
        data = streams.get(key)
        return np.asarray(data, dtype=float) if data is not None else np.full(n, np.nan)

    latlng = np.asarray(streams["latlng"], dtype=float).reshape(n, 2) if "latlng" in streams else np.full((n, 2), np.nan)
    elapsed = col("time")
    return pd.DataFrame(
        {
            "elapsed_s": elapsed,
            "lat": latlng[:, 0],
            "lon": latlng[:, 1],
            "ele": col("altitude"),
            "distance_m": col("distance"),
            "speed_kmh": col("velocity_smooth") * 3.6,
            "power": col("watts"),
            "hr": col("heartrate"),
            "cad": col("cadence"),
            "grade": col("grade_smooth"),
            "moving": np.asarray(streams.get("moving") or [True] * n, dtype=bool),
        },
        index=pd.DatetimeIndex(start_time + pd.to_timedelta(elapsed, unit="s"), name="time"),
    )


def efforts_frame(efforts: list[dict[str, Any]], points: pd.DataFrame | None = None) -> pd.DataFrame:
    """Segment efforts as a table, in ride order.

    ``lap`` numbers repeated passes of the same segment (1, 2, ...).
    ``start_index``/``end_index`` are row positions in the ride's points; with
    ``points`` given, ``max_power`` and ``elev_gain_m`` are filled in from them.
    """
    rows = []
    for e in efforts:
        seg = e.get("segment") or {}
        elapsed, dist = float(e["elapsed_time"]), float(e.get("distance") or np.nan)
        rows.append(
            {
                "segment_id": seg.get("id"),
                "segment": e.get("name") or seg.get("name"),
                "start_time": pd.Timestamp(e["start_date"]).tz_convert("UTC"),
                "duration_s": elapsed,
                "distance_km": dist / 1000,
                "segment_distance_km": float(seg.get("distance") or dist) / 1000,
                "avg_power": e.get("average_watts", np.nan),
                "avg_hr": e.get("average_heartrate", np.nan),
                "avg_cad": e.get("average_cadence", np.nan),
                "avg_speed_kmh": dist / elapsed * 3.6 if elapsed else np.nan,
                "avg_grade": seg.get("average_grade", np.nan),
                "pr_rank": e.get("pr_rank"),
                "start_index": e.get("start_index"),
                "end_index": e.get("end_index"),
            }
        )
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df = df.sort_values("start_time", ignore_index=True)
    df.insert(2, "lap", df.groupby("segment_id").cumcount() + 1)
    if points is not None:
        max_power, gain = [], []
        for s, e in zip(df["start_index"], df["end_index"]):
            seg = points.iloc[int(s) : int(e) + 1]
            max_power.append(seg["power"].max())
            gain.append(seg["ele"].diff().clip(lower=0).sum())
        df["max_power"], df["elev_gain_m"] = max_power, gain
    return df


def load_ride(
    activity_id: int, client: StravaClient | None = None, refresh: bool = False
) -> Ride:
    """One ride from Strava, from the local cache when it's there."""
    cache = CACHE_DIR / f"{activity_id}.json"
    if cache.exists() and not refresh:
        raw = json.loads(cache.read_text(encoding="utf-8"))
    else:
        client = client or StravaClient()
        raw = {"activity": client.get_activity(activity_id), "streams": client.get_streams(activity_id)}
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps(raw), encoding="utf-8")

    info = raw["activity"]
    start = pd.Timestamp(info["start_date"]).tz_convert("UTC")
    points = points_frame(raw["streams"], start)
    return Ride(
        id=info["id"],
        name=info.get("name", ""),
        sport_type=info.get("sport_type") or info.get("type", ""),
        start_time=start,
        info=info,
        points=points,
        efforts=efforts_frame(info.get("segment_efforts") or [], points),
    )


def load_rides(
    n: int = 30, sport_type: str | None = "VirtualRide", client: StravaClient | None = None
) -> list[Ride]:
    """Your latest rides (of ``sport_type``; None for all), oldest first."""
    client = client or StravaClient()
    items = client.list_activities(n)
    if sport_type:
        items = [a for a in items if a.get("sport_type") == sport_type]
    return [load_ride(a["id"], client) for a in reversed(items)]


RIDE_TYPES = {
    "Ride", "VirtualRide", "GravelRide", "MountainBikeRide",
    "EBikeRide", "EMountainBikeRide", "Velomobile", "Handcycle",
}  # fmt: skip
RECENT_FILE = CACHE_DIR.parent / "recent_activities.json"


def recent_rides(
    n: int = 5,
    client: StravaClient | None = None,
    max_age_s: float = 3600,
    refresh: bool = False,
    cache_file: Path = RECENT_FILE,
    now: float | None = None,
) -> pd.DataFrame:
    """Your ``n`` latest rides of any ride type, newest first, as :func:`activities_frame`.

    The activity list is cached in ``cache_file`` and fetched again (one request)
    only when it is older than ``max_age_s`` or ``refresh`` is set.
    """
    now = time.time() if now is None else now
    cached = json.loads(cache_file.read_text(encoding="utf-8")) if cache_file.exists() else None
    if refresh or cached is None or now - cached["fetched_at"] > max_age_s:
        client = client or StravaClient()
        cached = {"fetched_at": now, "items": client.list_activities(30)}
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        cache_file.write_text(json.dumps(cached), encoding="utf-8")
    items = [a for a in cached["items"] if a.get("sport_type") in RIDE_TYPES]
    df = activities_frame(items)
    if df.empty:
        return df
    return df.sort_values("start", ascending=False, ignore_index=True).head(n)


SEGMENTS_DIR = CACHE_DIR.parent / "strava_segments"


@dataclass
class SegmentPR:
    segment_id: int
    duration_s: float
    date: pd.Timestamp | None
    activity_id: int | None


def segment_pr(
    segment_id: int,
    client: StravaClient | None = None,
    max_age_s: float = 7 * 24 * 3600,
    refresh: bool = False,
    cache_dir: Path = SEGMENTS_DIR,
    now: float | None = None,
) -> SegmentPR | None:
    """Your all-time PR on a segment, from Strava's segment details (1 request).

    The details are cached in ``cache_dir/<segment_id>.json`` and fetched again
    only when older than ``max_age_s`` or ``refresh`` is set. None if you have no
    PR on the segment.
    """
    now = time.time() if now is None else now
    cache = Path(cache_dir) / f"{segment_id}.json"
    if cache.exists() and not refresh and now - cache.stat().st_mtime <= max_age_s:
        details = json.loads(cache.read_text(encoding="utf-8"))
    else:
        client = client or StravaClient()
        details = client.get(f"/segments/{segment_id}")
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps(details), encoding="utf-8")
        os.utime(cache, (now, now))
    stats = details.get("athlete_segment_stats") or {}
    if not stats.get("pr_elapsed_time"):
        return None
    return SegmentPR(
        segment_id=int(segment_id),
        duration_s=float(stats["pr_elapsed_time"]),
        date=pd.Timestamp(stats["pr_date"]) if stats.get("pr_date") else None,
        activity_id=int(stats["pr_activity_id"]) if stats.get("pr_activity_id") else None,
    )


def best_effort_between(
    segment_id: int,
    start: pd.Timestamp,
    end: pd.Timestamp,
    exclude_activity: int | None = None,
    client: StravaClient | None = None,
    cache_dir: Path = SEGMENTS_DIR,
) -> SegmentPR | None:
    """Your fastest effort on a segment from ``start`` to ``end`` (local times), e.g. the 90 days before a ride.

    Uses Strava's segment efforts list, filtered by date (subscription only;
    1 request per 200 efforts). The window lies in the past, so its answer
    can't change: it is cached in ``cache_dir/<segment_id>_<start>_<end>.json``
    and never fetched again. Efforts on ``exclude_activity`` are skipped. None
    if there are none.
    """
    fmt = "%Y-%m-%dT%H%M%S"
    cache = Path(cache_dir) / f"{segment_id}_{start:{fmt}}_{end:{fmt}}.json"
    if cache.exists():
        efforts = json.loads(cache.read_text(encoding="utf-8"))
    else:
        client = client or StravaClient()
        efforts, page = [], 1
        while True:
            batch = client.get(
                "/segment_efforts", segment_id=segment_id, per_page=200, page=page,
                start_date_local=f"{start:%Y-%m-%dT%H:%M:%S}", end_date_local=f"{end:%Y-%m-%dT%H:%M:%S}",
            )  # fmt: skip
            efforts += batch
            if len(batch) < 200:
                break
            page += 1
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps(efforts), encoding="utf-8")
    efforts = [e for e in efforts if (e.get("activity") or {}).get("id") != exclude_activity]
    if not efforts:
        return None
    best = min(efforts, key=lambda e: e["elapsed_time"])
    return SegmentPR(
        segment_id=int(segment_id),
        duration_s=float(best["elapsed_time"]),
        date=pd.Timestamp(best["start_date"]) if best.get("start_date") else None,
        activity_id=int(best["activity"]["id"]),
    )


def cached_segment_efforts(segment_id: int, cache_dir: Path = CACHE_DIR) -> pd.DataFrame:
    """Every effort on one segment in the downloaded rides, fastest first (no API calls).

    Columns: ``activity_id, ride, start_time, lap, duration_s, start_index, end_index``.
    """
    rows = []
    for path in Path(cache_dir).glob("*.json"):
        if not path.stem.isdigit():
            continue
        info = json.loads(path.read_text(encoding="utf-8"))["activity"]
        efforts = efforts_frame(info.get("segment_efforts") or [])
        if efforts.empty:
            continue
        mine = efforts[efforts["segment_id"] == segment_id]
        for e in mine.itertuples():
            rows.append(
                {
                    "activity_id": int(info["id"]),
                    "ride": info.get("name", ""),
                    "start_time": e.start_time,
                    "lap": int(e.lap),
                    "duration_s": float(e.duration_s),
                    "start_index": int(e.start_index),
                    "end_index": int(e.end_index),
                }
            )
    cols = ["activity_id", "ride", "start_time", "lap", "duration_s", "start_index", "end_index"]
    df = pd.DataFrame(rows, columns=cols)
    return df.sort_values(["duration_s", "start_time"], ignore_index=True)


def cached_rides(cache_dir: Path = CACHE_DIR) -> pd.DataFrame:
    """Rides already downloaded to ``cache_dir``, newest first (no API calls)."""
    rows = []
    for path in cache_dir.glob("*.json"):
        if not path.stem.isdigit():
            continue
        info = json.loads(path.read_text(encoding="utf-8"))["activity"]
        rows.append(info)
    df = activities_frame(rows)
    if df.empty:
        return df
    return df.sort_values("start", ascending=False, ignore_index=True)


# --------------------------------------------------------------------------
# Command line
# --------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Load rides from the Strava API.")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("login", help="approve access in the browser and save tokens")
    p_list = sub.add_parser("list", help="list your latest activities")
    p_list.add_argument("-n", type=int, default=20, help="how many to fetch (default 20)")
    p_list.add_argument("--type", help="only this sport type, e.g. VirtualRide")
    p_load = sub.add_parser("load", help="load rides (cached in data/strava/) and summarize them")
    p_load.add_argument("ids", type=int, nargs="+", help="activity id(s), from 'list' or the URL")
    p_load.add_argument("--refresh", action="store_true", help="fetch again even if cached")
    args = parser.parse_args(argv)

    pd.set_option("display.width", 200)
    try:
        if args.command == "login":
            login()
            return
        client = StravaClient()
        if args.command == "list":
            df = activities_frame(client.list_activities(args.n))
            if args.type and not df.empty:
                df = df[df["sport_type"] == args.type]
            if df.empty:
                print("No activities found.")
            else:
                df["start"] = df["start"].dt.strftime("%Y-%m-%d %H:%M")
                print(df.to_string(index=False))
        else:
            for activity_id in args.ids:
                ride = load_ride(activity_id, client, refresh=args.refresh)
                p = ride.points
                print(
                    f"{ride.start_time:%Y-%m-%d %H:%M}  {ride.name} ({ride.id}): "
                    f"{len(p)} points, {p['distance_m'].iloc[-1] / 1000:.1f} km, "
                    f"{p['elapsed_s'].iloc[-1] / 60:.0f} min, avg {p['power'].mean():.0f} W, "
                    f"{len(ride.efforts)} segment efforts"
                )
        if client.requests:
            print(f"\n{client.requests} API request(s); Strava usage (15 min, day): {client.rate_usage}")
    except StravaError as e:
        parser.exit(1, f"Error: {e}\n")


if __name__ == "__main__":
    main()
