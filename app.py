"""Strava/Zwift ride explorer. Run with: uv run streamlit run app.py"""

from __future__ import annotations

import urllib.error

import pandas as pd
import streamlit as st

from strava_zwift.maps import Highlight, choose_background, ride_figure, world_maps
from strava_zwift.charts import effort_time_figure
from strava_zwift.segments import (
    average_curve,
    effort_curves,
    format_duration,
    segment_efforts,
    segments_table,
)
from strava_zwift.strava_api import Ride, StravaError, cached_rides, load_ride, recent_rides

OTHER = "Other ride…"

st.set_page_config(page_title="Strava Zwift", layout="wide")


@st.cache_data(show_spinner="Loading ride…")
def get_ride(activity_id: int) -> Ride:
    return load_ride(activity_id)


@st.cache_data(ttl=3600, show_spinner="Fetching recent rides…")
def get_recent(refresh_token: int) -> pd.DataFrame:
    # refresh_token only busts Streamlit's cache when the Refresh button is pressed.
    return recent_rides(5, refresh=refresh_token > 0)


def label(row) -> str:
    return f"{row.start:%Y-%m-%d} · {row.name} · {row.km:.1f} km"


def pick_ride() -> int | None:
    st.sidebar.header("Ride")
    if st.sidebar.button("Refresh list", help="Fetch the latest rides from Strava (1 API call)"):
        st.session_state["refresh"] = st.session_state.get("refresh", 0) + 1
    try:
        recent = get_recent(st.session_state.get("refresh", 0))
    except (StravaError, urllib.error.URLError) as e:
        st.sidebar.warning(f"Couldn't reach Strava, showing downloaded rides instead. ({e})")
        recent = cached_rides().head(5)

    options = {label(r): int(r.id) for r in recent.itertuples()}
    choice = st.sidebar.selectbox("Recent rides", [*options, OTHER], index=0)
    if choice != OTHER:
        return options[choice]

    source = st.sidebar.radio("Pick from", ["Downloaded rides", "Activity ID"], horizontal=True)
    if source == "Downloaded rides":
        cached = cached_rides()
        if cached.empty:
            st.sidebar.info("No rides downloaded yet.")
            return None
        downloaded = {label(r): int(r.id) for r in cached.itertuples()}
        return downloaded[st.sidebar.selectbox("Downloaded rides", list(downloaded))]
    activity_id = st.sidebar.number_input("Strava activity ID", min_value=0, step=1, value=0, format="%d")
    st.sidebar.caption("Downloading a new ride costs 2 API calls.")
    return int(activity_id) or None


def pick_segment(ride: Ride) -> int | None:
    segs = segments_table(ride.efforts)
    if segs.empty:
        st.info("No Strava segments on this ride.")
        return None
    labels = {
        f"{r.segment} · {r.distance_km:.2f} km · {r.efforts} effort{'s' if r.efforts > 1 else ''}": int(r.segment_id)
        for r in segs.itertuples()
    }
    choice = st.selectbox(f"Segment ({len(segs)} on this ride)", list(labels), key=f"segment_{ride.id}")
    return labels[choice]


def segment_highlights(ride: Ride, selected_id: int | None) -> list[Highlight]:
    """Every segment effort to mark on the map.

    Segments covering most of the ride (e.g. a whole Zwift route) are marked
    only when selected; otherwise they would hide the shorter segments.
    """
    p, e = ride.points, ride.efforts
    if e.empty:
        return []
    ride_km = p["distance_m"].iloc[-1] / 1000
    lat, lon = p["lat"].to_numpy(), p["lon"].to_numpy()
    return [
        Highlight(
            name=f"{row.segment} (effort {row.lap})",
            lat=lat[int(row.start_index) : int(row.end_index) + 1],
            lon=lon[int(row.start_index) : int(row.end_index) + 1],
            selected=row.segment_id == selected_id,
        )
        for row in e.itertuples()
        if row.segment_id == selected_id or row.distance_km < 0.8 * ride_km
    ]


def show_efforts(ride: Ride, segment_id: int) -> None:
    efforts = segment_efforts(ride.efforts, segment_id, ride.points)
    name = ride.efforts.loc[ride.efforts["segment_id"] == segment_id, "segment"].iloc[0]
    st.markdown(f"**{name}**: {len(efforts)} effort{'s' if len(efforts) > 1 else ''} on this ride")
    table = pd.DataFrame(
        {
            "Effort": efforts["effort"],
            "Time": efforts["duration_s"].map(format_duration),
            "Avg speed (km/h)": efforts["avg_speed_kmh"].round(1),
            "Starts at (km)": efforts["start_km"].round(2),
            "Starts at (ride time)": efforts["start_ride_s"].map(format_duration),
            "PR rank": efforts["pr_rank"].fillna("–"),
        }
    )
    st.dataframe(table, hide_index=True, width="stretch")

    curves = effort_curves(ride.efforts, segment_id, ride.points)
    if len(efforts) > 1:
        view = st.segmented_control(
            "Show", ["All efforts", "Average"], default="All efforts", key=f"view_{ride.id}_{segment_id}"
        )
        if view == "Average":
            avg = average_curve(curves)
            st.caption(f"Average of {len(efforts)} efforts, lined up every 10 m: {format_duration(avg.iloc[-1])}")
            curves = avg
    st.plotly_chart(effort_time_figure(curves), width="stretch")


def show_ride(ride: Ride) -> None:
    p = ride.points
    st.subheader(ride.name)
    world = choose_background(p, ride.sport_type, world_maps())
    background = world.world.title() if world else "OpenStreetMap"
    st.caption(f"{ride.start_time.tz_convert(None):%Y-%m-%d %H:%M} UTC · {ride.sport_type} · map: {background}")
    km = p["distance_m"].iloc[-1] / 1000
    moving_s = ride.info.get("moving_time") or p["elapsed_s"].iloc[-1]
    cols = st.columns(3)
    cols[0].metric("Distance", f"{km:.1f} km")
    cols[1].metric("Moving time", f"{moving_s // 3600:.0f}:{moving_s % 3600 // 60:02.0f} h")
    cols[2].metric("Avg speed", f"{km / (moving_s / 3600):.1f} km/h")

    segment_id = pick_segment(ride)
    fig, _ = ride_figure(p, ride.sport_type, world_maps(), segment_highlights(ride, segment_id))
    st.plotly_chart(fig, width="stretch", config={"scrollZoom": True})
    if segment_id is not None:
        show_efforts(ride, segment_id)


activity_id = pick_ride()
if activity_id:
    try:
        show_ride(get_ride(activity_id))
    except (StravaError, urllib.error.URLError) as e:
        st.error(f"Couldn't load ride {activity_id}: {e}")
else:
    st.info("Choose a ride in the sidebar.")
