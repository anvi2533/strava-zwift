"""Strava/Zwift ride explorer. Run with: uv run streamlit run app.py"""

from __future__ import annotations

import urllib.error

import pandas as pd
import streamlit as st

from strava_zwift.maps import ride_figure, world_maps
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


def show_ride(ride: Ride) -> None:
    p = ride.points
    fig, background = ride_figure(p, ride.sport_type, world_maps())
    st.subheader(ride.name)
    st.caption(f"{ride.start_time.tz_convert(None):%Y-%m-%d %H:%M} UTC · {ride.sport_type} · map: {background}")
    km = p["distance_m"].iloc[-1] / 1000
    moving_s = ride.info.get("moving_time") or p["elapsed_s"].iloc[-1]
    cols = st.columns(3)
    cols[0].metric("Distance", f"{km:.1f} km")
    cols[1].metric("Moving time", f"{moving_s // 3600:.0f}:{moving_s % 3600 // 60:02.0f} h")
    cols[2].metric("Avg speed", f"{km / (moving_s / 3600):.1f} km/h")
    st.plotly_chart(fig, width="stretch", config={"scrollZoom": True})


activity_id = pick_ride()
if activity_id:
    try:
        show_ride(get_ride(activity_id))
    except (StravaError, urllib.error.URLError) as e:
        st.error(f"Couldn't load ride {activity_id}: {e}")
else:
    st.info("Choose a ride in the sidebar.")
