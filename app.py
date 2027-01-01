"""Strava/Zwift ride explorer. Run with: uv run streamlit run app.py"""

from __future__ import annotations

import urllib.error

import pandas as pd
import streamlit as st

from strava_zwift.analysis import METRICS, best_average_ride, ride_lines, section_summary, time_gap
from strava_zwift.charts import analysis_figure, parts_profile_figure
from strava_zwift.maps import Highlight, choose_background, ride_figure, world_maps
from strava_zwift.segments import (
    choose_reference,
    cut_effort,
    find_effort,
    format_duration,
    format_gap,
    previous_rides,
    ride_overview,
    segment_efforts,
    segments_table,
)
from strava_zwift.strava_api import (
    Ride,
    StravaError,
    best_effort_between,
    cached_rides,
    cached_segment_efforts,
    load_ride,
    recent_rides,
    segment_pr,
)
from strava_zwift.terrain import elevation_profile, terrain_parts

OTHER = "Other ride…"
NO_SPLIT, SECTIONS = "No split", "Sections"
EFFORT, AVERAGE = "Effort", "Average"
PR, PR90 = "PR", "90-day PR"
SHORT = {"speed_kmh": "Speed", "power": "Power", "hr": "HR", "cad": "Cadence", "gap_s": "Time gap"}
UNITS = {"speed_kmh": ("km/h", 1), "power": ("W", 0), "hr": ("bpm", 0), "cad": ("rpm", 0)}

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


def pick_comparison() -> None:
    """Sidebar: the baseline and how many recent rides to compare with."""
    st.sidebar.header("Compare with")
    st.sidebar.segmented_control(
        "Baseline", [PR, PR90], default=PR, key="baseline",
        help="Effort: your PR effort, or your best effort in the 90 days before this ride (1 API call, once). "
             "Average: the downloaded ride with the best average, of all time or in those 90 days.",
    )  # fmt: skip
    st.sidebar.slider(
        "Recent rides", 0, 10, 0, key="recent_k",
        help="Add your most recent downloaded rides on the segment before this one: "
             "every effort under Effort, each ride's average under Average.",
    )  # fmt: skip


def show_overview(ride: Ride) -> tuple[pd.DataFrame, int | None]:
    """Every segment against its default reference; ticking a row selects that segment.

    Returns the overview and the selected segment id (None when no row is ticked).
    """
    if ride.efforts.empty:
        st.info("No Strava segments on this ride.")
        return ride_overview(ride.efforts, {}), None
    refs = {sid: default_reference(sid, warn=False) for sid in segments_table(ride.efforts)["segment_id"]}
    ov = ride_overview(ride.efforts, {sid: r["duration_s"] for sid, r in refs.items() if r})
    kinds = {"pr": "PR", "best": "Best downloaded"}
    table = pd.DataFrame(
        {
            "Segment": ov["segment"],
            "Efforts": ov["efforts"],
            "My time": ov["my_s"].map(format_duration),
            "Best": ov["best_s"].map(format_duration),
            "Reference": [
                f"{format_duration(r['duration_s'])} ({kinds[r['kind']]})" if r else "–"
                for r in (refs.get(sid) for sid in ov["segment_id"])
            ],
            "Gap (s)": ov["gap_s"].round(1),
            "Gap (%)": ov["gap_pct"].round(1),
        }
    )
    st.markdown("#### Segments on this ride")
    st.caption(
        "My time is the average when you rode a segment more than once. "
        "Gap: seconds behind the reference (negative: ahead). The first segment opens by default; tick a row to open another; "
        "click a column header to sort."
    )
    event = st.dataframe(
        table, hide_index=True, width="stretch", on_select="rerun", selection_mode="single-row",
        key=f"overview_{ride.id}", height=35 * (len(table) + 1) + 3,
        selection_default={"selection": {"rows": [0]}},  # the first segment is ticked when the ride opens
        column_config={
            "Gap (s)": st.column_config.NumberColumn(format="%+.1f"),
            "Gap (%)": st.column_config.NumberColumn(format="%+.1f%%"),
        },
    )  # fmt: skip
    rows = event.selection.rows if event else []
    # Row positions refer to the original order, so sorting in the table doesn't change them.
    return ov, (int(ov["segment_id"].iloc[rows[0]]) if rows else None)


def segment_highlights(ride: Ride, selected_id: int | None, overview: pd.DataFrame) -> list[Highlight]:
    """The selected segment's efforts to mark on the map, with its gap to the reference in the hover text."""
    p, e = ride.points, ride.efforts
    if e.empty or selected_id is None:
        return []
    gaps = overview.set_index("segment_id")
    lat, lon = p["lat"].to_numpy(), p["lon"].to_numpy()
    out = []
    for row in e[e["segment_id"] == selected_id].itertuples():
        g = gaps.loc[row.segment_id] if row.segment_id in gaps.index else None
        has_gap = g is not None and not pd.isna(g["gap_s"])
        hover = f"{row.segment} (effort {row.lap})"
        if has_gap:
            hover += f"<br>Gap to reference: {format_gap(g['gap_s'])} ({g['gap_pct']:+.1f}%)"
        out.append(
            Highlight(
                name=f"{row.segment} (effort {row.lap})",
                lat=lat[int(row.start_index) : int(row.end_index) + 1],
                lon=lon[int(row.start_index) : int(row.end_index) + 1],
                selected=True,
                hover=hover,
            )
        )
    return out


def show_segment(ride: Ride, segment_id: int) -> None:
    """The segment info table, then the segment analysis below it."""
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
            "PR rank": efforts["pr_rank"].map(format_whole),
            "HR start (bpm)": efforts["hr_start"].map(format_whole),
            "HR end (bpm)": efforts["hr_end"].map(format_whole),
        }
    )
    st.dataframe(table, hide_index=True, width="stretch")
    show_analysis(ride, segment_id)


def format_whole(value: float) -> str:
    return "–" if pd.isna(value) else f"{value:.0f}"


def default_reference(segment_id: int, warn: bool = True) -> dict | None:
    """The PR on the segment, or the best downloaded effort if there's no (faster) PR."""
    try:
        pr = segment_pr(segment_id)
    except (StravaError, urllib.error.URLError) as e:
        if warn:
            st.warning(f"Couldn't get your PR from Strava; using your best downloaded effort. ({e})")
        pr = None
    return choose_reference(pr, cached_segment_efforts(segment_id))


def ninety_days(ride: Ride) -> tuple[pd.Timestamp, pd.Timestamp]:
    """The 90 days before the ride, in local time (for Strava's date filter)."""
    local = ride.info.get("start_date_local")
    end = pd.Timestamp(local).tz_localize(None) if local else ride.start_time.tz_convert(None)
    return end - pd.Timedelta(days=90), end


def find_baseline(ride: Ride, segment_id: int, average: bool, kind: str) -> tuple[dict | None, str]:
    """The baseline's ride, efforts and label, or None and the reason.

    Under "Effort": the PR effort, or the best effort in the 90 days before the ride.
    Under "Average": the downloaded ride with the best average, of all time or in those 90 days.
    """
    cached = cached_segment_efforts(segment_id)
    utc_start = ride.start_time
    window = (utc_start - pd.Timedelta(days=90), utc_start)
    if average:
        best = best_average_ride(cached, *window) if kind == PR90 else best_average_ride(cached)
        if best is None:
            return None, ("No downloaded ride on this segment in the 90 days before this ride."
                          if kind == PR90 else "No downloaded ride on this segment.")
        other = get_ride(int(best.activity_id))
        laps = f"average of {best.laps}" if best.laps > 1 else "1 effort"
        label = f"{'Best 90-day' if kind == PR90 else 'Best'} ride average · {best.start_time:%Y-%m-%d} · {laps}"
        return {"ride": other, "efforts": other.efforts[other.efforts["segment_id"] == segment_id], "label": label}, ""

    if kind == PR90:
        try:
            pr = best_effort_between(segment_id, *ninety_days(ride), exclude_activity=ride.id)
        except (StravaError, urllib.error.URLError) as e:
            st.warning(f"Couldn't get your 90-day PR from Strava; using your downloaded rides. ({e})")
            pr = None
        in_window = cached[(cached["start_time"] >= window[0]) & (cached["start_time"] < window[1])]
        ref = choose_reference(pr, in_window)
        if ref is None:
            return None, "No effort on this segment in the 90 days before this ride."
        title = "90-day PR effort"
    else:
        ref = default_reference(segment_id)
        if ref is None:
            return None, "No PR or downloaded effort on this segment."
        title = "PR effort" if ref["kind"] == "pr" else "Best downloaded effort"
    try:
        other = get_ride(ref["activity_id"])  # 2 API calls if not downloaded yet, once
    except (StravaError, urllib.error.URLError) as e:
        return None, f"Couldn't load the baseline ride: {e}"
    e = other.efforts
    if ref["start_index"] is not None:
        row = e[(e["segment_id"] == segment_id) & (e["start_index"] == ref["start_index"])]
    else:
        found = find_effort(e, segment_id, ref["duration_s"])
        row = e[(e["segment_id"] == segment_id) & (e["start_index"] == found.start_index)]
    date = f" · {ref['date']:%Y-%m-%d}" if ref.get("date") is not None else ""
    return {"ride": other, "efforts": row, "label": f"{title}{date} · {format_duration(ref['duration_s'])}"}, ""


def recent_lines(ride: Ride, segment_id: int, k: int) -> list[tuple[Ride, pd.DataFrame, str]]:
    """The k most recent downloaded rides on the segment before this one: (ride, its efforts, label)."""
    if k == 0:
        return []
    out, seen = [], {}
    for r in previous_rides(cached_segment_efforts(segment_id), before=ride.start_time, n=k).itertuples():
        other = get_ride(int(r.activity_id))  # downloaded already, so no API call
        label = f"{r.start_time:%d %b}"
        seen[label] = seen.get(label, 0) + 1
        if seen[label] > 1:
            label += f" ({seen[label]})"
        out.append((other, other.efforts[other.efforts["segment_id"] == segment_id], label))
    return out


def summary_line(name: str, current: pd.DataFrame, baseline: pd.Series | None, a: float, b: float, metric: str) -> str:
    """One line above a chart: this ride's number for the section against the baseline's."""
    gap = metric == "gap_s"
    mine = float(section_summary(current, a, b, gap).mean())  # several efforts: their mean
    if gap:
        side = "behind" if mine > 0 else "ahead of"
        return f"**{name}** · this ride {abs(mine):.1f} s {side} the baseline at the end"
    unit, dp = UNITS[metric]
    text = f"**{name}** · this ride {mine:.{dp}f} {unit}"
    if baseline is not None:
        base = float(section_summary(baseline.to_frame(), a, b).iloc[0])
        text += f", baseline {base:.{dp}f} ({mine - base:+.{dp}f})"
    return text


def segment_parts(ride: Ride, segment_id: int) -> tuple[pd.DataFrame, dict, float]:
    """The selected segment's first effort in this ride, its terrain sections and its length (m)."""
    e = ride.efforts[ride.efforts["segment_id"] == segment_id].sort_values("start_index")
    length_m = float(e["segment_distance_km"].iloc[0]) * 1000
    seg = cut_effort(ride.points, e["start_index"].iloc[0], e["end_index"].iloc[0])
    return seg, terrain_parts(seg, length_m), length_m


def show_profile(ride: Ride, segment_id: int) -> None:
    """The segment's elevation and grade, shaded into the suggested terrain sections."""
    seg, parts, length_m = segment_parts(ride, segment_id)
    profile = elevation_profile(seg, length_m)
    if profile.empty:
        return
    st.plotly_chart(parts_profile_figure(profile, parts), width="stretch")
    st.caption("This segment's profile from this ride, cut where the grade changes most. "
               "Dotted purple: the grade, averaged over 50 m (right axis).")  # fmt: skip


def show_analysis(ride: Ride, segment_id: int) -> None:
    """The chosen metric from 300 m before to 300 m after the segment, or the chosen section."""
    st.markdown("#### Segment analysis")
    e = ride.efforts[ride.efforts["segment_id"] == segment_id].sort_values("start_index")
    length_m = float(e["segment_distance_km"].iloc[0]) * 1000
    cols = st.columns(2)
    split = cols[0].segmented_control("Split", [NO_SPLIT, SECTIONS], default=NO_SPLIT, key="split") or NO_SPLIT
    average = True
    if len(e) > 1:
        mode = cols[1].segmented_control(
            "Show", [EFFORT, AVERAGE], default=AVERAGE, key="mode",
            help="Average: the mean of this ride's efforts. Effort: every effort, one line each.",
        ) or AVERAGE  # fmt: skip
        average = mode == AVERAGE
    metric = st.segmented_control(
        "Metric", list(METRICS), default="speed_kmh", key="metric", format_func=SHORT.get,
    ) or "speed_kmh"  # fmt: skip

    if split == SECTIONS:
        _, parts, _ = segment_parts(ride, segment_id)
        names = list(parts)
        chosen = st.segmented_control(
            "Section", names, default=names[0], key=f"section_{segment_id}_{len(parts)}",
        ) or names[0]  # fmt: skip
        sections = {chosen: parts[chosen]}
    else:
        sections = {"Whole segment": (0.0, length_m)}

    kind = st.session_state.get("baseline") or PR
    baseline, why = find_baseline(ride, segment_id, average, kind)
    if baseline is None:
        st.caption(f"No baseline: {why}")
    recent = recent_lines(ride, segment_id, st.session_state.get("recent_k", 0))
    if metric == "gap_s" and baseline is None:
        st.info("Time gap needs a baseline.")
        return

    for name, (a, b) in sections.items():
        cur = ride_lines(ride.points, e, length_m, a, b, average, "This ride")
        base = None
        if baseline is not None:
            lines = ride_lines(baseline["ride"].points, baseline["efforts"], length_m, a, b, True, "baseline")
            base = {col: df.iloc[:, 0].rename(baseline["label"]) for col, df in lines.items()}
        rec = [ride_lines(r.points, re, length_m, a, b, average, label) for r, re, label in recent]
        if metric == "gap_s":
            current = time_gap(cur["time_s"], base["time_s"])
            others = time_gap(pd.concat([r["time_s"] for r in rec], axis=1), base["time_s"]) if rec else None
            base_line = None
        else:
            current = cur[metric]
            others = pd.concat([r[metric] for r in rec], axis=1) if rec else None
            base_line = base[metric] if base else None
        st.markdown(summary_line(name, current, base_line, a, b, metric))
        fig = analysis_figure(current, base_line, others, a, b, METRICS[metric], gap=metric == "gap_s",
                              height=360)  # fmt: skip
        st.plotly_chart(fig, width="stretch", key=f"analysis_{name}")
    st.caption(
        "Shaded: the segment or section, with 300 m either side. Distance counts from each effort's own start line. "
        "Power and cadence are smoothed over 5 s; heart-rate dropouts are skipped. "
        "Time gap: seconds behind the baseline since the start of the section (negative: ahead)."
    )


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

    overview, segment_id = show_overview(ride)
    if st.toggle("Show map", value=False, key="show_map"):  # the key keeps the choice across rides and segments
        fig, _ = ride_figure(p, ride.sport_type, world_maps(), segment_highlights(ride, segment_id, overview))
        st.plotly_chart(fig, width="stretch", config={"scrollZoom": True})
        st.caption("The selected segment is orange, with a dot at each end. Hover it for its gap to the reference.")
    show_profile_on = st.toggle("Show segment profile", value=False, key="show_profile")
    if segment_id is not None:
        if show_profile_on:
            show_profile(ride, segment_id)
        show_segment(ride, segment_id)
    elif not overview.empty:
        st.info("Tick a segment in the table above to analyse it.")


activity_id = pick_ride()
pick_comparison()
if activity_id:
    try:
        show_ride(get_ride(activity_id))
    except (StravaError, urllib.error.URLError) as e:
        st.error(f"Couldn't load ride {activity_id}: {e}")
else:
    st.info("Choose a ride in the sidebar.")
