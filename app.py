"""Strava/Zwift ride explorer. Run with: uv run streamlit run app.py"""

from __future__ import annotations

import urllib.error

import numpy as np
import pandas as pd
import streamlit as st

from strava_zwift.maps import Highlight, choose_background, gap_color, ride_figure, world_maps
from strava_zwift.charts import (
    across_rides_figure,
    effort_time_figure,
    gap_figure,
    part_focus_figure,
    parts_profile_figure,
    ride_labels,
)
from strava_zwift.power import (
    FOCUS_METRICS,
    average_focus,
    elevation_profile,
    focus_margin,
    part_focus,
    per_kg,
    ride_fade,
    ride_means,
    rides_power_table,
    terrain_parts,
)
from strava_zwift.segments import (
    average_by_ride,
    average_curve,
    choose_reference,
    cut_effort,
    effort_curves,
    find_effort,
    format_duration,
    format_gap,
    hr_summary,
    previous_rides,
    resample_effort,
    ride_overview,
    segment_efforts,
    segments_table,
    time_gap,
    worst_stretches,
)
from strava_zwift.strava_api import (
    Ride,
    StravaError,
    cached_rides,
    cached_segment_efforts,
    load_ride,
    recent_rides,
    segment_pr,
)

OTHER = "Other ride…"
EFFORTS = "Efforts"
RIDES = "Ride"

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


def pick_weight() -> None:
    st.sidebar.number_input(
        "Rider weight (kg)", min_value=30.0, max_value=200.0, value=75.0, step=0.5, key="weight_kg",
        help="Used for W/kg. Strava doesn't include weight in the ride data.",
    )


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
        "Gap: seconds behind the reference (negative: ahead). Tick a row to open that segment; "
        "click a column header to sort."
    )
    event = st.dataframe(
        table, hide_index=True, width="stretch", on_select="rerun", selection_mode="single-row",
        key=f"overview_{ride.id}", height=35 * (len(table) + 1) + 3,
        column_config={
            "Gap (s)": st.column_config.NumberColumn(format="%+.1f"),
            "Gap (%)": st.column_config.NumberColumn(format="%+.1f%%"),
        },
    )  # fmt: skip
    rows = event.selection.rows if event else []
    # Row positions refer to the original order, so sorting in the table doesn't change them.
    return ov, (int(ov["segment_id"].iloc[rows[0]]) if rows else None)


def segment_highlights(ride: Ride, selected_id: int | None, overview: pd.DataFrame) -> list[Highlight]:
    """Every segment effort to mark on the map, coloured by the segment's gap to its reference.

    Segments covering most of the ride (e.g. a whole Zwift route) are marked
    only when selected; otherwise they would hide the shorter segments.
    """
    p, e = ride.points, ride.efforts
    if e.empty:
        return []
    gaps = overview.set_index("segment_id")
    ride_km = p["distance_m"].iloc[-1] / 1000
    lat, lon = p["lat"].to_numpy(), p["lon"].to_numpy()
    out = []
    for row in e.itertuples():
        if row.segment_id != selected_id and row.distance_km >= 0.8 * ride_km:
            continue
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
                selected=row.segment_id == selected_id,
                color=gap_color(g["gap_pct"] if has_gap else np.nan),
                hover=hover,
            )
        )
    return out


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
            "HR start (bpm)": efforts["hr_start"].map(format_bpm),
            "HR end (bpm)": efforts["hr_end"].map(format_bpm),
        }
    )
    st.dataframe(table, hide_index=True, width="stretch")

    curves = effort_curves(ride.efforts, segment_id, ride.points)
    average = False
    if len(efforts) > 1:
        view = st.segmented_control(
            "Show", [EFFORTS, RIDES], default=EFFORTS, key=f"view_{ride.id}_{segment_id}",
            help="Efforts: each effort on its own. Rides: each ride's efforts averaged into one.",
        )
        if view == RIDES:
            average = True
            avg = average_curve(curves)
            st.caption(f"Average of {len(efforts)} efforts, lined up every 10 m: {format_duration(avg.iloc[-1])}")
            curves = avg
    previous, previous_hr = None, None
    if st.checkbox("Show my 3 previous rides", key="show_previous",
                   help="Your 3 most recent downloaded rides on this segment before this one, as dashed lines: "
                        "each ride's average in Rides mode, otherwise its best effort."):  # fmt: skip
        previous, previous_hr = previous_curves(ride, segment_id, average)
        if previous is None:
            st.caption("No earlier downloaded rides on this segment.")
    st.plotly_chart(effort_time_figure(curves, previous), width="stretch")
    show_hr(hr_summary(efforts, average), previous_hr)
    show_comparison(ride, segment_id, curves, average, previous)
    parts = show_across_rides(ride, segment_id, average)
    show_part_focus(ride, segment_id, parts, average)


def format_bpm(bpm: float) -> str:
    return "–" if pd.isna(bpm) else f"{bpm:.0f}"


def show_hr(current: pd.DataFrame, previous: pd.DataFrame | None) -> None:
    """Heart rate at the start and end, for the same lines as the chart above."""
    rows = pd.concat([current, previous]) if previous is not None else current
    st.markdown("##### Heart rate")
    st.dataframe(
        pd.DataFrame(
            {
                "": rows["name"],
                "HR start (bpm)": rows["hr_start"].map(format_bpm),
                "HR end (bpm)": rows["hr_end"].map(format_bpm),
                "Rise (bpm)": rows["hr_rise"].map(lambda v: "–" if pd.isna(v) else f"{v:+.0f}"),
            }
        ),
        hide_index=True, width="stretch",
    )  # fmt: skip
    st.caption("Heart rate when the effort starts and finishes. In Rides mode, the mean over the efforts.")


def previous_curves(ride: Ride, segment_id: int, average: bool) -> tuple[pd.DataFrame | None, pd.DataFrame | None]:
    """The 3 previous rides on the segment, newest first: each ride's average, or its best effort.

    Returns their curves (one column per ride) and their heart rate at start and end.
    """
    prev = previous_rides(cached_segment_efforts(segment_id), before=ride.start_time)
    if prev.empty:
        return None, None
    columns, hr_rows = {}, []
    for r in prev.itertuples():
        other = get_ride(r.activity_id)  # downloaded already, so no API call
        other_efforts = segment_efforts(other.efforts, segment_id, other.points)
        if average:
            name = f"{r.start_time:%d %b} average" if r.laps > 1 else f"{r.start_time:%d %b}"
            columns[name] = average_curve(effort_curves(other.efforts, segment_id, other.points))
            hr = hr_summary(other_efforts, average=True)
        else:
            name = f"{r.start_time:%d %b} best" if r.laps > 1 else f"{r.start_time:%d %b}"
            e = other.efforts
            row = next(e[(e["segment_id"] == segment_id) & (e["start_index"] == r.best_start_index)].itertuples())
            length_m = float(row.segment_distance_km) * 1000
            columns[name] = resample_effort(cut_effort(other.points, row.start_index, row.end_index), length_m)
            best = other_efforts[other_efforts["start_index"] == r.best_start_index]
            hr = hr_summary(best, average=True)  # a single effort: its own start and end
        hr_rows.append(hr.assign(name=name))
    return pd.DataFrame(columns), pd.concat(hr_rows, ignore_index=True)


def default_reference(segment_id: int, warn: bool = True) -> dict | None:
    """The PR on the segment, or the best downloaded effort if there's no (faster) PR."""
    try:
        pr = segment_pr(segment_id)
    except (StravaError, urllib.error.URLError) as e:
        if warn:
            st.warning(f"Couldn't get your PR from Strava; using your best downloaded effort. ({e})")
        pr = None
    return choose_reference(pr, cached_segment_efforts(segment_id))


def reference_options(segment_id: int) -> list[dict]:
    """Reference efforts to compare with: the default (PR) first, then every downloaded effort."""
    first = default_reference(segment_id)
    options = [first] if first else []
    skipped = first is None
    for e in cached_segment_efforts(segment_id).itertuples():
        same_as_first = first and int(e.activity_id) == first["activity_id"] and (
            int(e.start_index) == first["start_index"]
            if first["start_index"] is not None
            else e.duration_s == first["duration_s"]
        )
        if same_as_first and not skipped:  # already offered as the PR / best effort
            skipped = True
            continue
        options.append(
            {"label": f"{e.start_time:%Y-%m-%d %H:%M} · lap {e.lap} · {format_duration(e.duration_s)}",
             "activity_id": int(e.activity_id), "duration_s": e.duration_s, "start_index": int(e.start_index)}
        )  # fmt: skip
    return options


def average_reference_options(segment_id: int, ride_id: int) -> list[dict]:
    """Each downloaded ride's average on the segment, best average first."""
    options = []
    for i, r in enumerate(average_by_ride(cached_segment_efforts(segment_id)).itertuples()):
        laps = f"average of {r.laps} laps" if r.laps > 1 else "1 lap"
        label = f"{r.start_time:%Y-%m-%d %H:%M} · {laps} · {format_duration(r.mean_s)}"
        if i == 0:
            label = f"Best average · {label}"
        if int(r.activity_id) == ride_id:
            label += " (this ride)"
        options.append({"label": label, "activity_id": int(r.activity_id), "average": True})
    return options


def reference_curve(option: dict, segment_id: int, length_m: float) -> pd.Series:
    ref_ride = get_ride(option["activity_id"])
    e = ref_ride.efforts
    if option.get("average"):
        # Same segment, so the same official length and distance grid as the ride's own curves.
        return average_curve(effort_curves(e, segment_id, ref_ride.points))
    if option["start_index"] is not None:
        row = next(e[(e["segment_id"] == segment_id) & (e["start_index"] == option["start_index"])].itertuples())
    else:
        row = find_effort(e, segment_id, option["duration_s"])
    return resample_effort(cut_effort(ref_ride.points, row.start_index, row.end_index), length_m)


def show_comparison(
    ride: Ride, segment_id: int, curves: pd.DataFrame | pd.Series, average: bool = False,
    previous: pd.DataFrame | None = None,
) -> None:
    st.markdown("#### Compared with a reference")
    if average:
        options = average_reference_options(segment_id, ride.id)
        help_text = "Your best average on this segment by default: a downloaded ride's efforts, averaged the same way."
    else:
        options = reference_options(segment_id)
        help_text = "Your all-time PR by default. Downloading the PR's ride costs 2 API calls, once."
    if not options:
        st.info("No PR or other effort to compare with on this segment.")
        return
    labels = [o["label"] for o in options]
    choice = st.selectbox("Reference average" if average else "Reference", labels, help=help_text,
                          key=f"ref_{'avg_' if average else ''}{ride.id}_{segment_id}")  # fmt: skip
    option = options[labels.index(choice)]
    length_m = float(ride.efforts.loc[ride.efforts["segment_id"] == segment_id, "segment_distance_km"].iloc[0]) * 1000
    try:
        ref = reference_curve(option, segment_id, length_m)
    except (StravaError, urllib.error.URLError, StopIteration, KeyError) as e:
        st.error(f"Couldn't load the reference effort: {e}")
        return

    gaps = time_gap(curves, ref)
    overall = gaps.mean(axis=1)  # the average effort's gap, or the single effort's
    stretches = worst_stretches(overall)
    if average:
        who = "your average loses"
    elif gaps.shape[1] == 1:
        who = "your effort loses"
    else:
        who = "your efforts lose, on average,"
    cols = st.columns(2)
    cols[0].metric("Reference average" if average else "Reference time", format_duration(ref.iloc[-1]))
    cols[1].metric(
        "Final gap" if gaps.shape[1] == 1 else "Final gap (average)", format_gap(overall.iloc[-1]),
        help="Seconds behind the reference at the finish; negative means ahead.",
    )
    previous_gaps = time_gap(previous, ref) if previous is not None else None
    st.plotly_chart(gap_figure(gaps, stretches, reference="reference", previous=previous_gaps), width="stretch")
    if stretches.empty:
        st.caption(f"No stretch where {who} time against the reference.")
    else:
        lines = [f"{r.start_m:.0f}–{r.end_m:.0f} m: {format_gap(r.lost_s)}" for r in stretches.itertuples()]
        st.caption(f"Shaded: where {who} most time. " + " · ".join(lines))


TERRAIN = "Terrain (up to 4 parts)"
NO_SPLIT = "No split"


def show_across_rides(ride: Ride, segment_id: int, average: bool = False) -> dict[str, tuple[float, float]]:
    """Power and pacing on this segment in every downloaded ride, one point per ride.

    Follows the Efforts / Rides toggle: one line per effort number, or each ride's efforts averaged.
    The "Split into" filter adds power panels per terrain part, or none with "No split".
    Returns the parts (empty with "No split").
    """
    st.markdown("#### Across rides")
    cols = st.columns([3, 2])
    split = cols[0].segmented_control(
        "Split into", [TERRAIN, NO_SPLIT], default=TERRAIN, key="part_split",
        help="Terrain: the segment cut where its grade changes most, into at most 4 parts of even grade "
             "(flat, uphill, steep or downhill), with a power panel per part. No split: the whole segment only.",
    ) or TERRAIN  # fmt: skip
    unit = cols[1].segmented_control("Power in", ["W", "W/kg"], default="W", key="power_unit") or "W"

    ids = sorted(set(cached_segment_efforts(segment_id)["activity_id"]) | {ride.id})
    rides = [ride if i == ride.id else get_ride(i) for i in ids]  # all downloaded already: no API calls
    e = ride.efforts[ride.efforts["segment_id"] == segment_id].sort_values("start_index").iloc[0]
    length_m = float(e["segment_distance_km"]) * 1000
    seg = cut_effort(ride.points, e["start_index"], e["end_index"])
    if split == TERRAIN:
        parts = terrain_parts(seg, length_m)
        about = "Parts, from this ride's profile, cut where the grade changes most. "
    else:
        parts, about = {}, ""
    profile = elevation_profile(seg, length_m)
    if not profile.empty:
        st.plotly_chart(parts_profile_figure(profile, parts), width="stretch")
        st.caption(
            "This segment's profile from this ride"
            f"{', with the parts the power charts below use' if parts else ''}. "
            "Dotted purple: the grade, averaged over 50 m (right axis)."
        )
    table = rides_power_table(rides, segment_id, parts)
    if table["avg_w"].isna().all():
        st.info("No power data on the rides with this segment.")
        return parts
    fades = ride_fade(table)
    if average:
        table = ride_means(table)

    weight = st.session_state.get("weight_kg", 75.0)
    shown = per_kg(table, weight, parts) if unit == "W/kg" else table
    st.plotly_chart(across_rides_figure(shown, fades, ride.id, unit, parts=list(parts)), width="stretch")
    lines = "each ride's efforts averaged" if average else "one line per effort number"
    st.caption(
        f"One point per ride, {lines}; this ride is shaded. {about}"
        "Fade compares the last effort with the first: red bars are less power or a slower time. "
        f"Rest is the time from the end of one effort to the start of the next"
        f"{', averaged over the ride' if average else ''}. W/kg uses {weight:.1f} kg (set in the sidebar)."
    )
    with st.expander("Numbers"):
        labels = dict(zip(fades["activity_id"], ride_labels(fades["ride_start"])))
        k = unit == "W/kg"
        names = {"pre_w": f"30 s before ({unit})", **{p: f"{p} ({unit})" for p in parts}}
        cfg = {c: st.column_config.NumberColumn(format="%.2f" if k else "%.0f") for c in names.values()}
        st.dataframe(
            pd.DataFrame(
                {
                    "Ride": shown["activity_id"].map(labels),
                    **({"Efforts": shown["efforts"]} if average else {"Effort": shown["effort"]}),
                    "Time": shown["duration_s"].map(format_duration),
                    "Avg (W)": table["avg_w"].round(0), "Avg (W/kg)": table["avg_w"] / weight,
                    "Entry (km/h)": shown["entry_kmh"].round(1), **{n: shown[c] for c, n in names.items()},
                    ("Mean rest" if average else "Rest before"): shown["rest_s"].map(
                        lambda v: "–" if pd.isna(v) else format_duration(v)
                    ),
                }
            ),
            hide_index=True, width="stretch",
            column_config={**cfg, "Avg (W/kg)": st.column_config.NumberColumn(format="%.2f")},
        )  # fmt: skip
    return parts


def show_part_focus(ride: Ride, segment_id: int, parts: dict[str, tuple[float, float]], average: bool) -> None:
    """Speed, power, cadence and heart rate before, during and after the chosen parts of this ride's efforts.

    Follows the Efforts / Rides toggle and the W / W/kg choice above.
    """
    st.markdown("#### Focus on parts")
    e = ride.efforts[ride.efforts["segment_id"] == segment_id].sort_values("start_index")
    length_m = float(e["segment_distance_km"].iloc[0]) * 1000
    if not parts:  # No split: the segment as a whole
        parts = {"Whole segment": (0.0, length_m)}
    chosen = st.multiselect(
        "Parts", list(parts), default=list(parts)[:1], key=f"focus_{ride.id}_{segment_id}_{len(parts)}",
        help="Each part gets a chart of this ride's speed, power, cadence and heart rate from before the part "
             "to after it. Before and after are half the part's length either side (at least 100 m), "
             "so they may reach outside the segment.",
    )  # fmt: skip
    if not chosen:
        st.info("Choose one or more parts to focus on.")
        return
    unit = st.session_state.get("power_unit") or "W"
    weight = st.session_state.get("weight_kg", 75.0)
    labels = {**FOCUS_METRICS, "power": f"Power ({unit})"}
    for name in chosen:
        a, b = parts[name]
        curves, means = part_focus(ride.points, e, length_m, a, b)
        if average:
            curves, means = average_focus(curves, means)
        if unit == "W/kg":
            curves["power"] = curves["power"] / weight
            means = means.copy()
            means.loc[:, "power"] = means["power"].to_numpy() / weight
        margin = focus_margin(a, b)
        st.markdown(f"**{name}**")
        st.plotly_chart(part_focus_figure(curves, means, a, b, labels), width="stretch", key=f"focus_fig_{name}")
        st.caption(
            f"Shaded: the part, {a:.0f}–{b:.0f} m. Before and after: {margin:.0f} m either side. "
            "Power and cadence are smoothed over 5 s on the left; the dots on the right are means of every second in each "
            f"stretch{', averaged over the efforts' if average else ''}."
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
    fig, _ = ride_figure(p, ride.sport_type, world_maps(), segment_highlights(ride, segment_id, overview))
    st.plotly_chart(fig, width="stretch", config={"scrollZoom": True})
    st.caption("Segments are coloured by their gap to the reference: green ahead, yellow level, red behind "
               "(full red at 20% slower). The selected segment has a dark outline.")
    if segment_id is not None:
        show_efforts(ride, segment_id)
    elif not overview.empty:
        st.info("Tick a segment in the table above to see its efforts and compare them with your PR.")


activity_id = pick_ride()
pick_weight()
if activity_id:
    try:
        show_ride(get_ride(activity_id))
    except (StravaError, urllib.error.URLError) as e:
        st.error(f"Couldn't load ride {activity_id}: {e}")
else:
    st.info("Choose a ride in the sidebar.")
