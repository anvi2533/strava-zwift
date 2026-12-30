"""Charts of segment efforts."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from strava_zwift.segments import format_duration, format_gap

# Distinct, colour-blind-friendly line colours (Okabe–Ito), in effort order.
EFFORT_COLORS = ["#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7", "#56B4E9", "#F0E442", "#000000"]
AVERAGE_COLOR = "#7b2cbf"
# Previous rides: dashed greys, darkest for the most recent.
PREVIOUS_COLORS = ["#444444", "#7a7a7a", "#ababab"]


def _add_previous(fig: go.Figure, previous: pd.DataFrame | None, gap: bool) -> None:
    """Dashed grey lines for earlier rides (columns newest first), drawn under the current ones."""
    if previous is None:
        return
    for i, (name, s) in enumerate(previous.items()):
        end = format_gap(s.iloc[-1]) if gap else format_duration(s.iloc[-1])
        hover = "%{y:+.1f} s" if gap else "%{customdata}"
        fig.add_trace(
            go.Scatter(
                x=s.index, y=s.to_numpy(), mode="lines", name=f"{name} ({end})",
                line=dict(color=PREVIOUS_COLORS[i % len(PREVIOUS_COLORS)], width=1.8, dash="dash"),
                customdata=None if gap else [format_duration(v) for v in s.to_numpy()],
                hovertemplate=f"{name}<br>%{{x:.0f}} m: {hover}<extra></extra>",
            )  # fmt: skip
        )


def effort_time_figure(curves: pd.DataFrame | pd.Series, previous: pd.DataFrame | None = None) -> go.Figure:
    """Elapsed time against distance along the segment, one line per column.

    ``curves`` comes from :func:`~strava_zwift.segments.effort_curves` or
    :func:`~strava_zwift.segments.average_curve` (a Series draws one line).
    ``previous`` adds earlier rides as dashed grey lines.
    """
    if isinstance(curves, pd.Series):
        curves = curves.to_frame()
    fig = go.Figure()
    _add_previous(fig, previous, gap=False)
    for i, (name, s) in enumerate(curves.items()):
        color = AVERAGE_COLOR if name == "Average" else EFFORT_COLORS[i % len(EFFORT_COLORS)]
        fig.add_trace(
            go.Scatter(
                x=s.index, y=s.to_numpy(), mode="lines", name=f"{name} ({format_duration(s.iloc[-1])})",
                line=dict(color=color, width=2.5),
                customdata=[format_duration(v) for v in s.to_numpy()],
                hovertemplate=f"{name}<br>%{{x:.0f}} m: %{{customdata}}<extra></extra>",
            )  # fmt: skip
        )
    fig.update_layout(
        xaxis_title="Distance along segment (m)", yaxis_title="Elapsed time (s)",
        height=420, margin=dict(l=10, r=10, t=10, b=10), hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
    )  # fmt: skip
    return fig


def gap_figure(
    gaps: pd.DataFrame,
    stretches: pd.DataFrame | None = None,
    reference: str = "reference",
    previous: pd.DataFrame | None = None,
) -> go.Figure:
    """Time gap to the reference against distance along the segment, one line per column.

    Above zero is behind the reference, below zero ahead. ``stretches`` (from
    :func:`~strava_zwift.segments.worst_stretches`) are shaded with the time lost.
    ``previous`` adds earlier rides' gaps as dashed grey lines.
    """
    fig = go.Figure()
    if stretches is not None:
        for rank, s in enumerate(stretches.itertuples(), start=1):
            fig.add_vrect(
                x0=s.start_m, x1=s.end_m, fillcolor="#D55E00", opacity=0.15, line_width=0,
                annotation_text=f"#{rank} {format_gap(s.lost_s)}", annotation_position="top left",
                annotation_font_size=11,
            )  # fmt: skip
    fig.add_hline(y=0, line=dict(color="#555", width=1, dash="dash"))
    _add_previous(fig, previous, gap=True)
    for i, (name, s) in enumerate(gaps.items()):
        color = AVERAGE_COLOR if name == "Average" else EFFORT_COLORS[i % len(EFFORT_COLORS)]
        fig.add_trace(
            go.Scatter(
                x=s.index, y=s.to_numpy(), mode="lines", name=f"{name} ({format_gap(s.iloc[-1])})",
                line=dict(color=color, width=2.5),
                hovertemplate=f"{name}<br>%{{x:.0f}} m: %{{y:+.1f}} s<extra></extra>",
            )  # fmt: skip
        )
    fig.update_layout(
        xaxis_title="Distance along segment (m)",
        yaxis_title=f"Seconds behind {reference} (negative: ahead)",
        height=440, margin=dict(l=10, r=10, t=30, b=10), hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.06, x=0), showlegend=True,
    )  # fmt: skip
    return fig


def ride_labels(starts: pd.Series) -> list[str]:
    """Short x-axis labels for rides (``2026-12-28``), with the time added when two share a day."""
    days = [f"{s:%Y-%m-%d}" for s in starts]
    return [f"{s:%Y-%m-%d %H:%M}" if days.count(d) > 1 else d for d, s in zip(days, starts)]


def across_rides_figure(
    table: pd.DataFrame, fades: pd.DataFrame, current_id: int | None = None, unit: str = "W", parts=None
) -> go.Figure:
    """Small multiples of an effort's power and pacing, one point per ride.

    ``table`` comes from :func:`~strava_zwift.power.rides_power_table` (one
    line per effort number) or :func:`~strava_zwift.power.ride_means` (one
    "Ride average" line), power columns already in ``unit``. ``fades`` comes
    from :func:`~strava_zwift.power.ride_fade`. ``parts`` names the part
    columns to draw, one panel each (none: no part panels, e.g. when the
    segment isn't split); the grid grows to fit them, with the
    fade and rest panels in the last row. Rides are evenly spaced, oldest
    first; ``current_id`` is shaded.
    """
    from plotly.subplots import make_subplots

    rides = fades.sort_values("ride_start", ignore_index=True)
    labels = dict(zip(rides["activity_id"], ride_labels(rides["ride_start"])))
    order = list(labels.values())
    by_ride = "effort" not in table
    max_efforts = int(fades["efforts"].max()) if not fades.empty else 1

    def lines(data: pd.DataFrame):
        """(name, colour, rows) for each line: one per effort number, or the ride average."""
        if by_ride:
            yield "Ride average", AVERAGE_COLOR, data
            return
        for n, g in data.groupby("effort"):
            yield f"Effort {n}", EFFORT_COLORS[(n - 1) % len(EFFORT_COLORS)], g

    last = f"effort 1 → {max_efforts}" if max_efforts > 1 else "first → last effort"
    fmt = ".2f" if unit == "W/kg" else ".0f"
    parts = list(parts or [])
    panels = [
        ("avg_w", f"Average power ({unit})", fmt),
        ("entry_kmh", "Entry speed at the line (km/h)", ".1f"),
        ("pre_w", f"Power in the 30 s before ({unit})", fmt),
    ]
    # Row 1: average, entry speed, lead-in. Then the parts, 3 to a row. Last row: fades and rest.
    cells = [(1, c + 1, p) for c, p in enumerate(panels)]
    cells += [(2 + i // 3, 1 + i % 3, (p, f"{p} ({unit})", fmt)) for i, p in enumerate(parts)]
    n_rows = 2 + -(-len(parts) // 3) if parts else 2
    titles = {(r, c): p[1] for r, c, p in cells}
    titles.update({
        (n_rows, 1): f"Power fade, {last} (%)", (n_rows, 2): f"Time fade, {last} (s)",
        (n_rows, 3): "Mean rest between efforts (s)" if by_ride else "Rest before the effort (s)",
    })  # fmt: skip
    fig = make_subplots(
        rows=n_rows, cols=3, shared_xaxes=True, vertical_spacing=0.24 / n_rows, horizontal_spacing=0.06,
        subplot_titles=[titles.get((r, c), "") for r in range(1, n_rows + 1) for c in range(1, 4)],
    )  # fmt: skip
    for k, (r, c, (col, _, f)) in enumerate(cells):
        for name, color, g in lines(table):
            fig.add_trace(
                go.Scatter(
                    x=g["activity_id"].map(labels), y=g[col], mode="lines+markers", name=name,
                    legendgroup=name, showlegend=k == 0,
                    line=dict(color=color, width=2), marker=dict(size=6),
                    hovertemplate=f"{name}<br>%{{x}}: %{{y:{f}}}<extra></extra>",
                ),
                row=r, col=c,
            )  # fmt: skip
    for r in range(1, n_rows + 1):  # hide the axes of empty cells
        for c in range(1, 4):
            if (r, c) not in titles:
                fig.update_xaxes(visible=False, row=r, col=c)
                fig.update_yaxes(visible=False, row=r, col=c)
    for c, (col, f) in enumerate([("fade_pct", "+.1f"), ("fade_s", "+.0f")], start=1):
        fig.add_trace(
            go.Bar(
                x=rides["activity_id"].map(labels), y=rides[col], name=col, showlegend=False,
                marker_color=["#D55E00" if v > 0 else "#009E73" for v in (rides[col] * (1 if col == "fade_s" else -1))],
                hovertemplate=f"%{{x}}: %{{y:{f}}}<extra></extra>",
            ),
            row=n_rows, col=c,
        )  # fmt: skip
        fig.add_hline(y=0, line=dict(color="#555", width=1), row=n_rows, col=c)
    rests = table.dropna(subset=["rest_s"])
    for name, color, g in lines(rests):
        what = "Mean rest" if by_ride else f"Rest before {name.lower()}"
        fig.add_trace(
            go.Scatter(
                x=g["activity_id"].map(labels), y=g["rest_s"], mode="lines+markers", name=name,
                legendgroup=name, showlegend=False,
                line=dict(color=color, width=2), marker=dict(size=6),
                hovertemplate=f"{what}<br>%{{x}}: %{{y:.0f}} s<extra></extra>",
            ),
            row=n_rows, col=3,
        )  # fmt: skip
    fig.update_xaxes(type="category", categoryorder="array", categoryarray=order, tickangle=-45)
    if current_id in labels:
        i = order.index(labels[current_id])
        for r, c in titles:  # not in the empty cells
            fig.add_vrect(x0=i - 0.5, x1=i + 0.5, fillcolor="#7b2cbf", opacity=0.1, line_width=0, row=r, col=c)
    fig.update_layout(
        height=260 * n_rows + 40, margin=dict(l=10, r=10, t=60, b=10), hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.04, x=0),
    )  # fmt: skip
    fig.update_annotations(font_size=12)
    return fig


# Terrain colours (Okabe–Ito): flat green, uphill orange, steep red, downhill blue.
KIND_COLORS = {"Flat": "#009E73", "Uphill": "#E69F00", "Steep": "#D55E00", "Downhill": "#0072B2", "Whole": "#999999"}
# Parts without a terrain kind in their name, in order.
PART_COLORS = ["#0072B2", "#CC79A7", "#E69F00", "#56B4E9"]


def _rgba(hex_color: str, alpha: float) -> str:
    r, g, b = (int(hex_color[i : i + 2], 16) for i in (1, 3, 5))
    return f"rgba({r},{g},{b},{alpha})"


def parts_profile_figure(profile: pd.DataFrame, parts: dict) -> go.Figure:
    """The segment's elevation profile with each part shaded, and the smoothed grade on a second axis.

    ``profile`` comes from :func:`~strava_zwift.power.elevation_profile` and
    ``parts`` maps part names to ``(start_m, end_m)``. Terrain parts are
    coloured by kind (flat, uphill, steep, downhill); other parts in turn.
    Stretches outside every part show only the grey outline.
    """
    from plotly.subplots import make_subplots

    from strava_zwift.power import part_kind

    fig = make_subplots(specs=[[{"secondary_y": True}]])
    d, ele = profile.index.to_numpy(dtype=float), profile["ele"].to_numpy(dtype=float)
    span = float(ele.max() - ele.min()) if len(ele) else 0.0
    base = float(ele.min()) - max(1.0, 0.05 * span) if len(ele) else 0.0
    fig.add_trace(
        go.Scatter(x=d, y=ele, mode="lines", name="Elevation", line=dict(color="#555", width=1.5),
                   hovertemplate="%{x:.0f} m: %{y:.1f} m<extra>Elevation</extra>"),
        secondary_y=False,
    )  # fmt: skip
    for i, (name, (a, b)) in enumerate(parts.items()):
        kind = part_kind(name)
        color = KIND_COLORS[kind] if kind else PART_COLORS[i % len(PART_COLORS)]
        inside = (d >= a) & (d <= b)
        x = np.r_[a, d[inside], b]
        y = np.interp(x, d, ele)
        fig.add_trace(  # invisible baseline, so the fill below stops at the bottom of the chart
            go.Scatter(x=x, y=np.full(len(x), base), mode="lines", line=dict(width=0), showlegend=False,
                       hoverinfo="skip"),
            secondary_y=False,
        )  # fmt: skip
        fig.add_trace(
            go.Scatter(x=x, y=y, mode="lines", name=name, fill="tonexty", fillcolor=_rgba(color, 0.45),
                       line=dict(color=color, width=2.5), hoverinfo="skip"),
            secondary_y=False,
        )  # fmt: skip
        label = name.split(" ", 3)[:3] if kind else [name]
        fig.add_annotation(
            x=(a + b) / 2, y=float(y.max()), text=" ".join(label), showarrow=False, yshift=12,
            font=dict(size=12, color=color),
        )  # fmt: skip
        for edge in (a, b):
            fig.add_vline(x=edge, line=dict(color="#999", width=1, dash="dot"))
    fig.add_trace(
        go.Scatter(x=d, y=profile["grade"], mode="lines", name="Grade (%)",
                   line=dict(color="#7b2cbf", width=1.2, dash="dot"),
                   hovertemplate="%{y:+.1f}%<extra>Grade</extra>"),
        secondary_y=True,
    )  # fmt: skip
    fig.update_yaxes(title_text="Elevation (m)", range=[base, float(ele.max()) + max(2.0, 0.25 * span)] if len(ele) else None,
                     secondary_y=False)  # fmt: skip
    g = profile["grade"]
    g_lo, g_hi = (float(np.floor(min(g.min(), 0) / 2) * 2), float(np.ceil(max(g.max(), 2) / 2) * 2)) if len(g) else (0, 2)
    fig.update_yaxes(title_text="Grade (%)", showgrid=False, zeroline=True, zerolinecolor="#ddd", range=[g_lo, g_hi + 2],
                     dtick=2 if g_hi - g_lo <= 16 else 5, tickformat="d", ticksuffix="%", secondary_y=True)  # fmt: skip
    fig.update_layout(
        xaxis_title="Distance along segment (m)", height=340, margin=dict(l=10, r=10, t=30, b=10),
        hovermode="x unified", legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0, traceorder="normal"),
    )  # fmt: skip
    return fig


def part_focus_figure(
    curves: dict[str, pd.DataFrame], means: pd.DataFrame, start_m: float, end_m: float, labels: dict[str, str]
) -> go.Figure:
    """Speed, power, cadence and heart rate around one part: over distance (left) and phase means (right).

    ``curves`` and ``means`` come from :func:`~strava_zwift.power.part_focus`
    (or :func:`~strava_zwift.power.average_focus`); ``labels`` maps each
    metric to its axis title, e.g. ``{"power": "Power (W)"}``. The part
    itself is shaded; before and after are the stretches either side. The
    means are dots joined across before → during → after, so the change shows
    without bars starting at zero.
    """
    from plotly.subplots import make_subplots

    from strava_zwift.power import PHASES

    metrics = list(labels)
    fig = make_subplots(
        rows=len(metrics), cols=2, column_widths=[0.72, 0.28], shared_xaxes="columns",
        horizontal_spacing=0.08, vertical_spacing=0.04,
        subplot_titles=["", "Mean before, during and after"] + [""] * (2 * len(metrics) - 2),
    )  # fmt: skip
    names = list(next(iter(curves.values())).columns)
    colors = {n: AVERAGE_COLOR if n == "Ride average" else EFFORT_COLORS[i % len(EFFORT_COLORS)] for i, n in enumerate(names)}
    lo, hi = float(curves[metrics[0]].index[0]), float(curves[metrics[0]].index[-1])
    for r, m in enumerate(metrics, start=1):
        fig.add_vrect(x0=start_m, x1=end_m, fillcolor="#7b2cbf", opacity=0.08, line_width=0, row=r, col=1)
        for edge in (start_m, end_m):
            fig.add_vline(x=edge, line=dict(color="#999", width=1, dash="dot"), row=r, col=1)
        for name in names:
            fig.add_trace(
                go.Scatter(
                    x=curves[m].index, y=curves[m][name], mode="lines", name=name, legendgroup=name,
                    showlegend=r == 1, line=dict(color=colors[name], width=2),
                    hovertemplate=f"{name}<br>%{{x:.0f}} m: %{{y:.1f}}<extra></extra>",
                ),
                row=r, col=1,
            )  # fmt: skip
            fig.add_trace(
                go.Scatter(
                    x=list(PHASES), y=[means.loc[name, (m, p)] for p in PHASES], name=name, legendgroup=name,
                    showlegend=False, mode="lines+markers", line=dict(color=colors[name], width=1.5),
                    marker=dict(size=9), hovertemplate=f"{name}<br>%{{x}}: %{{y:.1f}}<extra></extra>",
                ),
                row=r, col=2,
            )  # fmt: skip
        fig.update_yaxes(title_text=labels[m], row=r, col=1)
    top = dict(row=1, col=1)
    for text, x in (("Before", (lo + start_m) / 2), ("During", (start_m + end_m) / 2), ("After", (end_m + hi) / 2)):
        fig.add_annotation(x=x, y=1, yref="y domain", text=text, showarrow=False, yshift=10, font=dict(size=11, color="#555"), **top)
    fig.update_xaxes(title_text="Distance along segment (m)", row=len(metrics), col=1)
    fig.update_xaxes(type="category", categoryarray=list(PHASES), range=[-0.4, 2.4], col=2)
    fig.update_layout(
        height=190 * len(metrics) + 80, margin=dict(l=10, r=10, t=50, b=10),
        hovermode="x unified", legend=dict(orientation="h", yanchor="bottom", y=1.03, x=0),
    )  # fmt: skip
    fig.update_annotations(font_size=12)
    return fig
