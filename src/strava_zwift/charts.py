"""Charts of segment efforts."""

from __future__ import annotations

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
