"""Charts of segment efforts."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go

from strava_zwift.segments import format_duration

# Distinct, colour-blind-friendly line colours (Okabe–Ito), in effort order.
EFFORT_COLORS = ["#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7", "#56B4E9", "#F0E442", "#000000"]
AVERAGE_COLOR = "#7b2cbf"


def effort_time_figure(curves: pd.DataFrame | pd.Series) -> go.Figure:
    """Elapsed time against distance along the segment, one line per column.

    ``curves`` comes from :func:`~strava_zwift.segments.effort_curves` or
    :func:`~strava_zwift.segments.average_curve` (a Series draws one line).
    """
    if isinstance(curves, pd.Series):
        curves = curves.to_frame()
    fig = go.Figure()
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
