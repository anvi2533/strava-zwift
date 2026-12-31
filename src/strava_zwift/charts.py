"""Charts of segment efforts."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go

# This ride: blue, in darker shades per effort; the baseline dashed dark grey; recent rides thin light grey.
THIS_RIDE_COLORS = ["#257de0", "#185FA5", "#0C447C", "#042C53"]
BASELINE_COLOR = "#444444"
RECENT_COLOR = "#c2c2c2"


def analysis_figure(
    current: pd.DataFrame,
    baseline: pd.Series | None,
    recent: pd.DataFrame | None,
    start_m: float,
    end_m: float,
    y_title: str,
    gap: bool = False,
    height: int = 320,
) -> go.Figure:
    """One metric over distance around a segment or section, which is shaded.

    ``current`` has one column per line of the viewed ride, ``baseline`` is the
    baseline's line (left out for a time gap, where it is the zero line) and
    ``recent`` one column per line of the recent rides. All share a distance index.
    """
    fig = go.Figure()
    fig.add_vrect(x0=start_m, x1=end_m, fillcolor="rgba(0,0,0,0.06)", line_width=0, layer="below")
    if gap:
        fig.add_hline(y=0, line=dict(color="#999", width=1))
    unit = y_title[y_title.rfind("(") + 1 : -1] if y_title.endswith(")") else ""
    hover = "%{x:.0f} m: %{y:.1f} " + unit + "<extra>%{fullData.name}</extra>"
    if recent is not None:
        # One legend entry for all of them; each line keeps its own name in the hover label.
        n = len(recent.columns)
        for i, col in enumerate(recent.columns):
            fig.add_trace(go.Scatter(
                x=recent.index, y=recent[col], mode="lines", name=f"Recent rides ({n} line{'s' if n > 1 else ''})",
                line=dict(color=RECENT_COLOR, width=1.2), legendgroup="recent", showlegend=i == 0,
                hovertemplate="%{x:.0f} m: %{y:.1f} " + unit + f"<extra>{col}</extra>",
            ))  # fmt: skip
    if baseline is not None and not gap:
        fig.add_trace(go.Scatter(
            x=baseline.index, y=baseline, mode="lines", name=str(baseline.name),
            line=dict(color=BASELINE_COLOR, width=1.5, dash="dash"), hovertemplate=hover,
        ))  # fmt: skip
    for i, col in enumerate(current.columns):
        fig.add_trace(go.Scatter(
            x=current.index, y=current[col], mode="lines", name=col,
            line=dict(color=THIS_RIDE_COLORS[i % len(THIS_RIDE_COLORS)], width=2), hovertemplate=hover,
        ))  # fmt: skip
    lo, hi = float(current.index.min()), float(current.index.max())
    fig.update_layout(
        xaxis=dict(title="Distance from segment start (m)", range=[lo, hi]),
        yaxis=dict(title=y_title), height=height, margin=dict(l=10, r=10, t=10, b=10),
        hovermode="closest", legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
    )  # fmt: skip
    return fig


KIND_COLORS = {"Flat": "#009E73", "Uphill": "#E69F00", "Steep": "#D55E00", "Downhill": "#0072B2", "Whole": "#999999"}
# Parts without a terrain kind in their name, in order.
PART_COLORS = ["#0072B2", "#CC79A7", "#E69F00", "#56B4E9"]


def _rgba(hex_color: str, alpha: float) -> str:
    r, g, b = (int(hex_color[i : i + 2], 16) for i in (1, 3, 5))
    return f"rgba({r},{g},{b},{alpha})"


def parts_profile_figure(profile: pd.DataFrame, parts: dict) -> go.Figure:
    """The segment's elevation profile with each part shaded, and the smoothed grade on a second axis.

    ``profile`` comes from :func:`~strava_zwift.terrain.elevation_profile` and
    ``parts`` maps part names to ``(start_m, end_m)``. Terrain parts are
    coloured by kind (flat, uphill, steep, downhill); other parts in turn.
    Stretches outside every part show only the grey outline.
    """
    from plotly.subplots import make_subplots

    from strava_zwift.terrain import part_kind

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
