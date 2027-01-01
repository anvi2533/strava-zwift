"""Background maps for rides: a calibrated Zwift world image, or OpenStreetMap.

A Zwift world is described by ``maps/<world>.json`` next to its image::

    {"world": "watopia", "image": "watopia-DDvPRN-z.png",
     "bounds": {"north": ..., "west": ..., "south": ..., "east": ...},
     "background_color": "#0884e2"}

Pixel position is linear in lat/lon between the image's corner bounds.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from PIL import Image

from strava_zwift.strava_api import PROJECT_DIR

MAPS_DIR = PROJECT_DIR / "maps"
ROUTE_COLOR = "#ffffff"  # the ride line, drawn only on OpenStreetMap: Zwift maps already show the roads
SEGMENT_COLOR = "#e8652b"  # one colour for every segment
CASING_COLOR = "rgba(255, 255, 255, 0.7)"  # light edge around segment lines and end dots
MAP_OPACITY = 0.6  # world map shown 40% transparent over white, so the segments stand out
Image.MAX_IMAGE_PIXELS = None  # world maps are large, and they are our own files


@dataclass
class Highlight:
    """A stretch of the route to mark, e.g. a segment effort."""

    name: str
    lat: np.ndarray
    lon: np.ndarray
    selected: bool = False
    hover: str | None = None  # hover text; defaults to the name


def _line_styles(h: Highlight) -> list[dict]:
    """Line styles to draw for one highlight, bottom first: a light casing under an orange line."""
    width = 5 if h.selected else 4
    return [dict(color=CASING_COLOR, width=width + 4), dict(color=SEGMENT_COLOR, width=width)]


def _end_markers(h: Highlight) -> dict:
    """Start and end marks: the same solid orange dot, with a light edge."""
    return dict(size=13 if h.selected else 11, color=SEGMENT_COLOR, line=dict(color=CASING_COLOR, width=2))


def _end_hover(h: Highlight) -> list[str]:
    name = h.hover or h.name
    return [f"Start: {name}", f"End: {name}"]


def _ordered(highlights) -> list[Highlight]:
    """Selected first, so the other segments draw on top of it and a long selected
    segment (e.g. a whole route) doesn't hide the short ones."""
    return sorted(highlights, key=lambda h: not h.selected)


@dataclass(frozen=True)
class WorldMap:
    world: str
    image_path: Path
    width: int
    height: int
    north: float
    west: float
    south: float
    east: float
    background_color: str = "#0884e2"

    def to_pixels(self, lat, lon) -> tuple[np.ndarray, np.ndarray]:
        """Image pixel x, y (y down) for lat/lon."""
        lat, lon = np.asarray(lat, dtype=float), np.asarray(lon, dtype=float)
        x = (lon - self.west) / (self.east - self.west) * self.width
        y = (self.north - lat) / (self.north - self.south) * self.height
        return x, y

    def contains(self, lat, lon) -> bool:
        """True if every point lies inside the map."""
        lat, lon = np.asarray(lat, dtype=float), np.asarray(lon, dtype=float)
        ok = ~(np.isnan(lat) | np.isnan(lon))
        if not ok.any():
            return False
        lat, lon = lat[ok], lon[ok]
        return bool(
            (lat <= self.north).all() and (lat >= self.south).all()
            and (lon >= self.west).all() and (lon <= self.east).all()
        )  # fmt: skip


def load_world_map(calibration: Path) -> WorldMap:
    cal = json.loads(Path(calibration).read_text(encoding="utf-8"))
    image_path = Path(calibration).parent / cal["image"]
    if "image_size_px" in cal:
        width, height = cal["image_size_px"]
    else:
        with Image.open(image_path) as im:
            width, height = im.size
    b = cal["bounds"]
    return WorldMap(
        world=cal["world"],
        image_path=image_path,
        width=int(width),
        height=int(height),
        north=b["north"],
        west=b["west"],
        south=b["south"],
        east=b["east"],
        background_color=cal.get("background_color", "#0884e2"),
    )


def world_maps(maps_dir: Path = MAPS_DIR) -> list[WorldMap]:
    """Every calibrated world in ``maps_dir`` whose image is present."""
    found = []
    for path in sorted(Path(maps_dir).glob("*.json")):
        try:
            wm = load_world_map(path)
        except (KeyError, ValueError, OSError):
            continue
        if wm.image_path.exists():
            found.append(wm)
    return found


def choose_background(
    points: pd.DataFrame, sport_type: str, worlds: list[WorldMap]
) -> WorldMap | None:
    """The world map for a Zwift ride that lies inside one; None means OpenStreetMap."""
    if sport_type != "VirtualRide":
        return None
    for wm in worlds:
        if wm.contains(points["lat"], points["lon"]):
            return wm
    return None


def crop_box(
    x: np.ndarray, y: np.ndarray, width: int, height: int, margin: float = 0.15, min_px: int = 600
) -> tuple[int, int, int, int]:
    """Pixel box (left, top, right, bottom) around a route, with margin, inside the image."""
    x0, x1, y0, y1 = np.nanmin(x), np.nanmax(x), np.nanmin(y), np.nanmax(y)
    pad = max(x1 - x0, y1 - y0) * margin
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    half_w = max((x1 - x0) / 2 + pad, min_px / 2)
    half_h = max((y1 - y0) / 2 + pad, min_px / 2)
    left, right = max(0, int(cx - half_w)), min(width, int(np.ceil(cx + half_w)))
    top, bottom = max(0, int(cy - half_h)), min(height, int(np.ceil(cy + half_h)))
    return left, top, right, bottom


@lru_cache(maxsize=16)
def _cropped_image(path: Path, box: tuple[int, int, int, int], max_side: int) -> Image.Image:
    with Image.open(path) as im:
        crop = im.crop(box).convert("RGB")
    scale = max_side / max(crop.size)
    if scale < 1:
        crop = crop.resize((round(crop.width * scale), round(crop.height * scale)), Image.LANCZOS)
    return Image.blend(Image.new("RGB", crop.size, "white"), crop, MAP_OPACITY)


def faded(color: str, opacity: float = MAP_OPACITY) -> str:
    """A ``#rrggbb`` colour as it looks at this opacity over white."""
    rgb = (int(color[i : i + 2], 16) for i in (1, 3, 5))
    return "#" + "".join(f"{round(255 - (255 - c) * opacity):02x}" for c in rgb)


def world_figure(
    points: pd.DataFrame, wm: WorldMap, highlights=(), max_side: int = 2600
) -> go.Figure:
    """Segment highlights over the part of the world image the route covers.

    The view is the route plus a margin. The image covers a wider area, so the map
    still fills the chart when its shape differs from the view's.
    """
    x, y = wm.to_pixels(points["lat"], points["lon"])
    left, top, right, bottom = crop_box(x, y, wm.width, wm.height)
    image_box = crop_box(x, y, wm.width, wm.height, margin=0.8)
    il, it, ir, ib = image_box
    fig = go.Figure()
    fig.add_layout_image(
        source=_cropped_image(wm.image_path, image_box, max_side),
        xref="x", yref="y", x=il, y=it,
        sizex=ir - il, sizey=ib - it,
        sizing="stretch", layer="below",
    )  # fmt: skip
    pixels = [tuple(np.asarray(v) for v in wm.to_pixels(h.lat, h.lon)) for h in _ordered(highlights)]
    for h, (hx, hy) in zip(_ordered(highlights), pixels):
        for style in _line_styles(h):
            fig.add_trace(
                go.Scatter(
                    x=hx, y=hy, mode="lines", line=style,
                    name=h.name, hovertemplate=f"{h.hover or h.name}<extra></extra>",
                )  # fmt: skip
            )
    for h, (hx, hy) in zip(_ordered(highlights), pixels):  # start and end marks on top of every line
        fig.add_trace(
            go.Scatter(
                x=hx[[0, -1]], y=hy[[0, -1]], mode="markers", marker=_end_markers(h),
                name=f"{h.name} start/end", text=_end_hover(h), hovertemplate="%{text}<extra></extra>",
            )  # fmt: skip
        )
    fig.update_xaxes(range=[left, right], visible=False)
    fig.update_yaxes(range=[bottom, top], visible=False, scaleanchor="x", scaleratio=1)
    fig.update_layout(
        margin=dict(l=0, r=0, t=0, b=0), height=650, showlegend=False,
        plot_bgcolor=faded(wm.background_color), dragmode="pan",
    )  # fmt: skip
    return fig


def osm_figure(points: pd.DataFrame, highlights=()) -> go.Figure:
    """The route, with segment highlights on top, on OpenStreetMap tiles."""
    p = points.dropna(subset=["lat", "lon"])
    lat0, lat1, lon0, lon1 = p["lat"].min(), p["lat"].max(), p["lon"].min(), p["lon"].max()
    span = max(lat1 - lat0, (lon1 - lon0) * np.cos(np.radians((lat0 + lat1) / 2)), 1e-4)
    zoom = float(np.clip(np.log2(360 / span) - 1.2, 1, 17))
    fig = go.Figure()
    fig.add_trace(
        go.Scattermap(
            lat=p["lat"], lon=p["lon"], mode="lines",
            line=dict(color=ROUTE_COLOR, width=2), name="Route", hoverinfo="skip",
        )  # fmt: skip
    )
    for h in _ordered(highlights):
        for style in _line_styles(h):
            fig.add_trace(
                go.Scattermap(
                    lat=h.lat, lon=h.lon, mode="lines", line=style,
                    name=h.name, hovertemplate=f"{h.hover or h.name}<extra></extra>",
                )  # fmt: skip
            )
    for h in _ordered(highlights):  # start and end marks on top of every line
        lat, lon = np.asarray(h.lat), np.asarray(h.lon)
        size = _end_markers(h)["size"]  # map markers have no outline: a light dot under the orange one
        fig.add_trace(
            go.Scattermap(
                lat=lat[[0, -1]], lon=lon[[0, -1]], mode="markers", marker=dict(size=size + 4, color=CASING_COLOR),
                name=f"{h.name} start/end edge", hoverinfo="skip",
            )  # fmt: skip
        )
        fig.add_trace(
            go.Scattermap(
                lat=lat[[0, -1]], lon=lon[[0, -1]], mode="markers", marker=dict(size=size, color=SEGMENT_COLOR),
                name=f"{h.name} start/end", text=_end_hover(h), hovertemplate="%{text}<extra></extra>",
            )  # fmt: skip
        )
    fig.update_layout(
        map=dict(style="open-street-map", center=dict(lat=(lat0 + lat1) / 2, lon=(lon0 + lon1) / 2), zoom=zoom),
        margin=dict(l=0, r=0, t=0, b=0), height=650, showlegend=False,
    )  # fmt: skip
    return fig


def ride_figure(
    points: pd.DataFrame, sport_type: str, worlds: list[WorldMap], highlights=()
) -> tuple[go.Figure, str]:
    """The route (and highlights) on the right background, and that background's name."""
    wm = choose_background(points, sport_type, worlds)
    if wm is None:
        return osm_figure(points, highlights), "OpenStreetMap"
    return world_figure(points, wm, highlights), wm.world.title()
