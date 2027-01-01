import json

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from strava_zwift.maps import (
    SEGMENT_COLOR,
    Highlight,
    WorldMap,
    choose_background,
    crop_box,
    faded,
    load_world_map,
    ride_figure,
    world_maps,
)

# ZwiftMap's Watopia bounds, as in maps/watopia.json.
WATOPIA = WorldMap(
    world="watopia", image_path=None, width=8192, height=6144,
    north=-11.62597, west=166.87747, south=-11.74087, east=167.03255,
)  # fmt: skip


def points(lat, lon):
    return pd.DataFrame({"lat": lat, "lon": lon})


def test_corners_map_to_image_corners():
    x, y = WATOPIA.to_pixels([WATOPIA.north, WATOPIA.south], [WATOPIA.west, WATOPIA.east])
    np.testing.assert_allclose(x, [0, 8192])
    np.testing.assert_allclose(y, [0, 6144])


def test_centre_maps_to_image_centre():
    lat = (WATOPIA.north + WATOPIA.south) / 2
    lon = (WATOPIA.west + WATOPIA.east) / 2
    x, y = WATOPIA.to_pixels(lat, lon)
    assert x == pytest.approx(4096)
    assert y == pytest.approx(3072)


def test_south_is_further_down_the_image():
    _, y = WATOPIA.to_pixels([-11.64, -11.65], [166.93, 166.93])
    assert y[1] > y[0]


def test_watopia_zwift_ride_uses_watopia():
    p = points([-11.66, -11.635], [166.922, 166.952])
    assert choose_background(p, "VirtualRide", [WATOPIA]) is WATOPIA


def test_zwift_ride_in_other_world_falls_back_to_osm():
    london = points([51.50, 51.51], [-0.12, -0.10])
    assert choose_background(london, "VirtualRide", [WATOPIA]) is None


def test_outdoor_ride_uses_osm_even_inside_watopia_bounds():
    p = points([-11.66, -11.635], [166.922, 166.952])
    assert choose_background(p, "Ride", [WATOPIA]) is None


def test_ride_partly_outside_the_map_uses_osm():
    p = points([-11.66, -11.80], [166.922, 166.952])
    assert choose_background(p, "VirtualRide", [WATOPIA]) is None


def test_missing_gps_is_ignored_but_no_gps_means_osm():
    p = points([-11.66, np.nan], [166.922, np.nan])
    assert choose_background(p, "VirtualRide", [WATOPIA]) is WATOPIA
    assert choose_background(points([np.nan], [np.nan]), "VirtualRide", [WATOPIA]) is None


def test_crop_box_contains_route_and_stays_inside_image():
    x, y = np.array([100.0, 900.0]), np.array([50.0, 400.0])
    left, top, right, bottom = crop_box(x, y, 1000, 1000)
    assert (left, top) == (0, 0)
    assert right <= 1000 and bottom <= 1000
    assert left <= 100 and right >= 900 and top <= 50 and bottom >= 400


def test_crop_box_has_a_minimum_size():
    left, top, right, bottom = crop_box(np.array([500.0]), np.array([500.0]), 2000, 2000, min_px=600)
    assert right - left >= 600 and bottom - top >= 600


@pytest.fixture
def tiny_world(tmp_path):
    Image.new("RGB", (80, 60), "blue").save(tmp_path / "tiny.png")
    (tmp_path / "tiny.json").write_text(
        json.dumps({
            "world": "tiny", "image": "tiny.png",
            "bounds": {"north": 1.0, "west": 0.0, "south": 0.0, "east": 1.0},
        })  # fmt: skip
    )
    return tmp_path


def test_load_world_map_reads_image_size(tiny_world):
    wm = load_world_map(tiny_world / "tiny.json")
    assert (wm.width, wm.height) == (80, 60)


def test_world_maps_skips_calibration_without_image(tiny_world):
    (tiny_world / "ghost.json").write_text(
        json.dumps({"world": "ghost", "image": "missing.png", "image_size_px": [1, 1],
                    "bounds": {"north": 1, "west": 0, "south": 0, "east": 1}})  # fmt: skip
    )
    assert [w.world for w in world_maps(tiny_world)] == ["tiny"]


def test_ride_figure_draws_segments_but_no_route_on_world_image(tiny_world):
    wm = load_world_map(tiny_world / "tiny.json")
    route = points([0.2, 0.8], [0.3, 0.7])
    fig, name = ride_figure(route, "VirtualRide", [wm], [Highlight("Climb", route["lat"], route["lon"])])
    assert name == "Tiny"
    assert len(fig.layout.images) == 1
    assert "Route" not in [t.name for t in fig.data]  # the world image already shows the roads
    casing, line = fig.data[0], fig.data[1]
    np.testing.assert_allclose(line.x, [24, 56])
    assert line.line.color == SEGMENT_COLOR and casing.line.width > line.line.width


def test_ride_figure_uses_osm_for_outdoor_ride():
    fig, name = ride_figure(points([59.3, 59.4], [18.0, 18.1]), "Ride", [WATOPIA])
    assert name == "OpenStreetMap"
    assert fig.layout.map.style == "open-street-map"


def test_faded_colour_is_the_colour_at_map_opacity_over_white():
    assert faded("#000000", 0.6) == "#666666"
    assert faded("#ffffff", 0.6) == "#ffffff"
    assert faded("#0884e2", 1.0) == "#0884e2"
