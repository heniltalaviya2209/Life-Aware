"""Tests for lifeaware.zones.ZoneMap (fake polygons)."""

import numpy as np
import pytest

from lifeaware.zones import ZoneMap

SQUARE_ZONES = {
    "sofa": [[0, 0], [100, 0], [100, 100], [0, 100]],
    "floor": [[0, 100], [200, 100], [200, 200], [0, 200]],
}


def test_point_inside_a_zone():
    assert ZoneMap(SQUARE_ZONES).zone_of(50, 50) == "sofa"
    assert ZoneMap(SQUARE_ZONES).zone_of(150, 150) == "floor"


def test_point_outside_all_zones_is_none():
    assert ZoneMap(SQUARE_ZONES).zone_of(150, 50) is None


def test_point_on_an_edge_counts_as_inside():
    assert ZoneMap(SQUARE_ZONES).zone_of(100, 50) == "sofa"


def test_first_zone_wins_when_zones_overlap():
    zones = ZoneMap({"bed": [[0, 0], [10, 0], [10, 10], [0, 10]],
                     "floor": [[0, 0], [20, 0], [20, 20], [0, 20]]})

    assert zones.zone_of(5, 5) == "bed"
    assert zones.zone_of(15, 15) == "floor"


def test_non_rectangular_polygon():
    triangle = ZoneMap({"corner": [[0, 0], [100, 0], [0, 100]]})

    assert triangle.zone_of(10, 10) == "corner"
    assert triangle.zone_of(90, 90) is None


def test_no_zones_means_unknown():
    assert ZoneMap().zone_of(1, 1) is None
    assert ZoneMap(None).zone_of(1, 1) is None


def test_zone_needs_three_points():
    with pytest.raises(ValueError):
        ZoneMap({"line": [[0, 0], [10, 10]]})


def test_draw_returns_a_marked_copy():
    frame = np.zeros((200, 200, 3), dtype=np.uint8)

    drawn = ZoneMap(SQUARE_ZONES).draw(frame)

    assert drawn.shape == frame.shape
    assert drawn.any()  # something was drawn
    assert not frame.any()  # the original frame is untouched


# --- Zones as fractions of the picture (any camera resolution) ---

FRACTION_ZONES = {
    "sofa": [[0.1, 0.4], [0.5, 0.4], [0.5, 0.8], [0.1, 0.8]],
    "floor": [[0.0, 0.8], [1.0, 0.8], [1.0, 1.0], [0.0, 1.0]],
}
SIZES = [(640, 480), (1280, 720), (1920, 1080)]


@pytest.mark.parametrize("size", SIZES)
def test_fraction_zones_give_the_same_answer_at_every_resolution(size):
    width, height = size
    zones = ZoneMap(FRACTION_ZONES)

    assert zones.zone_of(0.3 * width, 0.6 * height, frame_size=size) == "sofa"
    assert zones.zone_of(0.5 * width, 0.9 * height, frame_size=size) == "floor"
    assert zones.zone_of(0.8 * width, 0.2 * height, frame_size=size) is None


def test_old_pixel_zones_are_scaled_to_a_bigger_picture():
    # Pixel zone for 640x480: left half of the picture.
    zones = ZoneMap({"sofa": [[0, 0], [320, 0], [320, 480], [0, 480]]})

    # At 1280x720 the left half goes up to x = 640.
    assert zones.zone_of(600, 700, frame_size=(1280, 720)) == "sofa"
    assert zones.zone_of(700, 100, frame_size=(1280, 720)) is None


def test_pixel_zones_without_frame_size_work_as_before():
    zones = ZoneMap({"sofa": [[0, 0], [320, 0], [320, 480], [0, 480]]})

    assert zones.zone_of(300, 400) == "sofa"
    assert zones.zone_of(320, 240) == "sofa"  # edge still counts as inside
    assert zones.zone_of(330, 240) is None


def test_custom_reference_size_for_pixel_zones():
    # Zones clicked on a 1280x720 picture: left half.
    zones = ZoneMap({"sofa": [[0, 0], [640, 0], [640, 720], [0, 720]]}, reference_size=(1280, 720))

    assert zones.to_fractions()["sofa"][1] == [0.5, 0.0]
    assert zones.zone_of(300, 400, frame_size=(640, 480)) == "sofa"


def test_to_fractions_round_trip():
    pixels = ZoneMap({"table": [[320, 240], [640, 240], [640, 480], [320, 480]]})

    fractions = pixels.to_fractions()
    assert fractions == {"table": [[0.5, 0.5], [1.0, 0.5], [1.0, 1.0], [0.5, 1.0]]}
    assert ZoneMap(fractions).to_fractions() == fractions


def test_from_config_uses_the_reference_size():
    config = {"zones": {"sofa": [[0, 0], [640, 0], [640, 720], [0, 720]]},
              "zones_reference_size": [1280, 720]}

    assert ZoneMap.from_config(config).to_fractions()["sofa"][2] == [0.5, 1.0]
    assert ZoneMap.from_config({}).zone_of(1, 1) is None  # no zones at all


def test_draw_scales_fraction_zones_to_a_hd_frame():
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)

    drawn = ZoneMap(FRACTION_ZONES).draw(frame)

    assert drawn.shape == frame.shape
    # The floor outline runs along y = 0.8 * 720 = 576 -> drawn there, not at y = 384 (640x480).
    assert drawn[576, 640].any()
    assert not drawn[384, 900].any()
