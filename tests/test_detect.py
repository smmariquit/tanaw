import numpy as np

from tanaw import detect


def stack_with_reclaimed_block(first_land_idx):
    """Sea on the left half, land on the right. A 12x12 px block of sea turns to land from one year on."""
    years = [2019, 2020, 2021, 2022]
    s = np.full((4, 40, 40), -0.5, np.float32)
    s[:, :, :20] = 0.5
    s[first_land_idx:, 10:22, 10:20] = -0.5
    return s, years


def test_change_is_found_and_dated():
    s, years = stack_with_reclaimed_block(2)
    changes, labels, sea = detect.find_changes(s, years, min_ha=0.5, coast_m=1000, sea_radius_px=2, pond_ha=0)
    assert len(changes) == 1
    c = changes[0]
    assert c["direction"] == "water to land"
    assert c["first_year"] == 2021
    assert c["area_ha"] == 1.2


def test_small_change_is_dropped():
    s, years = stack_with_reclaimed_block(2)
    s[:3, 30:33, 5:8] = -0.5  # a 9 px islet that floods in the last year, 0.09 ha
    changes, *_ = detect.find_changes(s, years, min_ha=0.5, coast_m=1000, sea_radius_px=2, pond_ha=0)
    assert [c["direction"] for c in changes] == ["water to land"]


def test_change_far_from_the_coast_is_dropped():
    years = [2019, 2020]
    s = np.full((2, 40, 40), 0.5, np.float32)
    s[:, :, 30:] = -0.5  # sea on the left, land on the right
    s[1, 10:22, 0:8] = -0.5  # 96 px of sea turns to land, at least 220 m from the coast
    assert detect.find_changes(s, years, coast_m=100, sea_radius_px=2, pond_ha=0)[0] == []
    assert len(detect.find_changes(s, years, coast_m=1000, sea_radius_px=2, pond_ha=0)[0]) == 1


def test_a_flicker_before_the_last_year_is_not_the_first_year():
    s, years = stack_with_reclaimed_block(3)
    s[1, 10:22, 10:20] = -0.5  # one-year flicker to land, back to water, then land for good
    changes, *_ = detect.find_changes(s, years, sea_radius_px=2, pond_ha=0)
    assert changes[0]["first_year"] == 2022


def test_mud_is_not_land():
    s, years = stack_with_reclaimed_block(1)
    nir = np.full(s.shape, 0.2, np.float32)
    nir[:, :, :20] = 0.03
    nir[1:, 10:22, 10:20] = 0.05  # MNDWI says land but NIR says turbid water
    assert detect.find_changes(s, years, nir_stack=nir, sea_radius_px=2, pond_ha=0)[0] == []
    nir[1:, 10:22, 10:20] = 0.2
    assert len(detect.find_changes(s, years, nir_stack=nir, sea_radius_px=2, pond_ha=0)[0]) == 1


def test_a_small_pond_is_not_coast():
    years = [2019, 2020]
    s = np.full((2, 40, 40), -0.5, np.float32)
    s[:, :, :20] = 0.5  # 8 ha of sea
    s[:, 10:22, 28:38] = 0.5  # a 1.2 ha pond that fills in
    s[1, 10:22, 28:38] = -0.5
    assert len(detect.find_changes(s, years, sea_radius_px=2, pond_ha=0)[0]) == 1
    assert detect.find_changes(s, years, sea_radius_px=2, pond_ha=2)[0] == []


def test_pin_labels():
    big = detect.SMALL_BUDGET * 2
    assert detect.label_pin(50, "CONSTRUCTION OF DIKE", big) == "change seen"
    assert detect.label_pin(900, "CONSTRUCTION OF DRAINAGE SYSTEM", big) == "too small to see at 10 meters"
    assert detect.label_pin(900, "CONSTRUCTION OF DIKE", 5_000_000) == "too small to see at 10 meters"
    assert detect.label_pin(900, "CONSTRUCTION OF DIKE", big) == "no change seen"
    assert detect.label_pin(None, "CONSTRUCTION OF DIKE", big) == "no change seen"
    assert detect.label_pin(150, "DRAINAGE", None) == "change seen"


def test_true_color_fills_gaps_and_scales():
    rgb = np.full((3, 4, 4), 0.1, np.float32)
    rgb[:, 0, 0] = np.nan
    rgb[:, 1, 1] = 0.9  # brighter than the stretch, so it clips
    img = detect.true_color(rgb)
    assert img.shape == (4, 4, 3) and img.dtype == np.uint8
    assert tuple(img[0, 0]) == (128, 128, 128)
    assert tuple(img[1, 1]) == (255, 255, 255)
    assert tuple(img[2, 2]) == (89, 89, 89)
    assert detect.true_color(rgb, zoom=4).shape == (16, 16, 3)
