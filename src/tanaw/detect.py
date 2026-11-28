"""Pure numpy logic for change detection and pin labels. No network and no files."""
import re

import numpy as np
from scipy import ndimage as ndi

PIXEL_M = 10
LABELS = ("change seen", "no change seen", "too small to see at 10 meters")

# Kinds of work that are narrower than one 10 meter pixel or that repair what's already there.
SMALL_KINDS = re.compile(
    r"DRAIN|CULVERT|CANAL|CREEK|SLOPE PROTECTION|REVETMENT|SHEET ?PIL|GROUNDSILL|PUMP|GATE|"
    r"RIPRAP|REHABILIT|REPAIR|MAINTENANCE|DESILT|DECLOG|IMPROVEMENT|WIDENING",
    re.I,
)
SMALL_BUDGET = 100_000_000  # pesos


def mndwi(green, swir):
    total = green + swir
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(total > 0, (green - swir) / total, np.nan).clip(-1, 1)


def composite(stack, min_obs=3):
    """Median over scenes (axis 0), ignoring NaN. Pixels with too few clear looks stay NaN."""
    out = np.nanmedian(stack, axis=0)
    out[np.sum(~np.isnan(stack), axis=0) < min_obs] = np.nan
    return out


def sea_mask(water, radius_px=5):
    """The largest water body after opening away channels narrower than about 2*radius_px pixels."""
    y, x = np.ogrid[-radius_px : radius_px + 1, -radius_px : radius_px + 1]
    padded = np.pad(water, radius_px, mode="edge")  # so the image border doesn't count as coast
    opened = ndi.binary_opening(padded, structure=(x * x + y * y) <= radius_px**2)[radius_px:-radius_px, radius_px:-radius_px]
    lab, n = ndi.label(opened)
    if n == 0:
        return opened
    sizes = ndi.sum(opened, lab, range(1, n + 1))
    return lab == (1 + int(np.argmax(sizes)))


def coast_distance_m(sea):
    """Distance in metres from every pixel to the sea edge."""
    return np.where(sea, ndi.distance_transform_edt(sea), ndi.distance_transform_edt(~sea)) * PIXEL_M


def true_color(rgb, zoom=1, gain=3.5):
    """Reflectance (3, H, W) to an 8 bit picture (H*zoom, W*zoom, 3). Unobserved pixels come out mid gray."""
    img = np.clip(np.nan_to_num(rgb, nan=0.5 / gain) * gain, 0, 1)
    if zoom > 1:
        img = np.clip(ndi.zoom(img, (1, zoom, zoom), order=3), 0, 1)
    return (img.transpose(1, 2, 0) * 255).round().astype(np.uint8)


def first_year(water_stack, valid_stack, after_water, years):
    """First year from which the pixel stays in its final (after) state. Unobserved years don't break a run."""
    match = (water_stack == after_water) | ~valid_stack
    stays = np.flip(np.cumprod(np.flip(match, 0), 0), 0).astype(bool)
    return np.asarray(years)[np.argmax(stays, axis=0)]


def big_water(water, min_ha):
    """Water pixels that sit in a water body of at least min_ha."""
    lab, _ = ndi.label(water, structure=np.ones((3, 3)))
    return water & (np.bincount(lab.ravel())[lab] * PIXEL_M**2 / 1e4 >= min_ha)


def find_changes(index_stack, years, threshold=0.0, min_ha=0.5, coast_m=1000, sea_radius_px=5,
                 nir_stack=None, nir_water=0.1, pond_ha=10):
    """index_stack is (years, H, W) of MNDWI with NaN where unobserved. First is before, last is after.

    nir_stack has the same shape in NIR reflectance. An end state counts only where NIR agrees with
    MNDWI (water is below nir_water, land is above), and water bodies under pond_ha are ignored.
    A change patch is kept if any pixel of it lies within coast_m of the before-period coastline.
    Returns (list of dicts, label raster, sea mask).
    """
    valid = ~np.isnan(index_stack)
    water = np.where(valid, index_stack, -1) > threshold
    sure = np.ones_like(water) if nir_stack is None else (nir_stack <= nir_water) == water
    sure = sure[0] & sure[-1]
    pond0, pond1 = big_water(water[0], pond_ha), big_water(water[-1], pond_ha)
    both = valid[0] & valid[-1]
    sea = sea_mask(water[0] & valid[0], sea_radius_px)
    near = coast_distance_m(sea) <= coast_m
    years_of = first_year(water, valid, water[-1], years)
    keep = np.ones((3, 3), bool)
    out, labels = [], np.zeros(water[0].shape, np.int32)
    for direction, mask in (
        ("water to land", pond0 & ~water[-1]),
        ("land to water", ~water[0] & pond1),
    ):
        mask = ndi.binary_opening(mask & both & sure, structure=keep)
        lab, n = ndi.label(mask, structure=keep)
        touches = ndi.maximum(near, lab, range(1, n + 1))
        for i in range(1, n + 1):
            px = lab == i
            ha = px.sum() * PIXEL_M**2 / 1e4
            if ha < min_ha or not touches[i - 1]:
                continue
            labels[px] = len(out) + 1
            out.append({"id": len(out) + 1, "direction": direction, "area_ha": round(float(ha), 2),
                        "first_year": int(np.median(years_of[px]))})
    return out, labels, sea


def label_pin(dist_to_change_m, description, budget, pin_m=200):
    """Exactly one of LABELS. The order is change nearby, then too small, then nothing seen."""
    if dist_to_change_m is not None and dist_to_change_m <= pin_m:
        return "change seen"
    if SMALL_KINDS.search(description or "") or not budget or budget < SMALL_BUDGET:
        return "too small to see at 10 meters"
    return "no change seen"
