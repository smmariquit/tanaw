import argparse
import hashlib
import json
import math
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from pyproj import Transformer
from pystac_client import Client
from rasterio.enums import Resampling
from rasterio.features import shapes
from rasterio.transform import from_origin
from rasterio.vrt import WarpedVRT
from scipy import ndimage as ndi
from shapely.geometry import Point, mapping, shape
from shapely.ops import transform as shp_transform, unary_union

from . import detect

STAC = "https://earth-search.aws.element84.com/v1"
DEFAULT_PINS = "data/dpwh_transparency_data.parquet"
BAD_SCL = [0, 1, 3, 8, 9, 10, 11]  # nodata, saturated, cloud shadow, cloud, cirrus, snow
PIN_FIELDS = ["contractId", "description", "category", "status", "budget", "amountPaid", "progress",
              "contractor", "startDate", "completionDate", "infraYear", "programName", "sourceOfFunds"]
MAP_FIELDS = ("contractId", "description", "status", "budget", "infraYear", "label", "distance_to_change_m")


def grid_for(bbox):
    w, s, e, n = bbox
    epsg = 32600 + int((w + e) / 2 + 180) // 6 + 1
    to_utm = Transformer.from_crs(4326, epsg, always_xy=True)
    xs, ys = zip(to_utm.transform(w, s), to_utm.transform(e, n))
    left, right = math.floor(min(xs) / 10) * 10, math.ceil(max(xs) / 10) * 10
    bottom, top = math.floor(min(ys) / 10) * 10, math.ceil(max(ys) / 10) * 10
    return dict(crs=f"EPSG:{epsg}", transform=from_origin(left, top, 10, 10),
                width=(right - left) // 10, height=(top - bottom) // 10)


def read_band(item, name, grid, resampling):
    asset = item.assets[name]
    meta = asset.extra_fields["raster:bands"][0]
    if item.properties.get("earthsearch:boa_offset_applied"):
        meta = {**meta, "offset": 0.0}  # the listed offset is already baked into the values
    with rasterio.open(asset.href) as src, WarpedVRT(src, src_nodata=0, nodata=0, resampling=resampling, **grid) as vrt:
        dn = vrt.read(1)
    return dn, meta.get("scale", 1.0), meta.get("offset", 0.0)


def scene_index(item, grid, cache):
    """MNDWI and NIR reflectance for one scene on the grid, shape (2, H, W), NaN where cloudy, shadowed or outside the scene."""
    f = cache / f"{item.id}-mndwi-nir.npy"
    if f.exists():
        return np.load(f)
    with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", AWS_NO_SIGN_REQUEST="YES",
                      GDAL_HTTP_USERAGENT="tanaw-dev", CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif"):
        g, gs, go = read_band(item, "green", grid, Resampling.bilinear)
        s, ss, so = read_band(item, "swir16", grid, Resampling.bilinear)
        n, ns, no = read_band(item, "nir", grid, Resampling.bilinear)
        scl, _, _ = read_band(item, "scl", grid, Resampling.nearest)
    bad = ndi.binary_dilation(np.isin(scl, BAD_SCL), iterations=2) | (g == 0) | (s == 0) | (n == 0)
    out = np.stack([detect.mndwi(g * gs + go, s * ss + so), n * ns + no])
    out[:, bad] = np.nan
    out = out.astype(np.float16)
    np.save(f, out)
    return out


def period_composite(client, bbox, start, end, max_cloud, grid, cache):
    items = list(client.search(collections=["sentinel-2-l2a"], bbox=bbox, datetime=f"{start}/{end}",
                               query={"eo:cloud_cover": {"lt": max_cloud}}).items())
    items = [i for i in items if i.assets["green"].href.startswith("https://")]  # a few scenes only have requester-pays JP2
    with ThreadPoolExecutor(8) as pool:
        scenes = list(pool.map(lambda i: scene_index(i, grid, cache), items))
    scenes = [x.astype(np.float32) for x in scenes if np.mean(~np.isnan(x[0])) >= 0.3]
    print(f"{start}..{end}: {len(scenes)} usable scenes of {len(items)} found")
    return detect.composite(np.stack(scenes)), len(scenes)


def pins_in(path, bbox):
    d = pd.read_parquet(Path(path).expanduser()).dropna(subset=["latitude", "longitude"])
    w, s, e, n = bbox
    d = d[d.longitude.between(w, e) & d.latitude.between(s, n)]
    d = d[(d.category == "Flood Control and Drainage") | d.description.str.contains("FLOOD", case=False, na=False)]
    return d.drop_duplicates("contractId")


def to_polygons(labels, grid):
    polys = {}
    for geom, v in shapes(labels, mask=labels > 0, transform=grid["transform"], connectivity=8):
        polys.setdefault(int(v), []).append(shape(geom))
    return {k: unary_union(v) for k, v in polys.items()}


def run(a):
    bbox = a.bbox
    for r in (a.before, a.after):
        assert r[0][:4] == r[1][:4], "each date range must sit inside one calendar year"
    y0, y1 = int(a.before[0][:4]), int(a.after[0][:4])
    years = list(range(y0, y1 + 1))
    grid = grid_for(bbox)
    cache = Path(".cache") / hashlib.md5(json.dumps(bbox).encode()).hexdigest()[:10]
    cache.mkdir(parents=True, exist_ok=True)
    client = Client.open(STAC, headers={"User-Agent": "tanaw-dev"})

    stack = []
    for y in years:
        if y == y0:
            rng = a.before
        elif y == y1:
            rng = a.after
        else:
            rng = (f"{y}{a.before[0][4:]}", f"{y}{a.before[1][4:]}")
        stack.append(period_composite(client, bbox, *rng, a.max_cloud, grid, cache)[0])
    stack = np.stack(stack)

    changes, labels, sea = detect.find_changes(stack[:, 0], years, min_ha=a.min_ha, coast_m=a.coast_dist,
                                               nir_stack=stack[:, 1], nir_water=a.nir_water, pond_ha=a.pond_ha)
    polys = to_polygons(labels, grid)
    to_ll = Transformer.from_crs(grid["crs"], 4326, always_xy=True).transform
    to_utm = Transformer.from_crs(4326, grid["crs"], always_xy=True).transform
    for c in changes:
        c["geometry"] = polys[c["id"]]
    print(f"{len(changes)} change polygons, {sum(c['area_ha'] for c in changes):.1f} ha")

    out = Path(a.out)
    out.mkdir(exist_ok=True)
    fc = {"type": "FeatureCollection", "features": [
        {"type": "Feature", "geometry": mapping(shp_transform(to_ll, c["geometry"])),
         "properties": {k: v for k, v in c.items() if k != "geometry"}} for c in changes]}
    (out / "changes.geojson").write_text(json.dumps(fc))

    # Only pins inside the coastal strip the detector watches get a label.
    coast = detect.coast_distance_m(sea)
    pins, inland = [], 0
    for _, r in pins_in(a.pins, bbox).iterrows():
        pt = Point(to_utm(r.longitude, r.latitude))
        col, row = (int(v) for v in ~grid["transform"] * (pt.x, pt.y))
        if not (0 <= row < coast.shape[0] and 0 <= col < coast.shape[1]) or coast[row, col] > a.coast_dist:
            inland += 1
            continue
        near = min(changes, key=lambda c: c["geometry"].distance(pt), default=None)
        dist = near["geometry"].distance(pt) if near else None
        budget = None if pd.isna(r.budget) else float(r.budget)
        props = {k: (None if pd.isna(r[k]) else str(r[k]) if k.endswith("Date") else r[k]) for k in PIN_FIELDS}
        props = {k: (v.item() if hasattr(v, "item") else v) for k, v in props.items()}
        props.update(province=r.location["province"], region=r.location["region"],
                     label=detect.label_pin(dist, r.description, budget, a.pin_dist),
                     distance_to_change_m=None if dist is None else round(dist),
                     nearest_change_id=near["id"] if near else None,
                     nearest_change_first_year=near["first_year"] if near else None)
        pins.append({"type": "Feature", "geometry": {"type": "Point", "coordinates": [r.longitude, r.latitude]},
                     "properties": props})
    pfc = {"type": "FeatureCollection", "features": pins}
    (out / "pins.geojson").write_text(json.dumps(pfc))
    counts = pd.Series([p["properties"]["label"] for p in pins]).value_counts()
    print(f"{len(pins)} pins within {a.coast_dist:.0f} m of the coast, {inland} farther inland left out\n{counts.to_string()}")

    write_map(out, fc, pfc, bbox, years)
    if a.preview:
        write_preview(out / "check.png", stack[:, 0], labels, sea, pins, grid, to_utm, changes)


def write_map(out, fc, pfc, bbox, years):
    page = (Path(__file__).parent / "map_template.html").read_text()
    blob = lambda x: json.dumps(x).replace("</", "<\\/")
    w, s, e, n = bbox
    shown = {**pfc, "features": [{**f, "properties": {k: f["properties"][k] for k in MAP_FIELDS}} for f in pfc["features"]]}
    page = (page.replace("__CHANGES__", blob(fc)).replace("__PINS__", blob(shown))
            .replace("__BOUNDS__", json.dumps([[s, w], [n, e]])).replace("__YEARS__", f"{years[0]} to {years[-1]}"))
    (out / "map.html").write_text(page)


def write_preview(path, stack, labels, sea, pins, grid, to_utm, changes):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    left, top = grid["transform"].c, grid["transform"].f
    ext = [left, left + grid["width"] * 10, top - grid["height"] * 10, top]
    fig, ax = plt.subplots(1, 3, figsize=(24, 8.5), sharex=True, sharey=True)
    for a_, i, t in ((ax[0], 0, "before"), (ax[1], -1, "after")):
        a_.imshow(np.where(np.isnan(stack[i]), np.nan, stack[i] > 0), cmap="Blues", extent=ext, vmin=-0.5, vmax=1.3)
        a_.set_title(f"{t} water mask (grey is unobserved)")
    ax[2].imshow(sea, cmap="Blues", extent=ext, alpha=0.4)
    dirs = np.zeros(labels.shape)
    for c in changes:
        dirs[labels == c["id"]] = 1 if c["direction"] == "water to land" else 2
    ax[2].imshow(np.ma.masked_equal(dirs, 0), cmap="autumn", extent=ext, vmin=0.5, vmax=2.5, interpolation="nearest")
    colors = {"change seen": "red", "no change seen": "black", "too small to see at 10 meters": "gray"}
    for p in pins:
        x, y = to_utm(*p["geometry"]["coordinates"])
        ax[2].plot(x, y, "o", ms=3, color=colors[p["properties"]["label"]])
    ax[2].set_title("change polygons (red water to land, yellow land to water) and pins")
    fig.tight_layout()
    fig.savefig(path, dpi=70)


def main():
    p = argparse.ArgumentParser(prog="tanaw", description="Find coastal land change on Sentinel-2 and label DPWH flood-control pins.")
    p.add_argument("--bbox", type=float, nargs=4, required=True, metavar=("W", "S", "E", "N"))
    p.add_argument("--before", nargs=2, required=True, metavar=("START", "END"))
    p.add_argument("--after", nargs=2, required=True, metavar=("START", "END"))
    p.add_argument("--pins", default=DEFAULT_PINS)
    p.add_argument("--out", default="out")
    p.add_argument("--max-cloud", type=float, default=50, help="scene cloud cover limit in percent")
    p.add_argument("--min-ha", type=float, default=0.5)
    p.add_argument("--coast-dist", type=float, default=1000, help="metres from the before-period coastline")
    p.add_argument("--nir-water", type=float, default=0.1, help="NIR reflectance that splits water (below) from land (above)")
    p.add_argument("--pond-ha", type=float, default=10, help="ignore water bodies smaller than this many hectares")
    p.add_argument("--pin-dist", type=float, default=200, help="metres from a pin to a change polygon")
    p.add_argument("--preview", action="store_true", help="also write out/check.png (needs matplotlib)")
    run(p.parse_args())
