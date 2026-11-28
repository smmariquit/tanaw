# Tanaw

Tanaw finds land change of 0.5 ha or more along a coast on Sentinel-2 imagery, dates the change to a year, and lists nearby DPWH flood-control project pins. Each pin gets one label, "change seen", "no change seen" or "too small to see at 10 meters" (one satellite pixel is about 10 meters wide, so narrower work can't be seen). The labels describe what the imagery shows near a pin. They don't say what the project did or didn't do.

This is a first working version. It runs on one bounding box at a time. The demo run is live at https://tanaw.stimmie.dev.

## Run it

```
uv sync --extra dev
uv run tanaw --bbox 120.94 14.46 121.03 14.55 \
  --before 2019-01-01 2019-04-30 --after 2025-01-01 2025-04-30 --preview
uv run pytest
```

The run writes three files to `out/`. With `--preview` it also writes `out/check.png`, which shows the before and after water masks, the change polygons and the pins. With `--shots` it also writes the yearly pictures to `out/shots/` (see "Yearly pictures").

- `changes.geojson` has one polygon per change, with `area_ha`, `direction` and `first_year`.
- `pins.geojson` has one point per pin, with its label, `distance_to_change_m`, the nearest change polygon and the project fields from the export, keyed by `contractId`.
- `map.html` is a static Leaflet page with both layers over an OpenStreetMap basemap. It carries only the pin fields it shows. It needs a network connection to load Leaflet and the tiles. `site/index.html` is the demo's copy of this page, and `site/shots/` holds its pictures. To refresh the demo, run with `--shots` and copy `out/map.html` to `site/index.html` and `out/shots/` to `site/shots/`.

The first run downloads about 600 MB of Sentinel-2 windows into `.cache/`, which git ignores. `--shots` adds small windows for each pin, and the demo's took about 15 minutes on a first run. Later runs reuse it. Each date range has to sit inside one calendar year, and the yearly composites reuse the "before" months for every year in between.

## Demo area

The demo covers 120.94 to 121.03 E and 14.46 to 14.55 N, about 9.7 km by 10 km, on the Manila Bay coast at Pasay, Parañaque and Las Piñas. It was picked because the Pasay reclamation islands appear in this window between 2019 and 2025. It also holds Manila Bay's shore along Baclaran and the Bacoor edge. It doesn't touch Laguna de Bay.

## Method

1. Search the Earth Search STAC catalog (`sentinel-2-l2a`, cloud cover under 50 percent) and read the green, NIR, SWIR1 and scene classification bands as COG windows on a 10 meter UTM grid.
2. Mask nodata and scene classes 0, 1, 3, 8, 9, 10 and 11 (nodata, saturated, cloud shadow, cloud, cirrus and snow), grown by two pixels.
3. Compute MNDWI, (green - SWIR1) / (green + SWIR1), per scene, and keep the NIR reflectance next to it. Take the median per pixel for the before period, each year in between and the after period. A pixel needs at least three clear looks.
4. Call a pixel water when MNDWI is above 0.
5. Take the largest water body in the before period, after removing channels narrower than about 100 m. Its edge is the coastline.
6. A change is water in the before period and land in the after period, or the reverse. A pixel only counts in its before and after state when NIR agrees with MNDWI, so water has NIR reflectance of 0.1 or less and land has more than 0.1 (`--nir-water`). Open water in these composites stays under about 0.07. Sediment plumes, mud and bright roofs read as land or water in MNDWI alone but fall in between, so they're left out. Water bodies smaller than 10 ha (`--pond-ha`) are treated as ponds, not coast, and changes that start or end in them are ignored. Remove specks with a 3 by 3 opening, group pixels into patches, and keep patches of 0.5 ha or more with at least one pixel within 1000 m of the coastline. The whole patch is kept, so a reclaimed island that runs farther out isn't cut.
7. The first year of a pixel is the first yearly composite from which it stays in its final state. A patch gets the median of its pixels.
8. Distances from pins to change polygons are measured in UTM metres.

## Yearly pictures

A pin labeled "change seen" or "no change seen" opens a strip of true-color pictures in its popup, one per year of the run, and a click shows one larger. Pins labeled "too small to see at 10 meters" get none, because a 10 meter pixel shows nothing of them.

With `--shots`, each such pin gets a 60 by 60 pixel window, about 600 meters square, centered on the pin. For each year the run reads the red, green, blue and scene classification bands of that window only, from the same date range as the year's composite and with the same rules as the Method. Scenes need cloud cover under 50 percent, cloudy, shadowed and saturated pixels are masked (grown by two pixels), and a pixel needs at least three clear looks. The picture is the per-pixel median, stretched with a fixed gain and enlarged four times by cubic interpolation. A year is skipped when more than 20 percent of its window has fewer than three clear looks. Each JPEG is 240 pixels square and about 5 to 9 KB. The demo's six pins have 42 pictures, 292 KB in all.

Limits of the pictures.

- One pixel is 10 meters, so the pictures are blurry. Enlarging them adds no detail.
- They show land and water change only. Narrow work such as a drain, a wall or a road cut isn't visible.
- A median can mix scenes from different tides and dates between January and April, so a shoreline can shift between years without any change on the ground.
- The window is built from the pin's published coordinates, which may sit away from the real site.

## Pin source

DPWH projects come from the BetterGov dataset `bettergovph/dpwh-transparency-data`.

- URL: https://huggingface.co/datasets/bettergovph/dpwh-transparency-data/resolve/main/dpwh_transparency_data.parquet
- Dataset page: https://huggingface.co/datasets/bettergovph/dpwh-transparency-data
- Fetched on 2026-11-15, dataset revision `648ea96af4f7625d606fda0b78803917913a26b7`, last modified 2026-01-22.
- License is CC0 1.0, as stated in the dataset card.
- Download the file into `data/`, or pass its path with `--pins`.

The dataset mirrors the DPWH transparency portal. A pin counts as flood control when its category is "Flood Control and Drainage" or its description contains "FLOOD". Rows without coordinates are skipped, and duplicate contract IDs are dropped.

## Labeling rule

Only pins within 1,000 m of the before-period coastline get a label (`--coast-dist`). The detector doesn't look farther inland, so those pins are left out and counted in the run's output.

A pin gets the first label that fits.

1. "change seen" if a change polygon lies within 200 m of the pin.
2. "too small to see at 10 meters" if the description names work that's usually narrower than a pixel or that repairs what's already there (drainage, culvert, canal, creek, slope protection, revetment, sheet piling, groundsill, pump, gate, riprap, rehabilitation, repair, maintenance, desilting, declogging, improvement, widening), or if the budget is under 100 million pesos or missing.
3. "no change seen" for every other pin.

Limits of the rule.

- The keyword and budget test is a guess about size. A large budget can still pay for a thin structure, and a small budget can pay for something wide. Most flood-control work lands in "too small to see at 10 meters" under this rule.
- "No change seen" only means the imagery shows no 0.5 ha change within 200 m. It doesn't say the work wasn't built.
- "Change seen" can come from something other than the project, such as a nearby reclamation.
- The dataset's coordinates aren't checked. Some pins may sit away from the real site.

## Data sources and licenses

- Sentinel-2 L2A from the Earth Search STAC catalog at https://earth-search.aws.element84.com/v1. The data is Copernicus Sentinel data, free and open under the Copernicus terms. The yearly pictures are modified Copernicus Sentinel data, and the page says so.
- OpenStreetMap tiles for the basemap in `map.html`, with data under ODbL by OpenStreetMap contributors.
- BetterGov DPWH data under CC0 1.0, as above.

No other imagery or boundary source is used.

## Known weak spots

- The NIR check trims the muddy fringe of the Pasay patches but not all of it. Wet sand and sediment can sit above 0.1, so the outline can still run a few pixels past the dry sand.
- The 0.1 NIR limit and the 10 ha pond size are picked from this one area. They haven't been tested on other coasts, and a fishpond of more than 10 ha that joins open water would still count as sea.
- Tide changes the shoreline between scenes. The medians soften this and the NIR check removes the dark mangrove-edge flat seen at Las Piñas, but other mudflats can still show small false changes.
- A few scenes (the Jan 2024 granule `S2*_51PTS_20240112` is one) have no public COG and are skipped.
- Years after 2021 have fewer clear scenes, so those composites are thinner.
- Nothing here has been checked against ground truth. The demo output was only compared by eye with true-colour Sentinel-2 images.

## License

MIT. See `LICENSE`.
