"""Regenerate examples/broken and examples/healthy (deterministic; run from the repo root)."""

from __future__ import annotations

import math
import shutil
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tools.scenes import make_scene, rasterize, render_image  # noqa: E402
from tools.tiffgen import AREA, POINT, Geo, write_envi, write_png, write_tiff, write_world  # noqa: E402

EX = ROOT / "examples"
N = 512


def img_tif(path, scene, grid, n=N, seed=0, nodata=None, mask=None, **kw):
    rgb = render_image(scene, grid, n, n, seed=seed)
    if mask is not None:
        rgb[~mask] = 0
    write_tiff(
        path,
        rgb,
        geo=Geo(
            epsg=kw.pop("epsg", 32650),
            raster_type=kw.pop("raster_type", AREA),
            origin=(grid[2], grid[5]),
            pixel=(grid[0], -grid[4]),
        ),
        nodata=nodata,
        compression=8,
        predictor=2,
        **kw,
    )


def lbl_tif(path, scene, grid, n=N, geo=None, **kw):
    lab = rasterize(scene, grid, n, n)
    geo = geo or Geo(epsg=32650, raster_type=AREA, origin=(grid[2], grid[5]), pixel=(grid[0], -grid[4]))
    write_tiff(path, lab, geo=geo, compression=8, **kw)


def main() -> None:
    for sub in ("broken", "healthy"):
        shutil.rmtree(EX / sub, ignore_errors=True)
    gsd = 0.5
    ORIGIN = (500000.0, 4000000.0)

    def grid(px=gsd, origin=ORIGIN):
        return (px, 0.0, origin[0], 0.0, -px, origin[1])

    b = EX / "broken"
    # 1. PixelIsArea image vs PixelIsPoint label carrying identical tiepoint numbers -> 0.5 px shift
    sc = make_scene("building", seed=1, size_m=N * gsd)
    g = grid()
    img_tif(b / "half_pixel_area_point" / "building_img.tif", sc, g, seed=1)
    g_lbl_true = (gsd, 0.0, ORIGIN[0] - 0.5 * gsd, 0.0, -gsd, ORIGIN[1] + 0.5 * gsd)
    lbl_tif(
        b / "half_pixel_area_point" / "building_label.tif",
        sc,
        g_lbl_true,
        geo=Geo(epsg=32650, raster_type=POINT, origin=ORIGIN, pixel=(gsd, gsd)),
    )
    # 2. sliding-window crop with float rounding -> sub-pixel translation (0.3, 0.2) px
    sc = make_scene("road", seed=2, size_m=N * gsd)
    img_tif(b / "window_rounding" / "road_img.tif", sc, grid(), seed=2)
    o2 = (ORIGIN[0] + 0.3 * gsd, ORIGIN[1] - 0.2 * gsd)
    lbl_tif(b / "window_rounding" / "road_label.tif", sc, grid(origin=o2))
    # 3. resolution micro-mismatch: aligned at UL, ~2 px at LR
    sc = make_scene("farmland", seed=3, size_m=N * 10.0)
    img_tif(b / "resolution_drift" / "farmland_img.tif", sc, grid(10.0), seed=3)
    lbl_tif(b / "resolution_drift" / "farmland_label.tif", sc, grid(10.0 * 1.004))
    # 4. north-south flip: label stored bottom-up (positive y scale), physically consistent
    sc = make_scene("building", seed=4, size_m=N * gsd)
    img_tif(b / "north_south_flip" / "building_img.tif", sc, grid(), seed=4)
    g_flip = (gsd, 0.0, ORIGIN[0], 0.0, gsd, ORIGIN[1] - N * gsd)
    lab = rasterize(sc, g_flip, N, N)
    write_tiff(
        b / "north_south_flip" / "building_label.tif",
        lab,
        compression=8,
        geo=Geo(epsg=32650, raster_type=AREA, matrix=g_flip),
    )
    # 5. same numbers, different UTM zone (label belongs to another place)
    sc = make_scene("change", seed=5, size_m=N * 2.0)
    other = make_scene("change", seed=55, size_m=N * 2.0)
    img_tif(b / "utm_zone_mismatch" / "change_t2_img.tif", sc, grid(2.0), seed=5)
    lbl_tif(
        b / "utm_zone_mismatch" / "change_label.tif",
        other,
        grid(2.0),
        geo=Geo(epsg=32651, raster_type=AREA, origin=ORIGIN, pixel=(2.0, 2.0)),
    )
    # 6. oblique swath with NoData collars vs full-coverage label
    sc = make_scene("farmland", seed=6, size_m=N * 10.0)
    jj, ii = np.mgrid[0:N, 0:N] + 0.5
    t = math.radians(12)
    across = (ii - N / 2) * math.cos(t) - (jj - N / 2) * math.sin(t)
    mask = np.abs(across) < N * 0.29
    img_tif(b / "oblique_nodata" / "swath_img.tif", sc, grid(10.0), seed=6, nodata=0, mask=mask)
    lbl_tif(b / "oblique_nodata" / "swath_label.tif", sc, grid(10.0))

    # ---- batch directory: orphans, collisions, cross-split duplicates, a misaligned pair
    bb = b / "batch"
    n = 256
    for k, split in [
        (0, "train"),
        (1, "train"),
        (2, "train"),
        (3, "train"),
        (4, "train"),
        (6, "train"),
        (2, "val"),
        (10, "val"),
        (11, "val"),
    ]:
        o = (ORIGIN[0] + 1000.0 * k, ORIGIN[1])
        sc = make_scene("building", seed=100 + k, origin=o, size_m=n * gsd)
        gk = grid(origin=o)
        img_tif(bb / "images" / split / f"tile_{k:03d}_img.tif", sc, gk, n=n, seed=k)
        if k == 6:
            continue  # orphan image: label missing
        if k == 10:  # half-pixel Area/Point mix inside the batch
            g_true = (gsd, 0.0, o[0] - 0.5 * gsd, 0.0, -gsd, o[1] + 0.5 * gsd)
            lbl_tif(
                bb / "labels" / split / f"tile_{k:03d}_label.tif",
                sc,
                g_true,
                n=n,
                geo=Geo(epsg=32650, raster_type=POINT, origin=o, pixel=(gsd, gsd)),
            )
            continue
        lbl_tif(bb / "labels" / split / f"tile_{k:03d}_label.tif", sc, gk, n=n)
    # collision: a second product for tile_003 maps to the same stem
    sc = make_scene("building", seed=103, origin=(ORIGIN[0] + 3000.0, ORIGIN[1]), size_m=n * gsd)
    img_tif(
        bb / "images" / "train" / "tile_003_rgb.tif", sc, grid(origin=(ORIGIN[0] + 3000.0, ORIGIN[1])), n=n, seed=33
    )
    # orphan label
    sc = make_scene("building", seed=199, origin=(ORIGIN[0] + 99000.0, ORIGIN[1]), size_m=n * gsd)
    lbl_tif(bb / "labels" / "train" / "tile_099_label.tif", sc, grid(origin=(ORIGIN[0] + 99000.0, ORIGIN[1])), n=n)

    # ---- healthy control set
    h = EX / "healthy"
    sc = make_scene("building", seed=11, size_m=N * gsd)
    img_tif(h / "building_area" / "building_img.tif", sc, grid(), seed=11)
    lbl_tif(h / "building_area" / "building_label.tif", sc, grid())
    # PixelIsPoint label whose tiepoint is the pixel centre: physically identical grid
    sc = make_scene("farmland", seed=12, size_m=N * 10.0)
    img_tif(h / "farmland_point_compensated" / "farmland_img.tif", sc, grid(10.0), seed=12)
    lbl_tif(
        h / "farmland_point_compensated" / "farmland_label.tif",
        sc,
        grid(10.0),
        geo=Geo(epsg=32650, raster_type=POINT, origin=(ORIGIN[0] + 5.0, ORIGIN[1] - 5.0), pixel=(10.0, 10.0)),
    )
    # big-endian tiled BigTIFF label
    sc = make_scene("road", seed=13, size_m=N * gsd)
    img_tif(h / "road_bigtiff_mm" / "road_img.tif", sc, grid(), seed=13)
    lbl_tif(h / "road_bigtiff_mm" / "road_label.tif", sc, grid(), bigtiff=True, byteorder=">", tile=128)
    # PNG + world file label (centre-anchored) against a GeoTIFF image
    sc = make_scene("change", seed=14, size_m=N * 2.0)
    img_tif(h / "change_worldfile" / "change_t2_img.tif", sc, grid(2.0), seed=14)
    write_png(h / "change_worldfile" / "change_label.png", rasterize(sc, grid(2.0), N, N) * 255)
    write_world(h / "change_worldfile" / "change_label.pgw", 2.0, 0.0, 0.0, -2.0, ORIGIN[0] + 1.0, ORIGIN[1] - 1.0)
    # ENVI image + GeoTIFF label
    sc = make_scene("building", seed=15, size_m=N * gsd)
    rgb = render_image(sc, grid(), N, N, seed=15)
    write_envi(h / "envi_pair" / "building_img.img", rgb, ulx=ORIGIN[0], uly=ORIGIN[1], px=gsd, py=gsd)
    lbl_tif(h / "envi_pair" / "building_label.tif", sc, grid())
    total = sum(p.stat().st_size for p in EX.rglob("*") if p.is_file())
    print(f"examples written: {total / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
