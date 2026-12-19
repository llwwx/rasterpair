"""Detection corpus: image–label pairs with generator-side ground truth (written to _cache/).

Every pair records the label-pixel -> image-pixel transform ``t`` the generator *intended*, the
encoding used on each side, CRS truth and valid-mask truth. Ground truth never calls rasterpair.
"""

from __future__ import annotations

import json
import math
import shutil

import numpy as np
from common import CACHE, compose, miou, true_drift

from tools.scenes import make_scene, rasterize, render_image
from tools.tiffgen import AREA, POINT, Geo, write_envi, write_png, write_tiff, write_world

N = 256
GSD = {"building": 0.5, "road": 0.5, "farmland": 10.0, "change": 2.0}
DRIFT_TOL = 0.05
VALID_TOL = 0.90
CORPUS = CACHE / "corpus"
HALF = (1.0, 0.0, -0.5, 0.0, 1.0, -0.5)


def _north_up(g) -> bool:
    return g[1] == 0 and g[3] == 0 and g[4] < 0


def write_side(path_stem, data, grid, enc, epsg, rng, nodata=None, is_label=False):
    """Write ``data`` georeferenced on ``grid`` (corner semantics) with encoding ``enc``."""
    a, b, c, d, e, f = grid
    if enc in ("area_tp", "point_tp", "norastertype", "bigtiff_mm", "point_uncomp") and not _north_up(grid):
        enc = "matrix"
    kw = {"compression": int(rng.choice([1, 8])), "nodata": nodata}
    if enc == "area_tp":
        geo = Geo(epsg=epsg, raster_type=AREA, origin=(c, f), pixel=(a, -e))
    elif enc == "point_tp":
        geo = Geo(epsg=epsg, raster_type=POINT, origin=(c + 0.5 * a, f + 0.5 * e), pixel=(a, -e))
    elif enc == "point_uncomp":  # the half-pixel bug: corner numbers tagged PixelIsPoint
        geo = Geo(epsg=epsg, raster_type=POINT, origin=(c, f), pixel=(a, -e))
    elif enc == "norastertype":
        geo = Geo(epsg=epsg, raster_type=None, origin=(c, f), pixel=(a, -e))
    elif enc == "bigtiff_mm":
        geo = Geo(epsg=epsg, raster_type=AREA, origin=(c, f), pixel=(a, -e))
        kw.update(bigtiff=True, byteorder=">", tile=64, compression=8)
    elif enc == "matrix":
        geo = Geo(epsg=epsg, raster_type=AREA, matrix=grid)
    elif enc == "matrix_point":
        g2 = compose(grid, (1.0, 0.0, 0.5, 0.0, 1.0, 0.5))
        geo = Geo(epsg=epsg, raster_type=POINT, matrix=g2)
    elif enc == "png_world":
        p = path_stem.with_suffix(".png")
        write_png(p, data)
        cx, cy = a * 0.5 + b * 0.5 + c, d * 0.5 + e * 0.5 + f
        write_world(p.with_suffix(".pgw"), a, d, b, e, cx, cy)
        return p
    elif enc == "envi":
        return write_envi(path_stem.with_suffix(".img"), data, ulx=c, uly=f, px=a, py=-e, nodata=nodata)
    else:
        raise ValueError(enc)
    p = path_stem.with_suffix(".tif")
    if data.ndim == 3 and data.shape[2] == 3 and kw["compression"] == 8:
        kw["predictor"] = 2
    write_tiff(p, data, geo=geo, **kw)
    return p


IMG_ENC = ["area_tp", "point_tp", "matrix", "matrix_point", "norastertype", "bigtiff_mm", "envi"]
LBL_ENC = ["area_tp", "point_tp", "matrix", "matrix_point", "norastertype", "bigtiff_mm", "png_world"]


def plan(rng):
    """(category, defect_flag, t, extra) specifications."""
    specs = []
    for _ in range(70):
        specs.append(("healthy", {}))
    for _ in range(14):
        specs.append(("healthy_collar", {}))
    for _ in range(16):  # sub-threshold residual offsets: still healthy
        d = rng.uniform(0.002, 0.03)
        specs.append(("healthy_subtol", {"t": (1.0, 0.0, d * rng.choice([-1, 1]), 0.0, 1.0, d * rng.choice([-1, 1]))}))
    for _ in range(20):
        specs.append(("half_area_point", {}))
    for _ in range(24):
        dx, dy = rng.uniform(0.06, 1.5) * rng.choice([-1, 1]), rng.uniform(0.0, 1.0) * rng.choice([-1, 1])
        specs.append(("shift", {"t": (1.0, 0.0, dx, 0.0, 1.0, dy)}))
    for _ in range(18):
        drift = rng.uniform(0.08, 4.0)
        s = 1.0 + drift / N * rng.choice([-1, 1])
        specs.append(("scale", {"t": (s, 0.0, 0.0, 0.0, s, 0.0)}))
    for _ in range(14):
        drift = rng.uniform(0.08, 4.0)
        th = drift / (N / 2 * math.sqrt(2)) * rng.choice([-1, 1])
        cth, sth = math.cos(th), math.sin(th)
        cx = cy = N / 2
        specs.append(("rotate", {"t": (cth, -sth, cx - cth * cx + sth * cy, sth, cth, cy - sth * cx - cth * cy)}))
    for _ in range(10):  # rotation pinned at the shared UL corner: origin and pixel size unchanged
        drift = rng.uniform(0.08, 4.0)
        th = drift / (N * math.sqrt(2)) * rng.choice([-1, 1])
        specs.append(("rotate_ul", {"t": (math.cos(th), -math.sin(th), 0.0, math.sin(th), math.cos(th), 0.0)}))
    for _ in range(10):
        specs.append(("flip", {"t": (1.0, 0.0, 0.0, 0.0, -1.0, float(N))}))
    for _ in range(10):
        specs.append(("zone", {}))
    for _ in range(14):
        specs.append(("collar", {}))
    for _ in range(8):
        specs.append(("shape", {}))
    for _ in range(8):
        specs.append(("sidecar_conflict", {}))
    return specs


def collar_mask(rng):
    jj, ii = np.mgrid[0:N, 0:N] + 0.5
    th = math.radians(rng.uniform(-20, 20))
    across = (ii - N / 2) * math.cos(th) - (jj - N / 2) * math.sin(th)
    return np.abs(across) < N * rng.uniform(0.22, 0.4)


def build(seed: int = 7) -> list[dict]:
    rng = np.random.default_rng(seed)
    shutil.rmtree(CORPUS, ignore_errors=True)
    CORPUS.mkdir(parents=True)
    records = []
    for k, (cat, extra) in enumerate(plan(rng)):
        kind = list(GSD)[k % 4]
        gsd = GSD[kind]
        origin = (500000.0 + 3000.0 * k, 4000000.0 - 1000.0 * (k % 7))
        sc = make_scene(kind, seed=1000 + k, origin=origin, size_m=N * gsd)
        gi = sc.grid(N)
        t = extra.get("t", (1.0, 0.0, 0.0, 0.0, 1.0, 0.0))
        img_enc = str(rng.choice(IMG_ENC))
        lbl_enc = str(rng.choice(LBL_ENC))
        epsg_i = epsg_l = 32650
        img_nodata = lbl_nodata = None
        mask = None
        lw = lh = N
        if cat == "half_area_point":
            t = HALF
            lbl_enc = "point_uncomp"
        if cat == "zone":
            epsg_l = 32651
        if cat in ("collar", "healthy_collar"):
            mask = collar_mask(rng)
            img_nodata = 0
            if img_enc in ("png_world",):
                img_enc = "area_tp"
        if cat == "shape":
            lw = lh = N // 2
        gl = compose(gi, t)
        if cat == "shape":
            gl = compose(gi, (2.0, 0.0, 0.0, 0.0, 2.0, 0.0))
        d = CORPUS / f"p{k:03d}_{cat}"
        d.mkdir()
        img = render_image(sc, gi, N, N, seed=k)
        if mask is not None:
            img[~mask] = 0
        img_path = write_side(d / "img", img, gi, img_enc, epsg_i, rng, nodata=img_nodata)
        if cat == "zone":
            other = make_scene(kind, seed=5000 + k, origin=origin, size_m=N * gsd)
            lab = rasterize(other, gl, lw, lh)
        else:
            lab = rasterize(sc, gl, lw, lh)
        if cat == "healthy_collar":
            lab = lab.copy()
            lab[~mask] = 255
            lbl_nodata = 255
            if lbl_enc in ("png_world",):
                lbl_enc = "area_tp"
        lbl_path = write_side(d / "label", lab, gl if lbl_enc != "point_uncomp" else gi, lbl_enc, epsg_l, rng,
                              nodata=lbl_nodata, is_label=True)
        if cat == "sidecar_conflict":
            # stale .tfw next to the image disagreeing with internal tags by one pixel
            if img_path.suffix == ".tif":
                a, b, c, dd, e, f = gi
                write_world(img_path.with_suffix(".tfw"), a, dd, b, e, c + 1.5 * a, f + 0.5 * e)
            else:
                cat = "healthy"
        # ---- ground truth
        drift = true_drift(t, N, N) if cat != "shape" else 0.0
        if cat in ("collar",):
            vi = float(mask.mean())
        else:
            vi = 1.0
        defect = (
            drift >= DRIFT_TOL
            or epsg_i != epsg_l
            or vi < VALID_TOL
            or cat in ("shape", "sidecar_conflict")
        )
        truth_img = rasterize(sc, gi, N, N)
        damage = None
        if cat != "shape":
            damage = 1.0 - miou(truth_img, lab if lab.shape == truth_img.shape else truth_img, sc.n_classes,
                                valid=(lab != 255))
        records.append({
            "id": k, "category": cat, "kind": kind, "image": img_path.as_posix(), "label": lbl_path.as_posix(),
            "img_enc": img_enc, "lbl_enc": lbl_enc, "t": list(t), "drift_true": drift, "crs_true": [epsg_i, epsg_l],
            "valid_iou_true": vi, "defect": bool(defect), "damage_miou": damage,
        })
    (CORPUS / "truth.json").write_text(json.dumps(records, indent=1), encoding="utf-8")
    return records


# ---------------------------------------------------------------- batch-pairing corpus
BATCH = CACHE / "batch_corpus"


def build_batch(seed: int = 11, n_tiles: int = 160) -> dict:
    """Directory pair with injected pairing defects and name variants; tiny 8x8 tiles."""
    rng = np.random.default_rng(seed)
    shutil.rmtree(BATCH, ignore_errors=True)
    tiny = np.zeros((8, 8), np.uint8)

    def put(root, split, name, k, dup_of=None):
        o = (500000.0 + 100.0 * (dup_of if dup_of is not None else k), 4000000.0)
        write_tiff(BATCH / root / split / name, tiny, geo=Geo(epsg=32650, raster_type=AREA, origin=o, pixel=(1.0, 1.0)))

    truth = {"pairs": [], "orphan_images": [], "orphan_labels": [], "collisions": [], "cross_split": []}
    for k in range(n_tiles):
        split = "train" if k % 5 else "val"
        r = rng.random()
        iname, lname = f"tile_{k:04d}_img.tif", f"tile_{k:04d}_label.tif"
        if r < 0.15:  # name variants that must still pair (case, separators, role tokens)
            iname = rng.choice([f"Tile-{k:04d}-RGB.TIF", f"TILE_{k:04d}_image.tif", f"tile.{k:04d}.sat.tif"])
            lname = rng.choice([f"tile_{k:04d}_mask.tif", f"Tile-{k:04d}_GT.tif", f"tile_{k:04d}.tif"])
        if r > 0.94:
            put("images", split, iname, k)
            truth["orphan_images"].append(k)
            continue
        if 0.88 < r <= 0.94:
            put("labels", split, lname, k)
            truth["orphan_labels"].append(k)
            continue
        put("images", split, iname, k)
        put("labels", split, lname, k)
        if 0.82 < r <= 0.88:  # second product for the same tile -> many-to-one collision
            put("images", split, f"tile_{k:04d}_rgb.tif", k)
            truth["collisions"].append(k)
            continue
        truth["pairs"].append(k)
        if 0.78 < r <= 0.82:  # same tile duplicated into the other split
            other = "val" if split == "train" else "train"
            put("images", other, f"tile_{k:04d}_img.tif", k)
            put("labels", other, f"tile_{k:04d}_label.tif", k)
            truth["cross_split"].append(k)
    (BATCH / "truth.json").write_text(json.dumps(truth), encoding="utf-8")
    return truth


if __name__ == "__main__":
    recs = build()
    print(len(recs), "pairs;", sum(r["defect"] for r in recs), "defective")
    t = build_batch()
    print({k: len(v) for k, v in t.items()})
