# rasterpair

[![CI](https://github.com/llwwx/rasterpair/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/llwwx/rasterpair/actions/workflows/ci.yml)

**Pre-training raster–label alignment & batch pairing auditor for remote-sensing datasets.**
Zero runtime dependencies (Python standard library only), no GDAL, no resampling.

[中文说明](README.zh-CN.md) · [ablation report](docs/ablation.md) · [technical report](docs/technical_report.md) · [formal invariants](docs/formal_invariants.md) · [static demo](space/)

Two things break segmentation, change-detection and retrieval training silently, and `rasterpair` answers both before the first epoch:

1. **Is the directory paired correctly?** Orphan images, orphan labels, many-to-one stem collisions (two products mapped onto one label) and the same tile leaking across `train`/`val` — by name and by identical footprint.
2. **Do two `512 × 512` arrays cover the same ground, pixel for pixel?** Grid offset in pixels, the classic half-pixel shift from mixing `PixelIsArea` and `PixelIsPoint`, drift that accumulates toward the far corners from a 0.4 % resolution mismatch, a rotation or a north–south flip, CRS mismatches with identical numbers, and how much of the label falls on NoData collars.

A 0.5-pixel shift that no shape check sees costs **≈ 4.9 mIoU points** of evaluation ceiling and **≈ 4.0 points** (2.9–4.6 across scene types) after training on 512² scenes; boundary F1 at 1-pixel tolerance does not register it at all ([damage study](docs/technical_report.md#2-静默错位的代价)).

## Install

```bash
pip install rasterpair          # or: pip install -e .  from a clone
```

Python ≥ 3.9. The package imports nothing outside the standard library (enforced by `tests/test_contracts.py`).

## Quickstart

```bash
rasterpair check image.tif label.tif                 # one pair, table output
rasterpair check image.tif label.tif --svg pair.svg  # + physical-space overlay
rasterpair batch --images data/images --labels data/labels --json > audit.json
rasterpair info label.tif                            # parsed georeferencing
```

Exit codes: `0` no FAIL, `1` at least one FAIL (with `--strict` also WARN), `2` usage or unreadable input — so a training script can gate on it:

An empty result from both raster globs is a usage error, not a successful audit. Thresholds must satisfy finite `0 <= drift-warn <= drift-fail` and `0 <= valid-fail <= valid-warn <= 1`. SVG exports never overwrite an existing file; batch `--svg-dir` preserves the image-relative directory and extension (e.g. `train/tile.tif.svg`) to prevent cross-split report collisions.

```bash
rasterpair batch --images data/images --labels data/labels || exit 1
```

```text
$ rasterpair check examples/broken/half_pixel_area_point/building_img.tif examples/broken/half_pixel_area_point/building_label.tif
verdict  image             label               offset(px)     drift  validIoU  codes
-------  ----------------  ------------------  -------------  -----  --------  -----
FAIL     building_img.tif  building_label.tif  -0.500,-0.500  0.500  0.996     DRIFT
  [FAIL] DRIFT: max corner drift 0.500 px (origin offset (-0.500, -0.500) px, anchor area/point)
```

Both files carry identical tiepoint and pixel-scale numbers; only `GTRasterTypeGeoKey` differs.

## What is checked

| code | level | meaning |
|---|---|---|
| `DRIFT` | WARN ≥ 0.05 px, FAIL ≥ 0.25 px | max Chebyshev drift at the corners of both grids after anchor normalisation; the message names the cause (anchor mix, origin offset, scale, rotation, axis flip) |
| `CRS` | FAIL | both EPSG codes known and different (`INFO` when one side carries no CRS, e.g. a world file) |
| `VALID` | WARN < 0.90, FAIL < 0.50 | IoU of the NoData-free regions, intersected exactly in map coordinates |
| `SHAPE` | FAIL | array shapes differ |
| `SRC` | WARN | a world file next to a GeoTIFF disagrees with the internal tags |
| `NOGEO` | WARN | a side has no georeferencing |
| batch | FAIL / WARN | collisions and cross-split duplicates (FAIL), orphans (WARN) |

Thresholds are flags (`--drift-warn`, `--drift-fail`, `--valid-warn`, `--valid-fail`); the defaults sit where the measured mIoU loss reaches ≈ 0.6 and ≈ 2.5 points.

Formats: Classic TIFF and BigTIFF in both byte orders (`II`/`MM`), strips or tiles, uncompressed or Deflate, horizontal predictor; GeoTIFF `ModelPixelScale` + `ModelTiepoint` or `ModelTransformation`, `GeoKeyDirectory` (EPSG, `GTRasterTypeGeoKey`), `GDAL_NODATA`; world files (`.tfw`/`.jgw`/`.pgw`/`.wld`) for TIFF/PNG/JPEG; ENVI `.hdr` `map info` with BSQ/BIL/BIP data.

## How it works

Three mechanisms, each kept because the ablation shows it is the only thing catching a class of defects:

- **M1 · pixel-anchor normalisation.** Every georeference is mapped to one canonical corner-anchored affine: `PixelIsPoint` and world files are composed with a `(−½, −½)` pixel translation. Comparing raw numbers instead misses every Area/Point mix and flags every correctly compensated pair.
- **M2 · full-domain drift and valid-region audit.** The label→image pixel map `M = A⁻¹·B` is affine, so its drift field `M(p) − p` is affine and its maximum lies at a grid corner (proof in [formal invariants](docs/formal_invariants.md)); corners of both grids are evaluated, which makes the metric symmetric under swapping image and label. NoData collars are reduced to per-row valid spans and intersected as exact polygons in map space.
- **M3 · deterministic bipartite pairing.** Paths are grouped by `(split, normalised stem)`; any group with more than one file on a side is a collision instead of a silent last-write-wins, and stems or footprints present in several splits are reported as leakage.

Nothing is resampled. The SVG overlay draws every vertex as `affine(i, j)` of an integer lattice point of its own raster; a test inverts every vertex back to pixel space and checks it is integral.

Version 0.2.1 computes relative affine translations by subtracting map origins before inversion, reducing numerical cancellation for large projected coordinates. Verdicts and thresholds are unchanged; sub-micropixel report values may differ from the frozen v1 reference. Python and browser kernels use the same formula.

## Evidence

<!-- table:headline -->
| measure | value |
|---|---:|
| defect recall / false-positive rate (236 pairs) | 0.993 / 0.000 |
| false-positive rate before ablation-driven pruning | 0.426 |
| recall of array-shape check alone | 0.059 |
| batch pairing: pairs / collisions / cross-split recall | 1.00 / 1.00 / 1.00 |
| open a 201 MB TIFF: bytes read, speed-up | 294 B, 230× |
<!-- /table:headline -->

![alignment](figures/fig1_alignment.png)
*Fig. 1 — (a) a 512 × 512 pair whose tiepoints are numerically identical; (b) at the upper-left corner the two pixel lattices sit half a pixel apart; (c) drift field of a 0.4 % resolution mismatch, zero at the origin and 2.05 px at the far corners; (d) the origin-only check misses that case; (e) mIoU loss versus drift over 24 scenes; (f) boundary F1 at 1 px tolerance is blind below 1.5 px.*

![dataset](figures/fig2_dataset.png)
![ablation](figures/fig3_ablation.png)

Every figure is reproducible with `python benchmarks/run_all.py` (800 dpi PNG + EPS in `figures/`).

## Static demo

`space/` is a Hugging Face static Space: plain HTML/CSS/JS, no build step, no server. Drop GeoTIFF / world-file / ENVI files or folders, or load the bundled broken cases; the page pairs, audits and shows both grids in map coordinates (edges, checkerboard, blend, ×40 magnifier) with each pixel drawn as its own footprint. `space/rasterpair-core.js` is checked against the Python engine on the examples and on Hypothesis-generated rasters (`tests/test_space_js.py`, Node).

## Python API

```python
import rasterpair as rp

img, lbl = rp.open_raster("img.tif"), rp.open_raster("label.tif")
report = rp.audit_pair(img, lbl)          # .verdict, .findings, .metrics
pairing = rp.pair_files(rp.scan("images"), rp.scan("labels"), "images", "labels")
```

## Development

```bash
pip install -e ".[dev]"
pytest                                    # properties, equivalence, CLI and repository contracts
ruff check .
python benchmarks/run_all.py --skip-damage  # examples, corpus, ablation, perf, figures, doc tables
```

```
src/rasterpair/   raster.py (formats, affines, streaming pixels) · audit.py (pair audit, batch pairing) · svg.py · cli.py
examples/         broken/ and healthy/ GeoTIFF sets (also served by space/)
benchmarks/       damage, corpus, ablation, perf; legacy_v1/ is the frozen pre-refactor oracle
space/            static demo
scripts/          example, figure and doc-table generators
tests/            Hypothesis invariants, v1↔v2 and Python↔JS equivalence, CLI and repo contracts
```

## License

MIT
