<div align="center">

<img src="assets/banner.svg" width="100%" alt="rasterpair · A half pixel can move a boundary.">

**English** · [简体中文](README.zh-CN.md) · [CI](https://github.com/llwwx/rasterpair/actions/workflows/ci.yml) · [License](LICENSE)

**Check image and label GeoTIFFs before training. Catch half-pixel shifts, invalid overlap and files shared across splits.**

</div>

**One minute · Audit a training directory before fitting a model.** From a checkout with Python 3.9+, run the bundled [batch](examples/broken/batch/). It includes a collision and a tile shared by two splits.

```bash
python -m pip install .
rasterpair batch --images examples/broken/batch/images --labels examples/broken/batch/labels --keep-going
```

```text
7 pairs  {'FAIL': 1, 'PASS': 6}  orphans 1/1  collisions 1  cross-split 2
```

This example exits `1` for confirmed defects. `--keep-going` continues past unreadable pairs, lists them separately under `errors` with `--json`, and exits `2` for any incomplete audit. Counts and drift use successfully audited pairs with measurements. Missing or invalid ENVI dimensions, empty TIFF metadata fields and truncated PNG headers count as unreadable. TIFF NoData can be numeric or text. Output errors still stop immediately. No raster is rewritten. For the [interactive overlay](space/index.html), run `python -m http.server 8000 --bind 127.0.0.1 --directory space` and visit `http://127.0.0.1:8000/`.

**Earlier interface** · [Download demo · 40.2 s · 1080p · 4.8 MB](https://github.com/llwwx/rasterpair/releases/download/demo-20261230/rasterpair-demo.mp4) · [Bilingual captions](https://github.com/llwwx/rasterpair/releases/download/demo-20261230/rasterpair-demo.vtt) · [Actual export `rasterpair.json`](https://github.com/llwwx/rasterpair/releases/download/demo-20261230/rasterpair.json) · [Release](https://github.com/llwwx/rasterpair/releases/tag/demo-20261230)

<a href="https://github.com/llwwx/rasterpair/releases/tag/demo-20261230"><img src="assets/preview.webp" alt="Can two equally sized maps be half a pixel apart?" width="880"></a>

Open [assets/watch.html](assets/watch.html) in your local copy to play by chapter or watch a downloaded MP4 offline.

<div align="center">

[Why rasterpair?](#why-rasterpair) · [Quick start](#quick-start) · [Reading the result](#reading-the-result) · [Input, output and exit codes](#input-output-and-exit-codes) · [Release checks](#release-checks)

</div>

## Why rasterpair?

Both arrays in the building example have shape `512 × 512`. The coordinates describe a pixel corner for one raster and a centre for the other. [Technical report](docs/technical_report.md) · [Offline demo](space/index.html)

- **Grid alignment:** half-pixel offsets, resolution drift, rotation, axis inversion, CRS, and NoData overlap.
- **Pair integrity:** missing images/labels and many-to-one naming collisions.
- **Split integrity:** identical normalized stems or footprints appearing across train / val / test.
- **Automation:** offline inspection, deterministic checks, JSON reports and CI-friendly exit codes.

In this project's 512² synthetic-scene damage study, a half-pixel shift costs about 4.9 mIoU points of evaluation ceiling and about 4.0 points after training (2.9–4.6 across scene types); boundary F1 with a one-pixel tolerance misses the shift. See the [damage study](docs/technical_report.md#2-静默错位的代价).

<p align="center">
  <img src="assets/concept.svg" width="960" alt="Check where each pixel sits on the ground">
</p>

## Quick start

Python 3.9 or later. Install directly from this repository:

```bash
git clone https://github.com/llwwx/rasterpair.git
cd rasterpair
python -m pip install .
rasterpair check examples/broken/half_pixel_area_point/building_img.tif examples/broken/half_pixel_area_point/building_label.tif
```

The bundled intentionally broken fixture has identical raw tiepoints but different pixel-anchor semantics. Actual output excerpt:

```text
FAIL     building_img.tif  building_label.tif  -0.500,-0.500  0.500  0.996     DRIFT
  [FAIL] DRIFT: max corner drift 0.500 px (origin offset (-0.500, -0.500) px, anchor area/point)
```

Exit code `1` is the expected detection, not an installation failure. Check a healthy example:

```bash
rasterpair check examples/healthy/building_area/building_img.tif examples/healthy/building_area/building_label.tif
```

<p align="center">
  <img src="assets/demo.svg" width="960" alt="examples/broken/half_pixel_area_point">
</p>

The short command runs from `examples/broken/half_pixel_area_point/`.

## Reading the result

A valid-area IoU near one can mask a systematic boundary shift. Check the signed offset to determine direction and use the largest corner drift for gating.

```python
from pathlib import Path
from rasterpair import audit_pair, open_raster

case = Path("examples/broken/half_pixel_area_point")
img, lbl = [open_raster(str(case / f"building_{role}.tif")) for role in ("img", "label")]
report = audit_pair(img, lbl).to_dict()
assert report["verdict"] == "FAIL"
assert report["metrics"]["drift_max_px"] == 0.5
```

After installing the package, this command can gate a CI job.

```bash
rasterpair check examples/healthy/building_area/building_img.tif examples/healthy/building_area/building_label.tif --strict
```

## Input, output and exit codes

| Item | Contract |
| --- | --- |
| `check IMAGE LABEL` | Image first, label second. Missing CRS information is reported separately. |
| `batch` | Provide `--images` and `--labels` roots. Review orphan files and cross-split matches. |
| `--json` / `--svg` | JSON includes corner offsets. Write each overlay to a new path. |

`0` accepted · `1` FAIL or WARN under `--strict` · `2` invalid arguments or I/O error.

Selected fields from `metrics`

```json
{"drift_max_px":0.5,"offset_px":[-0.5,-0.5],"raster_type":["area","point"]}
```

## Use it on your data

```bash
# Audit a pair and export an editable SVG grid overlay
rasterpair check image.tif label.tif --svg pair.svg

# Recursively pair and audit a dataset; emit JSON
rasterpair batch --images data/images --labels data/labels --strict --json > audit.json

# Inspect raster georeferencing
rasterpair info label.tif
```

| Exit code | Meaning |
|---|---|
| `0` | No FAIL; WARN is allowed unless strict mode is enabled |
| `1` | FAIL detected; WARN also fails with `--strict` |
| `2` | Invalid arguments, no matched rasters, unreadable input, or failed export |

CLI thresholds require finite `0 <= drift-warn <= drift-fail` and `0 <= valid-fail <= valid-warn <= 1`. SVG exports never overwrite existing files. Batch `--svg-dir` preserves image-relative directories and extensions (e.g. `train/tile.tif.svg`) to prevent report collisions.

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

`space/` contains static HTML, CSS and JavaScript. Run `python -m http.server 8000 --bind 127.0.0.1 --directory space` and open `http://127.0.0.1:8000/` so the browser can load the bundled examples. File processing stays in your browser. Drop GeoTIFF / world-file / ENVI files or folders, or load the bundled broken cases; the page pairs, audits and shows both grids in map coordinates (edges, checkerboard, blend, ×40 magnifier) with each pixel drawn as its own footprint. `space/rasterpair-core.js` is checked against the Python engine on the examples and on Hypothesis-generated rasters (`tests/test_space_js.py`, Node).

## Python API

```python
import rasterpair as rp

img, lbl = rp.open_raster("img.tif"), rp.open_raster("label.tif")
report = rp.audit_pair(img, lbl)  # .verdict, .findings, .metrics
pairing = rp.pair_files(rp.scan("images"), rp.scan("labels"), "images", "labels")
```

## Development

<img src="assets/badges.svg" alt="rasterpair 0.2.1 · Python · stdlib · Ruff">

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

## Scope & contribution

rasterpair checks available georeferencing and readable NoData information. It does not estimate alignment from image content, reproject rasters, resample or repair data. Missing CRS is reported as unknown rather than verified; identical-footprint screening does not guarantee detection of partially overlapping or near-duplicate tiles.

Report a reproducible case on [GitHub Issues](https://github.com/llwwx/rasterpair/issues) with the command, file format, permitted metadata, and observed exit code. New diagnostic rules must meet the ablation and invariance requirements in [AGENTS.md](AGENTS.md).

## Release checks

Run from a fresh checkout in an isolated environment. See the [workflow](.github/workflows/ci.yml) for the full platform matrix.

Install Node.js for the browser parity tests.

```bash
python -m pip install ".[dev]" build "ruff==0.17.8"
ruff check .
ruff format --check .
python -m pytest -v
python -m build
python tools/check_release.py dist
```

## License

[MIT License](LICENSE).
