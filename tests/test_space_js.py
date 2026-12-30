"""Python core vs space/rasterpair-core.js (run under Node): byte parsing, geometry and audit outputs agree."""

from __future__ import annotations

import json
import random
import shutil
import struct
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pytest
from helpers import close, general_grid, north_up_grid, raster_data, tiff_layout, write_encoded
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

import rasterpair as rp
from tools.tiffgen import Geo, write_tiff

ROOT = Path(__file__).resolve().parents[1]
NODE = shutil.which("node")
pytestmark = pytest.mark.skipif(NODE is None, reason="node not installed")
FIELDS = ("width", "height", "bands", "dtype", "crs", "raster_type", "nodata", "georef_source", "notes", "fmt")


def run_js(req: dict) -> dict:
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as fh:
        json.dump(req, fh)
    r = subprocess.run(
        [NODE, str(ROOT / "tests" / "js_bridge.cjs"), fh.name], capture_output=True, text=True, timeout=600
    )
    Path(fh.name).unlink()
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout, parse_constant=float)


def _nan(v):
    return float("nan") if v == "NaN" else v


def compare_rasters(paths: list[str]) -> None:
    out = run_js({"files": paths})["rasters"]
    for p in paths:
        js = out[p]
        try:
            py = rp.open_raster(p)
        except (ValueError, OSError):
            assert "error" in js, p
            continue
        assert "error" not in js, (p, js)
        for k in FIELDS:
            assert close(getattr(py, k), _nan(js["fields"][k])), (p, k, getattr(py, k), js["fields"][k])
        for k in ("raw_affine", "affine"):
            a = getattr(py, k)
            assert close(list(a) if a else None, js["fields"][k], 1e-12), (p, k)
        assert [tuple(s) if s else None for s in js["spans"]] == rp.valid_spans(py), p


def compare_pairs(pairs: list[tuple[str, str]]) -> None:
    out = run_js({"pairs": [list(p) for p in pairs]})["reports"]
    for (i, lb), js in zip(pairs, out):
        py = rp.audit_pair(rp.open_raster(i), rp.open_raster(lb)).to_dict()
        py["image"], py["label"] = i, lb  # Python keeps the OS path spelling; JS keys are posix
        assert close(py, json.loads(json.dumps(js)), 1e-9), (i, py, js)


def example_files():
    return sorted(p.as_posix() for p in (ROOT / "examples").rglob("*") if p.suffix.lower() in (".tif", ".png", ".hdr"))


def test_examples_parse_identically():
    compare_rasters(example_files())


def test_examples_audit_identically():
    pairs = []
    for d in sorted((ROOT / "examples").glob("*/*")):
        if d.name == "batch":
            continue
        img = next(p for p in d.iterdir() if "_img." in p.name and p.suffix in (".tif", ".hdr"))
        lbl = next(p for p in d.iterdir() if "_label." in p.name and p.suffix in (".tif", ".png"))
        pairs.append((img.as_posix(), lbl.as_posix()))
    compare_pairs(pairs)


def test_large_coordinate_relative_transform_identical(tmp_path):
    from rasterpair.raster import Affine

    a = Affine(
        0.29981724810572874, -0.010469849010750291, 100000.0, 0.010469849010750291, 0.29981724810572874, 4876436.0
    )
    b = a * Affine(0.984375, 0, 1, 0, 0.984375, 1)
    data = np.ones((2, 2), dtype=np.uint8)
    first = write_tiff(tmp_path / "a.tif", data, geo=Geo(matrix=tuple(a)))
    second = write_tiff(tmp_path / "b.tif", data, geo=Geo(matrix=tuple(b)))
    compare_pairs([(first.as_posix(), second.as_posix()), (second.as_posix(), first.as_posix())])


def test_batch_pairing_identical():
    b = ROOT / "examples" / "broken" / "batch"
    ims = [p.relative_to(b / "images").as_posix() for p in rp.scan(b / "images")]
    lbs = [p.relative_to(b / "labels").as_posix() for p in rp.scan(b / "labels")]
    py = rp.pair_files([Path(x) for x in ims], [Path(x) for x in lbs], Path("."), Path("."))
    js = run_js({"pairing": {"images": ims, "labels": lbs}})["pairing"]
    assert [list(p) for p in py.pairs] == js["pairs"]
    for k in ("orphan_images", "orphan_labels", "collisions", "cross_split"):
        assert getattr(py, k) == js[k], k


@settings(max_examples=25, deadline=None, suppress_health_check=[HealthCheck.too_slow, HealthCheck.data_too_large])
@given(
    items=st.lists(
        st.tuples(
            raster_data(),
            north_up_grid(),
            tiff_layout(),
            st.sampled_from(["area_tp", "point_tp", "norastertype", "matrix", "matrix_point", "tfw", "envi"]),
        ),
        min_size=4,
        max_size=4,
    )
)
def test_random_rasters_js_equivalent(items):
    with tempfile.TemporaryDirectory() as d:
        paths = []
        for k, (data, grid, layout, enc) in enumerate(items):
            sub = Path(d) / str(k)
            sub.mkdir()
            p = write_encoded(sub / "r", *data, grid, enc, layout)
            paths.append(p.as_posix())
        compare_rasters(paths)


@settings(max_examples=15, deadline=None, suppress_health_check=[HealthCheck.too_slow, HealthCheck.data_too_large])
@given(
    a=raster_data(max_side=12),
    b=raster_data(max_side=12),
    ga=general_grid(),
    shift=st.sampled_from([0.0, 0.04, 0.5, 3.0]),
    seed=st.integers(0, 99),
)
def test_random_pairs_js_equivalent(a, b, ga, shift, seed):
    rnd = random.Random(seed)
    gb = (ga[0], ga[1], ga[2] + shift * ga[0], ga[3], ga[4] * rnd.choice([1.0, 1.0, 1.003]), ga[5])
    with tempfile.TemporaryDirectory() as d:
        (Path(d) / "i").mkdir()
        (Path(d) / "l").mkdir()
        pi = write_encoded(Path(d) / "i" / "x", *a, ga, "matrix", {"compression": rnd.choice([1, 8])})
        pl = write_encoded(
            Path(d) / "l" / "x",
            *b,
            gb,
            rnd.choice(["matrix", "matrix_point"]),
            {"byteorder": ">"},
            epsg=rnd.choice([32650, 32650, 32651]),
        )
        compare_pairs([(pi.as_posix(), pl.as_posix())])


def test_malformed_metadata_and_numeric_nodata_match(tmp_path):
    def tiff(*entries, data=b""):
        header = b"II" + struct.pack("<HIH", 42, 8, len(entries))
        return header + b"".join(struct.pack("<HHII", *e) for e in entries) + b"\0" * 4 + data

    dimensions = [(256, 4, 1, 2), (257, 4, 1, 1)]
    files = {
        "missing.hdr": b"ENVI\nlines = 4\n",
        "zero.hdr": b"ENVI\nsamples = 4\nlines = 0\n",
        "fractional.hdr": b"ENVI\nsamples = 4\nlines = 1.5\n",
        "invalid-map.hdr": b"ENVI\nsamples = 4\nlines = 1\nmap info = {UTM,1,1,0,nan,1,1}\n",
        "short.png": b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR",
        "empty.tif": tiff((256, 4, 0, 0), dimensions[1]),
        "zero-width.tif": tiff((256, 4, 1, 0), dimensions[1]),
        "bad-tile.tif": tiff(*dimensions, (324, 4, 1, 22)),
        "bad-strip.tif": tiff(*dimensions, (278, 4, 1, 0)),
        "short-scale.tif": tiff(*dimensions, (33922, 3, 6, 62), (33550, 4, 1, 1), data=b"\0" * 12),
        "bad-world.tif": tiff(*dimensions),
    }
    (tmp_path / "bad-world.tfw").write_bytes(b"1\n0\n0\n-1\n0\ninf\n")
    for name, content in files.items():
        path = tmp_path / name
        path.write_bytes(content)
        with pytest.raises(ValueError):
            rp.open_raster(path)

    # Six IFD entries, then a one-row strip. Zero is NoData and only column 1 is valid.
    numeric = tmp_path / "numeric.tif"
    numeric.write_bytes(
        tiff(*dimensions, (258, 3, 1, 8), (273, 4, 1, 86), (279, 4, 1, 2), (42113, 4, 1, 0), data=b"\0\x07")
    )
    assert rp.valid_spans(rp.open_raster(numeric)) == [(1, 1)]
    compare_rasters([(tmp_path / name).as_posix() for name in files] + [numeric.as_posix()])
