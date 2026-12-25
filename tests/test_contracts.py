"""Repository rules enforced as code (formerly prose in AGENTS.md / CLAUDE.md)."""

from __future__ import annotations

import ast
import pkgutil
import re
import struct
import sys
import sysconfig
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

try:
    import tomllib
except ModuleNotFoundError:  # Python < 3.11
    import tomli as tomllib

import rasterpair as rp
from rasterpair.svg import render_pair_svg
from tools.tiffgen import Geo, write_tiff

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src" / "rasterpair"
HEADER_BYTE_CAP = 64 * 1024


# ---- zero third-party runtime dependencies
def _stdlib_names_39():
    # Python 3.9 predates sys.stdlib_module_names. Enumerate only the
    # interpreter's stdlib directories, never sys.path or site-packages.
    root = Path(sysconfig.get_path("stdlib"))
    paths = [root, root / "lib-dynload", Path(sys.base_prefix) / "DLLs"]
    return set(sys.builtin_module_names) | {m.name for m in pkgutil.iter_modules(map(str, paths))}


def test_stdlib_fallback_excludes_third_party():
    allowed = _stdlib_names_39()
    assert {"argparse", "array", "math", "re", "struct", "xml", "zlib"} <= allowed
    assert "numpy" not in allowed
    assert "rasterpair" not in allowed


def test_core_imports_only_stdlib():
    allowed = set(getattr(sys, "stdlib_module_names", _stdlib_names_39())) | {"__future__"}
    for py in SRC.glob("*.py"):
        for node in ast.walk(ast.parse(py.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.level == 0:
                names = [node.module]
            else:
                continue
            for n in names:
                assert n.split(".")[0] in allowed, f"{py.name} imports third-party module {n}"


def test_pyproject_declares_no_runtime_dependencies():
    meta = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert meta["project"]["dependencies"] == []
    assert meta["project"]["version"] == rp.__version__


# ---- bounded header reads: metadata cost does not grow with file size
def _sparse_tiff(path: Path, side: int, big: bool) -> None:
    """Valid single-strip (Big)TIFF header whose pixel strip sits at the end of a sparse multi-GB file."""
    bo = "<"
    data_off = 4096
    nbytes = side * side
    tags = [
        (256, 4, side),
        (257, 4, side),
        (258, 3, 8),
        (259, 3, 1),
        (273, 16 if big else 4, data_off),
        (277, 3, 1),
        (278, 4, side),
        (279, 16 if big else 4, nbytes),
    ]
    if big:
        ifd = (
            struct.pack(bo + "Q", len(tags))
            + b"".join(struct.pack(bo + "HHQQ", t, ty, 1, v) for t, ty, v in tags)
            + bytes(8)
        )
        head = b"II" + struct.pack(bo + "HHHQ", 43, 8, 0, 16)
    else:
        ifd = (
            struct.pack(bo + "H", len(tags))
            + b"".join(struct.pack(bo + "HHII", t, ty, 1, v) for t, ty, v in tags)
            + bytes(4)
        )
        head = b"II" + struct.pack(bo + "HI", 42, 8)
    with open(path, "wb") as fh:
        fh.write(head + ifd)
        fh.truncate(data_off + nbytes)


def test_header_reads_are_bounded(tmp_path):
    for big, side in ((False, 60000), (True, 100000)):  # 3.6 GB and 10 GB sparse files
        p = tmp_path / f"huge_{big}.tif"
        _sparse_tiff(p, side, big)
        r = rp.open_raster(p)
        assert (r.width, r.height) == (side, side)
        assert r.header_bytes <= HEADER_BYTE_CAP
        assert rp.valid_spans(r)[-1] == (0, side - 1)  # no NoData -> no pixel read at all


# ---- SVG overlay: vector only, every grid vertex is an integer lattice point of its own raster
def _view(attr: str):
    s, ox, oy, xmin, ymax = map(float, attr.split())
    return lambda X, Y: ((X - ox) / s + xmin, ymax - (Y - oy) / s)


def _points(el) -> list[tuple[float, float]]:
    if el.tag.endswith("path"):
        nums = re.findall(r"-?\d+(?:\.\d+)?", el.get("d", ""))
    else:
        nums = re.findall(r"-?\d+(?:\.\d+)?", el.get("points", ""))
    return list(zip(map(float, nums[0::2]), map(float, nums[1::2])))


def assert_no_resampling(svg_text: str, rasters: dict) -> int:
    root = ET.fromstring(svg_text)
    tags = {e.tag.split("}")[-1] for e in root.iter()}
    assert not tags & {"image", "filter", "feImage", "pattern", "foreignObject"}
    checked = 0
    for g in root.iter():
        if g.get("data-view") is None:
            continue
        to_map = _view(g.get("data-view"))
        for el in g.iter():
            grid = el.get("data-grid")
            if grid is None:
                continue
            inv = rasters[grid].inverse()
            for X, Y in _points(el):
                i, j = inv.apply(*to_map(X, Y))
                # SVG numbers are rounded to 1e-3 user units (<< 0.02 px); any resampled vertex is off by >= 0.5 px
                assert abs(i - round(i)) < 0.02 and abs(j - round(j)) < 0.02, (grid, i, j)
                checked += 1
    return checked


def test_svg_overlay_contract_on_examples():
    for case in ("broken/half_pixel_area_point", "broken/oblique_nodata", "healthy/road_bigtiff_mm"):
        d = ROOT / "examples" / case
        img = rp.open_raster(next(d.glob("*_img.tif")))
        lbl = rp.open_raster(next(p for p in d.iterdir() if "_label." in p.name))
        svg = render_pair_svg(img, lbl, rp.audit_pair(img, lbl).to_dict())
        assert assert_no_resampling(svg, {"image": img.affine, "label": lbl.affine}) > 100


def test_svg_contract_rotated_grid(tmp_path):
    g = (0.8, -0.3, 1000.0, 0.3, -0.8, 5000.0)
    arr = (np.indices((12, 12)).sum(0) % 3).astype(np.uint8)
    p = write_tiff(tmp_path / "r.tif", arr, geo=Geo(matrix=g), nodata=0)
    r = rp.open_raster(p)
    svg = render_pair_svg(r, r, rp.audit_pair(r, r).to_dict())
    assert assert_no_resampling(svg, {"image": r.affine, "label": r.affine}) > 10
