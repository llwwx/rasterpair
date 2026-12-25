"""Speed / memory / size comparison: frozen v1 (benchmarks/legacy_v1) vs current streaming core."""

from __future__ import annotations

import gc
import json
import math
import statistics
import time
import tracemalloc
from pathlib import Path

import legacy_v1 as v1
import numpy as np
from common import CACHE, ROOT, save
from corpus import CORPUS

import rasterpair as v2
from tools.tiffgen import AREA, Geo, write_tiff

BIG = CACHE / "perf"


def sloc(pkg: Path) -> int:
    n = 0
    for p in sorted(pkg.glob("*.py")):
        n += sum(
            1
            for line in p.read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.strip().startswith("#")
        )
    return n


def measure(fn, repeat=3):
    """(median seconds, peak traced bytes)."""
    times = []
    for _ in range(repeat):
        gc.collect()
        t0 = time.perf_counter()
        fn()
        times.append(time.perf_counter() - t0)
    gc.collect()
    tracemalloc.start()
    fn()
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    return statistics.median(times), peak


def make_files():
    BIG.mkdir(parents=True, exist_ok=True)
    files = {}
    n = 8192
    p = BIG / "big_8192_rgb.tif"
    if not p.exists():
        arr = np.full((n, n, 3), 120, np.uint8)
        write_tiff(p, arr, geo=Geo(epsg=32650, raster_type=AREA), rows_per_strip=64)
    files["classic_201MB"] = p
    p = BIG / "big_8192_rgb_bigtiff_mm.tif"
    if not p.exists():
        arr = np.full((n, n, 3), 120, np.uint8)
        write_tiff(p, arr, geo=Geo(epsg=32650, raster_type=AREA), bigtiff=True, byteorder=">", tile=512)
    files["bigtiff_mm_201MB"] = p
    m = 2048
    jj, ii = np.mgrid[0:m, 0:m] + 0.5
    th = math.radians(12)
    mask = np.abs((ii - m / 2) * math.cos(th) - (jj - m / 2) * math.sin(th)) < m * 0.3
    arr = np.random.default_rng(0).integers(1, 255, (m, m, 3), dtype=np.uint8)
    arr[~mask] = 0
    for name, kw in (("collar_2048_raw", {}), ("collar_2048_deflate_pred", {"compression": 8, "predictor": 2})):
        p = BIG / f"{name}.tif"
        if not p.exists():
            write_tiff(p, arr, geo=Geo(epsg=32650, raster_type=AREA), nodata=0, rows_per_strip=16, **kw)
        files[name] = p
    return files


def main():
    files = make_files()
    out = {"sloc": {"v1": sloc(ROOT / "benchmarks" / "legacy_v1"), "v2": sloc(ROOT / "src" / "rasterpair")}}
    rows = {}
    for name, p in files.items():
        size = p.stat().st_size
        t1, m1 = measure(lambda p=p: v1.open_raster(p), 3)
        t2, m2 = measure(lambda p=p: v2.open_raster(p), 5)
        rows[f"open {name}"] = {
            "v1_s": t1,
            "v2_s": t2,
            "v1_peak_B": m1,
            "v2_peak_B": m2,
            "file_B": size,
            "v2_bytes_read": v2.open_raster(p).header_bytes,
        }
        print(name, rows[f"open {name}"])
    for name in ("collar_2048_raw", "collar_2048_deflate_pred"):
        p = files[name]
        r1, r2 = v1.open_raster(p), v2.open_raster(p)
        assert v1.valid_spans(r1) == v2.valid_spans(r2)
        t1, m1 = measure(lambda r1=r1: v1.valid_spans(r1), 1)
        t2, m2 = measure(lambda r2=r2: v2.valid_spans(r2), 3)
        rows[f"valid_spans {name}"] = {
            "v1_s": t1,
            "v2_s": t2,
            "v1_peak_B": m1,
            "v2_peak_B": m2,
            "file_B": p.stat().st_size,
        }
        print(name, rows[f"valid_spans {name}"])
    truth = json.loads((CORPUS / "truth.json").read_text(encoding="utf-8"))

    def batch(rp):
        return [rp.audit_pair(rp.open_raster(r["image"]), rp.open_raster(r["label"])).verdict for r in truth]

    assert batch(v1) == batch(v2)
    t1, m1 = measure(lambda: batch(v1), 1)
    t2, m2 = measure(lambda: batch(v2), 3)
    rows["corpus audit (236 pairs)"] = {
        "v1_s": t1,
        "v2_s": t2,
        "v1_peak_B": m1,
        "v2_peak_B": m2,
        "v1_pairs_per_s": len(truth) / t1,
        "v2_pairs_per_s": len(truth) / t2,
    }
    print(rows["corpus audit (236 pairs)"])
    for r in rows.values():
        r["speedup"] = r["v1_s"] / r["v2_s"]
        r["memory_ratio"] = r["v1_peak_B"] / max(1, r["v2_peak_B"])
    out["rows"] = rows
    out["sloc"]["reduction"] = 1 - out["sloc"]["v2"] / out["sloc"]["v1"]
    save("perf", out)
    print(json.dumps(out["sloc"]))
    for k, r in rows.items():
        print(f"{k:40s} speed x{r['speedup']:9.1f}   memory /{r['memory_ratio']:9.1f}")


if __name__ == "__main__":
    main()
