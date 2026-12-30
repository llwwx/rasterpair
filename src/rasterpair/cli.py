"""``rasterpair check | batch | info``. Exit codes: 0 no FAIL, 1 FAIL (or WARN with --strict), 2 usage/IO error."""

from __future__ import annotations

import argparse
import json
import math
import struct
import sys
from collections import Counter
from pathlib import Path

from . import __version__
from .audit import FAIL, ROLE_TOKENS, WARN, Thresholds, audit_pair, geometric_duplicates, pair_files, scan, split_of
from .raster import open_raster

EXIT_OK, EXIT_FAIL, EXIT_USAGE = 0, 1, 2
INPUT_ERRORS = (OSError, ValueError, struct.error, OverflowError, ZeroDivisionError)
HEADER = ["verdict", "image", "label", "offset(px)", "drift", "validIoU", "codes"]


def _row(rep: dict) -> list[str]:
    m, off = rep["metrics"], rep["metrics"].get("offset_px")
    return [
        rep["verdict"],
        Path(rep["image"]).name,
        Path(rep["label"]).name,
        f"{off[0]:+.3f},{off[1]:+.3f}" if off else "-",
        f"{m['drift_max_px']:.3f}" if "drift_max_px" in m else "-",
        f"{m['valid_iou']:.3f}" if "valid_iou" in m else "-",
        ",".join(sorted({f["code"] for f in rep["findings"]})) or "-",
    ]


def _table(rows: list[list[str]]) -> str:
    w = [max(len(r[k]) for r in rows) for k in range(len(rows[0]))]
    lines = ["  ".join(c.ljust(w[k]) for k, c in enumerate(r)).rstrip() for r in rows]
    return "\n".join(lines[:1] + ["  ".join("-" * x for x in w)] + lines[1:])


def _svg(img, lbl, rep, path: Path) -> None:
    from .svg import render_pair_svg

    path.parent.mkdir(parents=True, exist_ok=True)
    svg = render_pair_svg(img, lbl, rep)
    with path.open("x", encoding="utf-8") as out:
        out.write(svg)


def cmd_check(a, th: Thresholds) -> list[str]:
    img, lbl = open_raster(a.image), open_raster(a.label)
    rep = audit_pair(img, lbl, th).to_dict()
    if a.svg:
        _svg(img, lbl, rep, Path(a.svg))
    print(json.dumps(rep, indent=2, sort_keys=True) if a.json else _table([HEADER, _row(rep)]))
    if not a.json:
        for f in rep["findings"]:
            print(f"  [{f['level']}] {f['code']}: {f['message']}")
    return [rep["verdict"]]


def cmd_batch(a, th: Thresholds) -> list[str]:
    iroot, lroot = Path(a.images), Path(a.labels)
    if not iroot.is_dir() or not lroot.is_dir():
        raise ValueError("--images and --labels must be directories")
    images = scan(iroot, a.image_glob)
    labels = scan(lroot, a.label_glob)
    if not images and not labels:
        raise ValueError("no raster files matched either glob")
    pairing = pair_files(images, labels, iroot, lroot, ROLE_TOKENS | {t.lower() for t in a.strip_token})
    rasters, reports, errors = {}, [], []
    for ip, lp in pairing.pairs:
        try:
            image, label = open_raster(ip), open_raster(lp)
            report = audit_pair(image, label, th).to_dict()
        except INPUT_ERRORS as exc:
            if not a.keep_going:
                raise
            errors.append({"image": ip, "label": lp, "error": str(exc)})
            continue
        rasters[ip] = image
        reports.append(report)
        if a.svg_dir:
            _svg(image, label, report, Path(a.svg_dir) / Path(str(Path(ip).relative_to(iroot)) + ".svg"))
    img_paths = [p.as_posix() for p in images if p.as_posix() in rasters]
    dupes = geometric_duplicates(
        [rasters[p] for p in img_paths], [split_of(Path(p).relative_to(iroot)) for p in img_paths]
    )
    cross = pairing.cross_split + dupes
    drifts = sorted(r["metrics"]["drift_max_px"] for r in reports if "drift_max_px" in r["metrics"])
    summary = {
        "pairs": len(reports),
        "verdicts": dict(sorted(Counter(r["verdict"] for r in reports).items())),
        "codes": dict(sorted(Counter(f["code"] for r in reports for f in r["findings"]).items())),
        "orphan_images": len(pairing.orphan_images),
        "orphan_labels": len(pairing.orphan_labels),
        "collisions": len(pairing.collisions),
        "cross_split": len(cross),
        "drift_p50": drifts[len(drifts) // 2] if drifts else None,
        "drift_max": drifts[-1] if drifts else None,
    }
    if a.keep_going:
        summary.update(matched=len(pairing.pairs), unreadable=len(errors), measured_drifts=len(drifts))
    if a.json:
        print(
            json.dumps(
                {
                    "summary": summary,
                    "pairs": reports,
                    **({"errors": errors} if a.keep_going else {}),
                    "pairing": {
                        "orphan_images": pairing.orphan_images,
                        "orphan_labels": pairing.orphan_labels,
                        "collisions": pairing.collisions,
                        "cross_split": cross,
                    },
                },
                indent=2,
                sort_keys=True,
            )
        )
    else:
        for error in errors:
            print(f"[ERROR] {error['image']} / {error['label']}: {error['error']}")
        if reports:
            print(_table([HEADER] + [_row(r) for r in reports]) + "\n")
        print(
            "\n".join(
                [f"[WARN] ORPHAN_IMAGE {p}" for p in pairing.orphan_images]
                + [f"[WARN] ORPHAN_LABEL {p}" for p in pairing.orphan_labels]
                + [
                    f"[FAIL] COLLISION {c['split'] or '-'}:{c['stem']} images={len(c['images'])} "
                    f"labels={len(c['labels'])}"
                    for c in pairing.collisions
                ]
                + [f"[FAIL] CROSS_SPLIT {c.get('stem', '')} {c['splits']} ({c['kind']})" for c in cross]
            )
        )
        print(
            f"\n{summary['pairs']} pairs  {summary['verdicts']}  orphans {summary['orphan_images']}/"
            f"{summary['orphan_labels']}  collisions {summary['collisions']}  cross-split {summary['cross_split']}"
        )
    if errors:
        raise ValueError(f"incomplete batch: {len(errors)} of {len(pairing.pairs)} matched pairs unreadable")
    return (
        [r["verdict"] for r in reports]
        + ([FAIL] if pairing.collisions or cross else [])
        + ([WARN] if pairing.orphan_images or pairing.orphan_labels else [])
    )


def cmd_info(a, th: Thresholds) -> list[str]:
    r = open_raster(a.path)
    d = {
        k: getattr(r, k)
        for k in (
            "path",
            "fmt",
            "width",
            "height",
            "bands",
            "dtype",
            "crs",
            "raster_type",
            "nodata",
            "georef_source",
            "notes",
            "header_bytes",
        )
    }
    d.update(raw_affine=list(r.raw_affine) if r.raw_affine else None, affine=list(r.affine) if r.affine else None)
    print(json.dumps(d, indent=2, sort_keys=True) if a.json else "\n".join(f"{k}: {v}" for k, v in d.items()))
    return []


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="rasterpair", description="Pre-training raster–label alignment and pairing auditor."
    )
    p.add_argument("--version", action="version", version=f"rasterpair {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check", help="audit one image–label pair")
    c.add_argument("image")
    c.add_argument("label")
    c.add_argument("--svg", help="write a new physical-space overlay SVG (no overwrite)")
    b = sub.add_parser("batch", help="pair and audit two directory trees")
    b.add_argument("--images", required=True)
    b.add_argument("--labels", required=True)
    b.add_argument("--image-glob", default="**/*")
    b.add_argument("--label-glob", default="**/*")
    b.add_argument("--strip-token", action="append", default=[], help="extra stem token to ignore (repeatable)")
    b.add_argument("--keep-going", action="store_true", help="report unreadable pairs and continue (exit 2)")
    b.add_argument("--svg-dir", help="write new overlays under the relative image paths")
    i = sub.add_parser("info", help="print parsed georeferencing of one raster")
    i.add_argument("path")
    for sp, fn in ((c, cmd_check), (b, cmd_batch), (i, cmd_info)):
        sp.set_defaults(func=fn)
        sp.add_argument("--json", action="store_true", help="machine-readable JSON")
        sp.add_argument("--strict", action="store_true", help="exit 1 on WARN as well as FAIL")
        for name in ("drift_warn", "drift_fail", "valid_warn", "valid_fail"):
            sp.add_argument("--" + name.replace("_", "-"), type=float, default=getattr(Thresholds, name))
    return p


def main(argv: list[str] | None = None) -> int:
    a = build_parser().parse_args(argv)
    try:
        th = Thresholds(a.drift_warn, a.drift_fail, a.valid_warn, a.valid_fail)
        if not (math.isfinite(th.drift_fail) and 0 <= th.drift_warn <= th.drift_fail):
            raise ValueError("require finite 0 <= drift-warn <= drift-fail")
        if not 0 <= th.valid_fail <= th.valid_warn <= 1:
            raise ValueError("require 0 <= valid-fail <= valid-warn <= 1")
        verdicts = a.func(a, th)
    except INPUT_ERRORS as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_USAGE
    return EXIT_FAIL if FAIL in verdicts or (a.strict and WARN in verdicts) else EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
