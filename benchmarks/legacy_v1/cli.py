"""Command-line interface: ``rasterpair check|batch|info``.

Exit codes: 0 no FAIL (WARN allowed unless --strict), 1 FAIL found, 2 usage or unreadable input.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

from . import __version__
from .batch import ROLE_TOKENS, geometric_duplicates, pair_files, scan, split_of
from .georef import open_raster
from .pairaudit import FAIL, WARN, Thresholds, audit_pair

EXIT_OK, EXIT_FAIL, EXIT_USAGE = 0, 1, 2


def _thresholds(a) -> Thresholds:
    return Thresholds(drift_warn=a.drift_warn, drift_fail=a.drift_fail, valid_warn=a.valid_warn, valid_fail=a.valid_fail)


def _table(rows: list[list[str]]) -> str:
    widths = [max(len(r[k]) for r in rows) for k in range(len(rows[0]))]
    out = []
    for n, r in enumerate(rows):
        out.append("  ".join(c.ljust(widths[k]) for k, c in enumerate(r)).rstrip())
        if n == 0:
            out.append("  ".join("-" * w for w in widths))
    return "\n".join(out)


def _row(rep: dict) -> list[str]:
    m = rep["metrics"]
    off = m.get("offset_px")
    return [
        rep["verdict"],
        Path(rep["image"]).name,
        Path(rep["label"]).name,
        f"{off[0]:+.3f},{off[1]:+.3f}" if off else "-",
        f"{m['drift_max_px']:.3f}" if "drift_max_px" in m else "-",
        f"{m['valid_iou']:.3f}" if "valid_iou" in m else "-",
        ",".join(sorted({f["code"] for f in rep["findings"]})) or "-",
    ]


HEADER = ["verdict", "image", "label", "offset(px)", "drift", "validIoU", "codes"]


def _exit(verdicts: list[str], strict: bool) -> int:
    if FAIL in verdicts or (strict and WARN in verdicts):
        return EXIT_FAIL
    return EXIT_OK


def cmd_check(a) -> int:
    img = open_raster(a.image)
    lbl = open_raster(a.label)
    rep = audit_pair(img, lbl, _thresholds(a)).to_dict()
    if a.svg:
        from .svg import render_pair_svg

        Path(a.svg).write_text(render_pair_svg(img, lbl, rep), encoding="utf-8")
    if a.json:
        print(json.dumps(rep, indent=2, sort_keys=True))
    else:
        print(_table([HEADER, _row(rep)]))
        for f in rep["findings"]:
            print(f"  [{f['level']}] {f['code']}: {f['message']}")
    return _exit([rep["verdict"]], a.strict)


def cmd_batch(a) -> int:
    iroot, lroot = Path(a.images), Path(a.labels)
    if not iroot.is_dir() or not lroot.is_dir():
        print("error: --images and --labels must be directories", file=sys.stderr)
        return EXIT_USAGE
    images = scan(iroot, a.image_glob)
    labels = scan(lroot, a.label_glob)
    strip = ROLE_TOKENS | frozenset(t.lower() for t in a.strip_token)
    pairing = pair_files(images, labels, iroot, lroot, strip)
    reports = []
    opened = {}
    for ip, lp in pairing.pairs:
        opened[ip] = open_raster(ip)
        opened[lp] = open_raster(lp)
        rep = audit_pair(opened[ip], opened[lp], _thresholds(a)).to_dict()
        reports.append(rep)
        if a.svg_dir:
            from .svg import render_pair_svg

            Path(a.svg_dir).mkdir(parents=True, exist_ok=True)
            (Path(a.svg_dir) / (Path(ip).stem + ".svg")).write_text(render_pair_svg(opened[ip], opened[lp], rep), encoding="utf-8")
    splits = [split_of(Path(p).relative_to(iroot)) for p in opened if p.startswith(iroot.as_posix())]
    rs = [opened[p] for p in opened if p.startswith(iroot.as_posix())]
    dupes = geometric_duplicates(rs, splits)
    verdicts = [r["verdict"] for r in reports]
    set_fail = bool(pairing.collisions or pairing.cross_split or dupes)
    set_warn = bool(pairing.orphan_images or pairing.orphan_labels)
    drifts = sorted(r["metrics"].get("drift_max_px", 0.0) for r in reports)
    summary = {
        "pairs": len(reports),
        "verdicts": dict(sorted(Counter(verdicts).items())),
        "codes": dict(sorted(Counter(f["code"] for r in reports for f in r["findings"]).items())),
        "orphan_images": len(pairing.orphan_images),
        "orphan_labels": len(pairing.orphan_labels),
        "collisions": len(pairing.collisions),
        "cross_split": len(pairing.cross_split) + len(dupes),
        "drift_p50": drifts[len(drifts) // 2] if drifts else None,
        "drift_max": drifts[-1] if drifts else None,
    }
    out = {
        "summary": summary,
        "pairing": {
            "orphan_images": pairing.orphan_images,
            "orphan_labels": pairing.orphan_labels,
            "collisions": pairing.collisions,
            "cross_split": pairing.cross_split + dupes,
        },
        "pairs": reports,
    }
    if a.json:
        print(json.dumps(out, indent=2, sort_keys=True))
    else:
        if reports:
            print(_table([HEADER] + [_row(r) for r in reports]))
        print()
        for p in pairing.orphan_images:
            print(f"[WARN] ORPHAN_IMAGE {p}")
        for p in pairing.orphan_labels:
            print(f"[WARN] ORPHAN_LABEL {p}")
        for c in pairing.collisions:
            print(f"[FAIL] COLLISION {c['split'] or '-'}:{c['stem']} images={len(c['images'])} labels={len(c['labels'])}")
        for c in pairing.cross_split + dupes:
            print(f"[FAIL] CROSS_SPLIT {c.get('stem', '')} {c['splits']} ({c['kind']})")
        print(f"\n{summary['pairs']} pairs  {summary['verdicts']}  orphans {summary['orphan_images']}/"
              f"{summary['orphan_labels']}  collisions {summary['collisions']}  cross-split {summary['cross_split']}")
    if set_fail:
        verdicts.append(FAIL)
    if set_warn:
        verdicts.append(WARN)
    return _exit(verdicts, a.strict)


def cmd_info(a) -> int:
    r = open_raster(a.path)
    d = {
        "path": r.path, "format": r.fmt, "width": r.width, "height": r.height, "bands": r.bands,
        "dtype": r.dtype, "crs": r.crs, "raster_type": r.raster_type, "nodata": r.nodata,
        "georef_source": r.georef_source,
        "raw_affine": list(r.raw_affine.as_tuple()) if r.raw_affine else None,
        "affine": list(r.affine.as_tuple()) if r.affine else None, "notes": r.notes,
    }
    print(json.dumps(d, indent=2, sort_keys=True) if a.json else "\n".join(f"{k}: {v}" for k, v in d.items()))
    return EXIT_OK


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="rasterpair", description="Pre-training raster–label alignment and pairing auditor.")
    p.add_argument("--version", action="version", version=f"rasterpair {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True)

    def common(sp):
        sp.add_argument("--json", action="store_true", help="machine-readable JSON report")
        sp.add_argument("--strict", action="store_true", help="exit 1 on WARN as well as FAIL")
        sp.add_argument("--drift-warn", type=float, default=Thresholds.drift_warn)
        sp.add_argument("--drift-fail", type=float, default=Thresholds.drift_fail)
        sp.add_argument("--valid-warn", type=float, default=Thresholds.valid_warn)
        sp.add_argument("--valid-fail", type=float, default=Thresholds.valid_fail)

    c = sub.add_parser("check", help="audit one image–label pair")
    c.add_argument("image")
    c.add_argument("label")
    c.add_argument("--svg", help="write a physical-space overlay SVG")
    common(c)
    c.set_defaults(func=cmd_check)

    b = sub.add_parser("batch", help="pair and audit two directories")
    b.add_argument("--images", required=True)
    b.add_argument("--labels", required=True)
    b.add_argument("--image-glob", default="**/*")
    b.add_argument("--label-glob", default="**/*")
    b.add_argument("--strip-token", action="append", default=[], help="extra stem token to ignore (repeatable)")
    b.add_argument("--svg-dir")
    common(b)
    b.set_defaults(func=cmd_batch)

    i = sub.add_parser("info", help="print parsed georeferencing of one raster")
    i.add_argument("path")
    i.add_argument("--json", action="store_true")
    i.set_defaults(func=cmd_info)
    return p


def main(argv: list[str] | None = None) -> int:
    a = build_parser().parse_args(argv)
    try:
        return a.func(a)
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_USAGE


if __name__ == "__main__":
    sys.exit(main())
