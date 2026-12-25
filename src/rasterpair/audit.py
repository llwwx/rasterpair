"""Pair audit (anchor-normalised corner drift, CRS, valid-region intersection) and batch pairing."""

from __future__ import annotations

import math
import re
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

from .raster import RASTER_EXT, Affine, GeoRaster, valid_spans

PASS, WARN, FAIL, INFO = "PASS", "WARN", "FAIL", "INFO"
RANK = {INFO: 0, PASS: 0, WARN: 1, FAIL: 2}
ALL_RULES = ("SHAPE", "NOGEO", "CRS", "SRC", "DRIFT", "VALID")
CORNERS = ((0, 0), (1, 0), (0, 1), (1, 1))


@dataclass
class Thresholds:
    drift_warn: float = 0.05  # px; ≈0.6 mIoU-point ceiling loss (benchmarks/damage.py)
    drift_fail: float = 0.25  # px; ≈2.5 mIoU-point ceiling loss
    valid_warn: float = 0.90
    valid_fail: float = 0.50


@dataclass
class Finding:
    code: str
    level: str
    message: str


@dataclass
class PairReport:
    image: str
    label: str
    verdict: str = PASS
    findings: list[Finding] = field(default_factory=list)
    metrics: dict = field(default_factory=dict)

    def add(self, code: str, level: str, message: str) -> None:
        self.findings.append(Finding(code, level, message))
        if RANK[level] > RANK[self.verdict]:
            self.verdict = level

    def to_dict(self) -> dict:
        return {
            "image": self.image,
            "label": self.label,
            "verdict": self.verdict,
            "findings": [f.__dict__ for f in self.findings],
            "metrics": self.metrics,
        }


def corner_drifts(m: Affine, w: int, h: int) -> list[tuple[float, float]]:
    """m(c) - c at the four grid corners; the drift field is affine, so its max norm is attained here."""
    return [(lambda p: (p[0] - x * w, p[1] - y * h))(m.apply(x * w, y * h)) for x, y in CORNERS]


def diagnose(m: Affine, image: GeoRaster, label: GeoRaster) -> str:
    sx, sy = m.pixel_size
    rot = math.degrees(math.atan2(m.d, m.a))
    causes = [
        "axis flip" if m.determinant < 0 else "",
        f"scale {sx:.5f}x{sy:.5f}" if abs(sx - 1) > 1e-9 or abs(sy - 1) > 1e-9 else "",
        f"rotation {rot:.4f} deg" if abs(rot) > 1e-7 and m.determinant > 0 else "",
        f"origin offset ({m.c:+.3f}, {m.f:+.3f}) px" if abs(m.c) > 1e-9 or abs(m.f) > 1e-9 else "",
        f"anchor {image.raster_type}/{label.raster_type}"
        if {image.raster_type, label.raster_type} == {"area", "point"}
        else "",
    ]
    return ", ".join(c for c in causes if c) or "sub-tolerance residual"


def _clip(poly, x0, x1, y0, y1):
    """Sutherland–Hodgman against an axis-aligned box."""
    for axis, bound, keep_ge in ((0, x0, True), (0, x1, False), (1, y0, True), (1, y1, False)):
        out = []
        for k, cur in enumerate(poly):
            prev = poly[k - 1]
            ci = (cur[axis] >= bound) if keep_ge else (cur[axis] <= bound)
            pi = (prev[axis] >= bound) if keep_ge else (prev[axis] <= bound)
            if ci != pi:
                t = (bound - prev[axis]) / (cur[axis] - prev[axis])
                q = (prev[0] + t * (cur[0] - prev[0]), prev[1] + t * (cur[1] - prev[1]))
                out.append((bound, q[1]) if axis == 0 else (q[0], bound))
            if ci:
                out.append(cur)
        poly = out
        if not poly:
            break
    return poly


def _area(poly) -> float:
    return abs(sum(p[0] * q[1] - q[0] * p[1] for p, q in zip(poly, poly[1:] + poly[:1]))) / 2.0


def intersect_valid(aff_a: Affine, spans_a, aff_b: Affine, spans_b) -> float:
    """Exact physical area of the intersection of two row-span valid regions (A mapped into B's pixel space)."""
    to_b = aff_b.mapping_from(aff_a)
    total = 0.0
    for r, s in enumerate(spans_a):
        if s is None:
            continue
        piece = [to_b.apply(s[0], r), to_b.apply(s[1] + 1, r), to_b.apply(s[1] + 1, r + 1), to_b.apply(s[0], r + 1)]
        ys = [p[1] for p in piece]
        for rb in range(max(0, math.floor(min(ys))), min(len(spans_b), math.ceil(max(ys)))):
            sb = spans_b[rb]
            if sb is not None:
                c = _clip(piece, sb[0], sb[1] + 1, rb, rb + 1)
                total += _area(c) if len(c) >= 3 else 0.0
    return total * abs(aff_b.determinant)


def audit_pair(
    image: GeoRaster,
    label: GeoRaster,
    thresholds: Thresholds | None = None,
    rules: tuple[str, ...] = ALL_RULES,
    with_valid: bool = True,
) -> PairReport:
    t = thresholds or Thresholds()
    rep = PairReport(image=image.path, label=label.path)
    m = rep.metrics
    m.update(
        image_shape=[image.height, image.width],
        label_shape=[label.height, label.width],
        crs=[image.crs, label.crs],
        raster_type=[image.raster_type, label.raster_type],
    )
    for side, r in (("image", image), ("label", label)):
        for note in r.notes:
            if "world file disagrees" in note and "SRC" in rules:
                rep.add("SRC", WARN, f"{side}: {note}")
    if "SHAPE" in rules and (image.width, image.height) != (label.width, label.height):
        rep.add(
            "SHAPE", FAIL, f"shape differs: image {image.height}x{image.width} vs label {label.height}x{label.width}"
        )
    if image.affine is None or label.affine is None:
        if "NOGEO" in rules:
            which = [n for n, r in (("image", image), ("label", label)) if r.affine is None]
            rep.add("NOGEO", WARN, f"no georeferencing on {' and '.join(which)}: geometry checks skipped")
        return rep
    if "CRS" in rules:
        if None not in (image.crs, label.crs) and image.crs != label.crs:
            rep.add("CRS", FAIL, f"CRS differs: EPSG:{image.crs} vs EPSG:{label.crs}")
        elif None in (image.crs, label.crs):
            rep.add("CRS", INFO, "CRS unknown on at least one side (not verifiable)")
    A, B = image.affine, label.affine
    M = A.mapping_from(B)  # label pixel -> image pixel
    drifts = corner_drifts(M, label.width, label.height)
    dmax = max(max(abs(dx), abs(dy)) for dx, dy in drifts + corner_drifts(B.mapping_from(A), image.width, image.height))
    sx, sy = M.pixel_size
    m.update(
        offset_px=[M.c, M.f],
        corner_drift_px=[list(d) for d in drifts],
        drift_max_px=dmax,
        scale=[sx, sy],
        rotation_deg=math.degrees(math.atan2(M.d, M.a)),
        flip=M.determinant < 0,
    )
    if "DRIFT" in rules and dmax >= t.drift_warn:
        rep.add(
            "DRIFT",
            FAIL if dmax >= t.drift_fail else WARN,
            f"max corner drift {dmax:.3f} px ({diagnose(M, image, label)})",
        )
    if with_valid and "VALID" in rules and (None in (image.crs, label.crs) or image.crs == label.crs):
        sa, sb = valid_spans(image), valid_spans(label)
        area_a = sum(s[1] - s[0] + 1 for s in sa if s) * abs(A.determinant)
        area_b = sum(s[1] - s[0] + 1 for s in sb if s) * abs(B.determinant)
        inter = intersect_valid(A, sa, B, sb)
        union = area_a + area_b - inter
        iou = inter / union if union > 0 else 0.0
        m.update(
            valid_area=[area_a, area_b, inter], valid_iou=iou, label_valid_covered=inter / area_b if area_b > 0 else 0.0
        )
        if iou < t.valid_fail or iou < t.valid_warn:
            rep.add("VALID", FAIL if iou < t.valid_fail else WARN, f"common valid area IoU {iou:.3f}")
    return rep


# ------------------------------------------------------------------------------------------- batch
ROLE_TOKENS = frozenset(
    {"img", "image", "images", "rgb", "sat", "label", "labels", "lbl", "mask", "masks", "gt", "ann", "anno", "seg"}
)
SPLITS = {"train": "train", "training": "train", "val": "val", "valid": "val", "validation": "val", "test": "test"}


def normalize_stem(name: str, strip_tokens: frozenset[str] = ROLE_TOKENS) -> str:
    stem = name
    while Path(stem).suffix.lower() in RASTER_EXT | {".gz"}:
        stem = Path(stem).stem
    tokens = [t for t in re.split(r"[^0-9a-z]+", stem.lower()) if t]
    return "_".join([t for t in tokens if t not in strip_tokens] or tokens)


def split_of(rel: Path) -> str:
    return next((SPLITS[p.lower()] for p in rel.parts[:-1] if p.lower() in SPLITS), "")


def scan(root: str | Path, pattern: str = "**/*") -> list[Path]:
    return sorted(
        (p for p in Path(root).glob(pattern) if p.is_file() and p.suffix.lower() in RASTER_EXT),
        key=lambda q: q.as_posix(),
    )


@dataclass
class Pairing:
    pairs: list[tuple[str, str]] = field(default_factory=list)
    orphan_images: list[str] = field(default_factory=list)
    orphan_labels: list[str] = field(default_factory=list)
    collisions: list[dict] = field(default_factory=list)
    cross_split: list[dict] = field(default_factory=list)


def pair_files(images, labels, image_root, label_root, strip_tokens: frozenset[str] = ROLE_TOKENS) -> Pairing:
    """Bipartite grouping by (split, normalised stem); any group with >1 file on a side is a collision."""
    groups: dict[tuple[str, str], tuple[list[str], list[str]]] = defaultdict(lambda: ([], []))
    for side, files, root in ((0, images, image_root), (1, labels, label_root)):
        for p in files:
            groups[(split_of(Path(p).relative_to(root)), normalize_stem(Path(p).name, strip_tokens))][side].append(
                Path(p).as_posix()
            )
    res = Pairing()
    splits_by_stem: dict[str, set[str]] = defaultdict(set)
    for key in sorted(groups):
        ims, lbs = sorted(groups[key][0]), sorted(groups[key][1])
        splits_by_stem[key[1]].add(key[0])
        if len(ims) > 1 or len(lbs) > 1:
            res.collisions.append({"split": key[0], "stem": key[1], "images": ims, "labels": lbs})
        elif ims and lbs:
            res.pairs.append((ims[0], lbs[0]))
        else:
            (res.orphan_images if ims else res.orphan_labels).append((ims or lbs)[0])
    for stem in sorted(splits_by_stem):
        sp = sorted(s for s in splits_by_stem[stem] if s)
        if len(sp) > 1:
            res.cross_split.append({"stem": stem, "splits": sp, "kind": "name"})
    return res


def geometric_duplicates(rasters: list[GeoRaster], splits: list[str]) -> list[dict]:
    """Tiles with identical (CRS, shape, normalised affine) appearing in different splits."""
    groups: dict[tuple, list[tuple[str, str]]] = defaultdict(list)
    for r, s in zip(rasters, splits):
        if r.affine is not None and s:
            groups[(r.crs, r.width, r.height) + tuple(round(v, 6) for v in r.affine)].append((s, r.path))
    out = []
    for k in sorted(groups, key=repr):
        sp = sorted({s for s, _ in groups[k]})
        if len(sp) > 1:
            out.append({"kind": "footprint", "splits": sp, "files": sorted(p for _, p in groups[k])})
    return out
