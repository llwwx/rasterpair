"""Single image–label pair geometric alignment and valid-area audit."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from . import geometry
from .affine import Affine
from .georef import GeoRaster, valid_spans

PASS, WARN, FAIL, INFO = "PASS", "WARN", "FAIL", "INFO"
_RANK = {INFO: 0, PASS: 0, WARN: 1, FAIL: 2}

# Upgraded after ablation: RTYPE (false positives only), RES/ORIGIN/FLIP/BBOX (subsumed by DRIFT) removed.
ALL_RULES = ("SHAPE", "NOGEO", "CRS", "SRC", "DRIFT", "VALID")


@dataclass
class Thresholds:
    drift_warn: float = 0.05
    drift_fail: float = 0.25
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
        if _RANK[level] > _RANK[self.verdict]:
            self.verdict = level

    def to_dict(self) -> dict:
        return {
            "image": self.image,
            "label": self.label,
            "verdict": self.verdict,
            "findings": [f.__dict__ for f in self.findings],
            "metrics": self.metrics,
        }


def diagnose(m: Affine, image: GeoRaster, label: GeoRaster) -> str:
    """Name the components of the label->image pixel map that cause the drift."""
    causes = []
    if m.determinant < 0:
        causes.append("axis flip")
    sx, sy = math.hypot(m.a, m.d), math.hypot(m.b, m.e)
    if abs(sx - 1) > 1e-9 or abs(sy - 1) > 1e-9:
        causes.append(f"scale {sx:.5f}x{sy:.5f}")
    rot = math.degrees(math.atan2(m.d, m.a))
    if abs(rot) > 1e-7 and m.determinant > 0:
        causes.append(f"rotation {rot:.4f} deg")
    if abs(m.c) > 1e-9 or abs(m.f) > 1e-9:
        causes.append(f"origin offset ({m.c:+.3f}, {m.f:+.3f}) px")
    if image.raster_type != label.raster_type and {image.raster_type, label.raster_type} == {"area", "point"}:
        causes.append(f"anchor {image.raster_type}/{label.raster_type}")
    return ", ".join(causes) or "sub-tolerance residual"


def corner_drifts(m: Affine, w: int, h: int) -> list[tuple[float, float]]:
    """Drift vectors m(c) - c at the four corners of a w x h grid."""
    return [(m.apply(x, y)[0] - x, m.apply(x, y)[1] - y) for x, y in ((0, 0), (w, 0), (0, h), (w, h))]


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
    m["image_shape"] = [image.height, image.width]
    m["label_shape"] = [label.height, label.width]
    m["crs"] = [image.crs, label.crs]
    m["raster_type"] = [image.raster_type, label.raster_type]
    for note in image.notes:
        if "world file disagrees" in note and "SRC" in rules:
            rep.add("SRC", WARN, f"image: {note}")
    for note in label.notes:
        if "world file disagrees" in note and "SRC" in rules:
            rep.add("SRC", WARN, f"label: {note}")

    if "SHAPE" in rules and (image.width, image.height) != (label.width, label.height):
        rep.add("SHAPE", FAIL, f"shape differs: image {image.height}x{image.width} vs label {label.height}x{label.width}")

    if image.affine is None or label.affine is None:
        if "NOGEO" in rules:
            which = [n for n, r in (("image", image), ("label", label)) if r.affine is None]
            rep.add("NOGEO", WARN, f"no georeferencing on {' and '.join(which)}: geometry checks skipped")
        return rep

    if "CRS" in rules:
        if image.crs is not None and label.crs is not None and image.crs != label.crs:
            rep.add("CRS", FAIL, f"CRS differs: EPSG:{image.crs} vs EPSG:{label.crs}")
        elif image.crs is None or label.crs is None:
            rep.add("CRS", INFO, "CRS unknown on at least one side (not verifiable)")
    A, B = image.affine, label.affine
    M = A.inverse() * B  # label pixel -> image pixel
    Minv = M.inverse()
    off = (M.c, M.f)
    m["offset_px"] = [off[0], off[1]]
    drifts_l = corner_drifts(M, label.width, label.height)
    drifts_i = corner_drifts(Minv, image.width, image.height)
    dmax = max(max(abs(dx), abs(dy)) for dx, dy in drifts_l + drifts_i)
    m["corner_drift_px"] = [[dx, dy] for dx, dy in drifts_l]
    m["drift_max_px"] = dmax
    sx = math.hypot(M.a, M.d)
    sy = math.hypot(M.b, M.e)
    m["scale"] = [sx, sy]
    m["rotation_deg"] = math.degrees(math.atan2(M.d, M.a))
    m["flip"] = M.determinant < 0

    if "DRIFT" in rules and dmax >= t.drift_warn:
        level = FAIL if dmax >= t.drift_fail else WARN
        rep.add("DRIFT", level, f"max corner drift {dmax:.3f} px ({diagnose(M, image, label)})")

    crs_ok = image.crs is None or label.crs is None or image.crs == label.crs
    if with_valid and crs_ok and "VALID" in rules:
        sa = valid_spans(image)
        sb = valid_spans(label)
        area_a = geometry.valid_area_px(sa) * abs(A.determinant)
        area_b = geometry.valid_area_px(sb) * abs(B.determinant)
        inter = geometry.intersect_valid(A, sa, B, sb)
        union = area_a + area_b - inter
        iou = inter / union if union > 0 else 0.0
        m["valid_area"] = [area_a, area_b, inter]
        m["valid_iou"] = iou
        m["label_valid_covered"] = inter / area_b if area_b > 0 else 0.0
        if iou < t.valid_fail:
            rep.add("VALID", FAIL, f"common valid area IoU {iou:.3f}")
        elif iou < t.valid_warn:
            rep.add("VALID", WARN, f"common valid area IoU {iou:.3f}")
    return rep
