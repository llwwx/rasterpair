"""Exact polygon geometry for footprints and row-span valid regions (no rasterisation)."""

from __future__ import annotations

import math

from .affine import Affine

Point = tuple[float, float]


def polygon_area(poly: list[Point]) -> float:
    s = 0.0
    n = len(poly)
    for k in range(n):
        x1, y1 = poly[k]
        x2, y2 = poly[(k + 1) % n]
        s += x1 * y2 - x2 * y1
    return abs(s) / 2.0


def clip_rect(poly: list[Point], x0: float, x1: float, y0: float, y1: float) -> list[Point]:
    """Sutherland-Hodgman clip of a polygon against an axis-aligned rectangle."""

    def clip(pts: list[Point], inside, inter) -> list[Point]:
        out: list[Point] = []
        n = len(pts)
        for k in range(n):
            cur = pts[k]
            prev = pts[k - 1]
            ci, pi = inside(cur), inside(prev)
            if ci:
                if not pi:
                    out.append(inter(prev, cur))
                out.append(cur)
            elif pi:
                out.append(inter(prev, cur))
        return out

    def ix(xv):
        def f(p, q):
            t = (xv - p[0]) / (q[0] - p[0])
            return (xv, p[1] + t * (q[1] - p[1]))
        return f

    def iy(yv):
        def f(p, q):
            t = (yv - p[1]) / (q[1] - p[1])
            return (p[0] + t * (q[0] - p[0]), yv)
        return f

    pts = poly
    for inside, inter in (
        (lambda p: p[0] >= x0, ix(x0)),
        (lambda p: p[0] <= x1, ix(x1)),
        (lambda p: p[1] >= y0, iy(y0)),
        (lambda p: p[1] <= y1, iy(y1)),
    ):
        if not pts:
            return []
        pts = clip(pts, inside, inter)
    return pts


def footprint(aff: Affine, width: int, height: int) -> list[Point]:
    return [aff.apply(0, 0), aff.apply(width, 0), aff.apply(width, height), aff.apply(0, height)]


def valid_area_px(spans: list[tuple[int, int] | None]) -> int:
    return sum(s[1] - s[0] + 1 for s in spans if s is not None)


def intersect_valid(
    aff_a: Affine,
    spans_a: list[tuple[int, int] | None],
    aff_b: Affine,
    spans_b: list[tuple[int, int] | None],
) -> float:
    """Physical area of (valid region A) ∩ (valid region B).

    Each valid region is the union of row pieces [first, last+1] x [r, r+1] in its own pixel
    space. A's pieces are mapped into B's pixel space, where B's pieces are axis-aligned.
    """
    to_b = aff_b.inverse() * aff_a
    det_b = abs(aff_b.determinant)
    hb = len(spans_b)
    total = 0.0
    for r, s in enumerate(spans_a):
        if s is None:
            continue
        piece = [to_b.apply(s[0], r), to_b.apply(s[1] + 1, r), to_b.apply(s[1] + 1, r + 1), to_b.apply(s[0], r + 1)]
        ys = [p[1] for p in piece]
        r0 = max(0, int(math.floor(min(ys))))
        r1 = min(hb - 1, int(math.ceil(max(ys))) - 1)
        for rb in range(r0, r1 + 1):
            sb = spans_b[rb]
            if sb is None:
                continue
            clipped = clip_rect(piece, sb[0], sb[1] + 1, rb, rb + 1)
            if len(clipped) >= 3:
                total += polygon_area(clipped)
    return total * det_b


def span_outline(aff: Affine, spans: list[tuple[int, int] | None]) -> list[list[Point]]:
    """Outline polygons of the valid region (one polygon per run of consecutive valid rows)."""
    polys: list[list[Point]] = []
    left: list[Point] = []
    right: list[Point] = []
    for r, s in enumerate(spans + [None]):
        if s is None:
            if left:
                polys.append(left + right[::-1])
                left, right = [], []
            continue
        left += [aff.apply(s[0], r), aff.apply(s[0], r + 1)]
        right += [aff.apply(s[1] + 1, r), aff.apply(s[1] + 1, r + 1)]
    return polys
