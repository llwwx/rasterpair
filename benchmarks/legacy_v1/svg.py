"""Single-file SVG overlay drawn in true physical coordinates (no interpolation, no resampling).

Every grid-derived vertex is ``affine(i, j)`` for integer lattice indices (i, j); each drawing
group carries ``data-view`` so the mapping back to pixel space is checkable.
"""

from __future__ import annotations

import math
from xml.sax.saxutils import escape

from . import geometry
from .affine import Affine
from .georef import GeoRaster, read_band, valid_spans

STYLE = {
    "image": "#0072B2",
    "label": "#D55E00",
    "overlap": "#009E73",
    "PASS": "#009E73",
    "WARN": "#E69F00",
    "FAIL": "#B2182B",
    "ink": "#222222",
    "muted": "#6B6B6B",
    "rule": "#D9D9D9",
    "font": "Helvetica, Arial, 'DejaVu Sans', sans-serif",
}
MAX_SEGMENTS = 30000
PIXEL_IDENTITY = Affine(1.0, 0.0, 0.0, 0.0, -1.0, 0.0)


class View:
    def __init__(self, xmin: float, ymax: float, s: float, ox: float, oy: float):
        self.xmin, self.ymax, self.s, self.ox, self.oy = xmin, ymax, s, ox, oy

    def __call__(self, p):
        return (self.ox + self.s * (p[0] - self.xmin), self.oy + self.s * (self.ymax - p[1]))

    def attr(self) -> str:
        return f'data-view="{self.s!r} {self.ox!r} {self.oy!r} {self.xmin!r} {self.ymax!r}"'


def _fmt(v: float) -> str:
    return f"{v:.3f}".rstrip("0").rstrip(".")


def _pts(view: View, pts) -> str:
    return " ".join(f"{_fmt(x)},{_fmt(y)}" for x, y in (view(p) for p in pts))


def _runs(keyed: dict[int, list[int]]) -> list[tuple[int, int, int]]:
    out = []
    for k in sorted(keyed):
        vals = sorted(keyed[k])
        start = prev = vals[0]
        for v in vals[1:]:
            if v != prev + 1:
                out.append((k, start, prev + 1))
                start = v
            prev = v
        out.append((k, start, prev + 1))
    return out


def edge_segments(band: list[list[float]], mode: str) -> list[tuple[int, int, int, int]]:
    """Pixel-boundary segments as integer lattice endpoints (i0, j0, i1, j1).

    mode="label": boundaries between differing classes.
    mode="image": boundaries where |forward difference| exceeds the 90th percentile.
    """
    h = len(band)
    w = len(band[0]) if h else 0
    thr = 0.0
    if mode == "image":
        diffs = []
        for y in range(h):
            row = band[y]
            for x in range(w - 1):
                d = abs(row[x + 1] - row[x])
                if d > 0 and d == d:
                    diffs.append(d)
            if y + 1 < h:
                nxt = band[y + 1]
                for x in range(w):
                    d = abs(nxt[x] - row[x])
                    if d > 0 and d == d:
                        diffs.append(d)
        if diffs:
            diffs.sort()
            thr = diffs[int(0.9 * (len(diffs) - 1))]
    vert: dict[int, list[int]] = {}
    horz: dict[int, list[int]] = {}
    for y in range(h):
        row = band[y]
        for x in range(w - 1):
            d = abs(row[x + 1] - row[x])
            if (mode == "label" and row[x + 1] != row[x]) or (mode == "image" and d > thr):
                vert.setdefault(x + 1, []).append(y)
        if y + 1 < h:
            nxt = band[y + 1]
            for x in range(w):
                d = abs(nxt[x] - row[x])
                if (mode == "label" and nxt[x] != row[x]) or (mode == "image" and d > thr):
                    horz.setdefault(y + 1, []).append(x)
    segs = [(x, y0, x, y1) for x, y0, y1 in _runs(vert)] if vert else []
    segs += [(x0, y, x1, y) for y, x0, x1 in _runs(horz)] if horz else []
    return segs[:MAX_SEGMENTS]


def render_pair_svg(image: GeoRaster, label: GeoRaster, report: dict | None = None) -> str:
    A = image.affine or PIXEL_IDENTITY
    B = label.affine or PIXEL_IDENTITY
    W, H = 980, 640
    panel = (24, 64, 600, 552)  # x, y, w, h
    fa = geometry.footprint(A, image.width, image.height)
    fb = geometry.footprint(B, label.width, label.height)
    xs = [p[0] for p in fa + fb]
    ys = [p[1] for p in fa + fb]
    span = max(max(xs) - min(xs), max(ys) - min(ys)) or 1.0
    pad = 0.04 * span
    xmin, xmax, ymin, ymax = min(xs) - pad, max(xs) + pad, min(ys) - pad, max(ys) + pad
    s = min(panel[2] / (xmax - xmin), panel[3] / (ymax - ymin))
    ox = panel[0] + (panel[2] - s * (xmax - xmin)) / 2
    oy = panel[1] + (panel[3] - s * (ymax - ymin)) / 2
    view = View(xmin, ymax, s, ox, oy)
    c_img, c_lbl, c_ov = STYLE["image"], STYLE["label"], STYLE["overlap"]
    font = STYLE["font"]
    verdict = (report or {}).get("verdict", "")
    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" '
        f'font-family="{font}" data-rasterpair="overlay">',
        f'<rect width="{W}" height="{H}" fill="#FFFFFF"/>',
        f'<text x="24" y="30" font-size="15" font-weight="700" fill="{STYLE["ink"]}">rasterpair overlay</text>',
        f'<text x="24" y="50" font-size="11" fill="{STYLE["muted"]}">{escape(_short(image.path))} '
        f'\u2194 {escape(_short(label.path))}</text>',
    ]
    if verdict:
        out.append(
            f'<rect x="{W - 110}" y="16" width="86" height="24" rx="4" fill="{STYLE.get(verdict, STYLE["muted"])}"/>'
            f'<text x="{W - 67}" y="33" font-size="13" font-weight="700" fill="#FFFFFF" '
            f'text-anchor="middle">{verdict}</text>'
        )
    out.append(f'<rect x="{panel[0]}" y="{panel[1]}" width="{panel[2]}" height="{panel[3]}" fill="none" stroke="{STYLE["rule"]}"/>')
    out.append(f'<g {view.attr()} data-role="main">')
    # valid-region intersection via clipPath (exact, vector)
    sa = valid_spans(image)
    sb = valid_spans(label)
    pa = geometry.span_outline(A, sa)
    pb = geometry.span_outline(B, sb)
    out.append('<defs><clipPath id="rp-va">')
    for poly in pa:
        out.append(f'<polygon data-grid="image" points="{_pts(view, poly)}"/>')
    out.append("</clipPath></defs>")
    for poly in pa:
        out.append(f'<polygon data-grid="image" points="{_pts(view, poly)}" fill="{c_img}" fill-opacity="0.06" stroke="none"/>')
    for poly in pb:
        out.append(f'<polygon data-grid="label" points="{_pts(view, poly)}" fill="{c_lbl}" fill-opacity="0.06" stroke="none"/>')
    for poly in pb:
        out.append(f'<polygon data-grid="label" clip-path="url(#rp-va)" points="{_pts(view, poly)}" fill="{c_ov}" fill-opacity="0.22" stroke="none"/>')
    # edges
    bi = read_band(image, 0)
    bl = read_band(label, 0)
    for band, aff, grid, color, mode, width in ((bi, A, "image", c_img, "image", 0.5), (bl, B, "label", c_lbl, "label", 0.7)):
        if band is None:
            continue
        segs = edge_segments(band, mode)
        d = []
        for i0, j0, i1, j1 in segs:
            p0 = view(aff.apply(i0, j0))
            p1 = view(aff.apply(i1, j1))
            d.append(f"M{_fmt(p0[0])},{_fmt(p0[1])}L{_fmt(p1[0])},{_fmt(p1[1])}")
        out.append(f'<path data-grid="{grid}" d="{"".join(d)}" stroke="{color}" stroke-width="{width}" fill="none" stroke-linecap="butt"/>')
    for poly, grid, color, dash in ((fa, "image", c_img, "6 3"), (fb, "label", c_lbl, "")):
        out.append(
            f'<polygon data-grid="{grid}" points="{_pts(view, poly)}" fill="none" stroke="{color}" stroke-width="1.4"'
            + (f' stroke-dasharray="{dash}"' if dash else "") + "/>"
        )
    for aff, color in ((A, c_img), (B, c_lbl)):
        x, y = view(aff.apply(0, 0))
        out.append(f'<circle cx="{_fmt(x)}" cy="{_fmt(y)}" r="3.2" fill="{color}"/>')
    out.append("</g>")
    # corner insets
    corners = [(0, 0, "UL"), (image.width, 0, "UR"), (0, image.height, "LL"), (image.width, image.height, "LR")]
    ix0, iy0, isz, gap = 648, 64, 150, 14
    for k, (ci, cj, name) in enumerate(corners):
        gx = ix0 + (k % 2) * (isz + gap)
        gy = iy0 + (k // 2) * (isz + gap + 16)
        out.append(_inset(A, B, image, label, ci, cj, name, gx, gy, isz, k))
    # metrics block
    out.append(_metrics_block(report, 648, 432))
    # legend
    ly = H - 18
    items = [(c_img, "image grid / edges", "6 3"), (c_lbl, "label grid / boundary", ""), (c_ov, "common valid area", None)]
    lx = 24
    for color, text, dash in items:
        if dash is None:
            out.append(f'<rect x="{lx}" y="{ly - 9}" width="18" height="10" fill="{color}" fill-opacity="0.35"/>')
        else:
            out.append(
                f'<line x1="{lx}" y1="{ly - 4}" x2="{lx + 18}" y2="{ly - 4}" stroke="{color}" stroke-width="2"'
                + (f' stroke-dasharray="{dash}"' if dash else "") + "/>"
            )
        out.append(f'<text x="{lx + 24}" y="{ly}" font-size="11" fill="{STYLE["ink"]}">{text}</text>')
        lx += 190
    out.append(f'<text x="{W - 24}" y="{ly}" font-size="10" fill="{STYLE["muted"]}" text-anchor="end">'
               "vector overlay in physical coordinates \u00b7 no resampling</text>")
    out.append("</svg>")
    return "\n".join(out)


def _short(p: str) -> str:
    p = p.replace("\\", "/")
    return p if len(p) <= 60 else "\u2026" + p[-58:]


def _inset(A: Affine, B: Affine, image, label, ci, cj, name, gx, gy, size, k) -> str:
    n = 3
    center = A.apply(ci, cj)
    pix = max(A.pixel_size)
    half = (n + 0.5) * pix
    s = size / (2 * half)
    view = View(center[0] - half, center[1] + half, s, gx, gy)
    out = [f'<g {view.attr()} data-role="inset">',
           f'<clipPath id="rp-in{k}"><rect x="{gx}" y="{gy}" width="{size}" height="{size}"/></clipPath>',
           f'<rect x="{gx}" y="{gy}" width="{size}" height="{size}" fill="#FAFAFA" stroke="{STYLE["rule"]}"/>',
           f'<g clip-path="url(#rp-in{k})">']
    Bi = B.inverse()
    lc = Bi.apply(*center)
    for aff, grid, color, (c0, c1), width, dash in (
        (A, "image", STYLE["image"], (ci, cj), 0.9, "3 2"),
        (B, "label", STYLE["label"], (round(lc[0]), round(lc[1])), 1.1, ""),
    ):
        d = []
        for t in range(-n - 1, n + 2):
            for p0, p1 in ((aff.apply(c0 + t, c1 - n - 1), aff.apply(c0 + t, c1 + n + 1)),
                           (aff.apply(c0 - n - 1, c1 + t), aff.apply(c0 + n + 1, c1 + t))):
                a, b = view(p0), view(p1)
                d.append(f"M{_fmt(a[0])},{_fmt(a[1])}L{_fmt(b[0])},{_fmt(b[1])}")
        out.append(f'<path data-grid="{grid}" d="{"".join(d)}" stroke="{color}" stroke-width="{width}" fill="none"'
                   + (f' stroke-dasharray="{dash}"' if dash else "") + "/>")
    lw = label.width if ci else 0
    lh = label.height if cj else 0
    p_img = view(center)
    p_lbl = view(B.apply(lw, lh))
    out.append(f'<circle cx="{_fmt(p_img[0])}" cy="{_fmt(p_img[1])}" r="3" fill="{STYLE["image"]}"/>')
    out.append(f'<circle cx="{_fmt(p_lbl[0])}" cy="{_fmt(p_lbl[1])}" r="3" fill="{STYLE["label"]}"/>')
    if math.dist(p_img, p_lbl) > 2:
        out.append(f'<line x1="{_fmt(p_img[0])}" y1="{_fmt(p_img[1])}" x2="{_fmt(p_lbl[0])}" y2="{_fmt(p_lbl[1])}" '
                   f'stroke="{STYLE["ink"]}" stroke-width="1"/>')
    out.append("</g>")
    Ai = A.inverse()
    lp = Ai.apply(*B.apply(lw, lh))
    drift = max(abs(lp[0] - ci), abs(lp[1] - cj))
    out.append(f'<text x="{gx}" y="{gy + size + 13}" font-size="10.5" fill="{STYLE["ink"]}">'
               f'<tspan font-weight="700">{name}</tspan> drift {drift:.3f} px</text>')
    out.append("</g>")
    return "".join(out)


def _metrics_block(report: dict | None, x: int, y: int) -> str:
    if not report:
        return ""
    m = report.get("metrics", {})
    lines = []
    if "offset_px" in m:
        lines.append(f"origin offset  ({m['offset_px'][0]:+.3f}, {m['offset_px'][1]:+.3f}) px")
    if "drift_max_px" in m:
        lines.append(f"max corner drift  {m['drift_max_px']:.3f} px")
    if "valid_iou" in m:
        lines.append(f"common valid IoU  {m['valid_iou']:.3f}")
    crs = m.get("crs", [None, None])
    lines.append(f"CRS  {crs[0]} / {crs[1]}")
    rt = m.get("raster_type", [None, None])
    lines.append(f"raster type  {rt[0]} / {rt[1]}")
    parts = [f'<g data-role="metrics"><text x="{x}" y="{y}" font-size="11" fill="{STYLE["ink"]}">']
    for k, line in enumerate(lines):
        parts.append(f'<tspan x="{x}" dy="{0 if k == 0 else 15}">{escape(line)}</tspan>')
    parts.append("</text>")
    fy = y + 15 * len(lines) + 6
    for f in report.get("findings", [])[:5]:
        parts.append(f'<text x="{x}" y="{fy}" font-size="10" fill="{STYLE.get(f["level"], STYLE["ink"])}">'
                     f'{escape(f["code"])}: {escape(f["message"][:44])}</text>')
        fy += 13
    parts.append("</g>")
    return "".join(parts)
