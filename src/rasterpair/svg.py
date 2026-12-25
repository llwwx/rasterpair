"""Single-file SVG overlay in true physical coordinates. Contract: no interpolation, no resampling.

Every grid-derived vertex is ``affine(i, j)`` of an integer lattice point (i, j) of its own raster,
mapped by the uniform display transform declared in the enclosing ``data-view`` attribute.
"""

from __future__ import annotations

import math
from xml.sax.saxutils import escape

from .raster import Affine, GeoRaster, read_band, valid_spans

STYLE = {
    "image": "#0072B2",
    "label": "#D55E00",
    "overlap": "#009E73",
    "PASS": "#009E73",
    "WARN": "#E69F00",
    "FAIL": "#B2182B",
    "ink": "#1A1A1A",
    "muted": "#666666",
    "rule": "#D0D0D0",
    "panel": "#FAFAF7",
    "font": "Helvetica, Arial, 'DejaVu Sans', sans-serif",
}
MAX_SEGMENTS = 30000
EDGE_QUANTILE = 0.97
PIXEL_SPACE = Affine(1.0, 0.0, 0.0, 0.0, -1.0, 0.0)  # used when a raster has no georeferencing


class View:
    """Uniform scale + y flip from map coordinates to SVG user units."""

    def __init__(self, xmin, ymax, s, ox, oy):
        self.xmin, self.ymax, self.s, self.ox, self.oy = xmin, ymax, s, ox, oy

    def __call__(self, p):
        return (self.ox + self.s * (p[0] - self.xmin), self.oy + self.s * (self.ymax - p[1]))

    def attr(self) -> str:
        return f'data-view="{self.s!r} {self.ox!r} {self.oy!r} {self.xmin!r} {self.ymax!r}"'


def _f(v: float) -> str:
    return f"{v:.3f}".rstrip("0").rstrip(".")


def _poly(view, pts) -> str:
    return " ".join(f"{_f(x)},{_f(y)}" for x, y in map(view, pts))


def _path(view, aff, segs) -> str:
    out = []
    for i0, j0, i1, j1 in segs:
        (x0, y0), (x1, y1) = view(aff.apply(i0, j0)), view(aff.apply(i1, j1))
        out.append(f"M{_f(x0)},{_f(y0)}L{_f(x1)},{_f(y1)}")
    return "".join(out)


def edge_segments(rows, mode: str) -> list[tuple[int, int, int, int]]:
    """Pixel-boundary segments (integer lattice endpoints) where neighbouring samples differ.

    mode="label": any class change. mode="image": |forward difference| above the EDGE_QUANTILE of
    positive differences, i.e. intensity edges located on the pixel boundary itself.
    """
    h = len(rows)
    pairs = [((x + 1, y, 0), rows[y][x + 1], rows[y][x]) for y in range(h) for x in range(len(rows[y]) - 1)]
    pairs += [((x, y + 1, 1), rows[y + 1][x], rows[y][x]) for y in range(h - 1) for x in range(len(rows[y]))]
    if mode == "image":
        diffs = sorted(abs(a - b) for _, a, b in pairs if a != b and a == a and b == b)
        q = lambda f: diffs[int(f * (len(diffs) - 1))] if diffs else 0.0  # noqa: E731
        thr = max(q(EDGE_QUANTILE), 0.25 * q(0.999))  # texture-robust: tracks the strongest object contrast
        hits = [k for k, a, b in pairs if abs(a - b) > thr]
    else:
        hits = [k for k, a, b in pairs if a != b]
    runs: dict[tuple[int, int], list[int]] = {}
    for a, b, horiz in hits:  # vertical edge: (column x+1, row y, 0); horizontal edge: (column x, row y+1, 1)
        runs.setdefault((horiz, b if horiz else a), []).append(a if horiz else b)
    segs = []
    for (horiz, fixed), vals in sorted(runs.items()):
        vals.sort()
        start = vals[0]
        for prev, nxt in zip(vals, vals[1:] + [None]):
            if nxt != prev + 1:
                segs.append((start, fixed, prev + 1, fixed) if horiz else (fixed, start, fixed, prev + 1))
                start = nxt
    return segs[:MAX_SEGMENTS]


def span_outline(aff: Affine, spans) -> list[list[tuple[float, float]]]:
    polys, left, right = [], [], []
    for r, s in enumerate(list(spans) + [None]):
        if s is None:
            if left:
                polys.append(left + right[::-1])
            left, right = [], []
            continue
        left += [aff.apply(s[0], r), aff.apply(s[0], r + 1)]
        right += [aff.apply(s[1] + 1, r), aff.apply(s[1] + 1, r + 1)]
    return polys


def _nice(x: float) -> float:
    e = 10 ** math.floor(math.log10(x))
    return next(m * e for m in (5, 2, 1) if m * e <= x)


def render_pair_svg(image: GeoRaster, label: GeoRaster, report: dict | None = None) -> str:
    A, B = image.affine or PIXEL_SPACE, label.affine or PIXEL_SPACE
    W, H, S = 1000, 660, STYLE
    px, py, pw, ph = 28, 78, 600, 540
    fa = [A.apply(x * image.width, y * image.height) for x, y in ((0, 0), (1, 0), (1, 1), (0, 1))]
    fb = [B.apply(x * label.width, y * label.height) for x, y in ((0, 0), (1, 0), (1, 1), (0, 1))]
    xs, ys = [p[0] for p in fa + fb], [p[1] for p in fa + fb]
    pad = 0.04 * (max(max(xs) - min(xs), max(ys) - min(ys)) or 1.0)
    x0, x1, y0, y1 = min(xs) - pad, max(xs) + pad, min(ys) - pad, max(ys) + pad
    s = min(pw / (x1 - x0), ph / (y1 - y0))
    view = View(x0, y1, s, px + (pw - s * (x1 - x0)) / 2, py + (ph - s * (y1 - y0)) / 2)
    verdict = (report or {}).get("verdict", "")
    o = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" '
        f'font-family="{S["font"]}" data-rasterpair="overlay">',
        f'<rect width="{W}" height="{H}" fill="#FFFFFF"/>',
        f'<text x="{px}" y="34" font-size="16" font-weight="700" fill="{S["ink"]}">Image–label alignment</text>',
        f'<text x="{px}" y="54" font-size="10.5" fill="{S["muted"]}">{escape(_short(image.path))}  \u2194  '
        f"{escape(_short(label.path))}</text>",
    ]
    if verdict:
        o.append(
            f'<rect x="{W - 118}" y="20" width="90" height="26" rx="13" fill="{S.get(verdict, S["muted"])}"/>'
            f'<text x="{W - 73}" y="38" font-size="13" font-weight="700" fill="#FFFFFF" text-anchor="middle" '
            f'letter-spacing="0.5">{verdict}</text>'
        )
    o.append(
        _letter("a", px, py - 8) + f'<text x="{px + 16}" y="{py - 8}" font-size="11.5" fill="{S["ink"]}">'
        "Physical-space overlay</text>"
    )
    o.append(
        f'<rect x="{px}" y="{py}" width="{pw}" height="{ph}" fill="{S["panel"]}" stroke="{S["rule"]}" stroke-width="0.8"/>'
    )
    o.append(f'<g {view.attr()} data-role="main">')
    pa, pb = span_outline(A, valid_spans(image)), span_outline(B, valid_spans(label))
    o.append(
        '<defs><clipPath id="rp-va">'
        + "".join(f'<polygon data-grid="image" points="{_poly(view, q)}"/>' for q in pa)
        + "</clipPath></defs>"
    )
    o += [f'<polygon data-grid="image" points="{_poly(view, q)}" fill="{S["image"]}" fill-opacity="0.05"/>' for q in pa]
    o += [f'<polygon data-grid="label" points="{_poly(view, q)}" fill="{S["label"]}" fill-opacity="0.05"/>' for q in pb]
    o += [
        f'<polygon data-grid="label" clip-path="url(#rp-va)" points="{_poly(view, q)}" fill="{S["overlap"]}" '
        'fill-opacity="0.16"/>'
        for q in pb
    ]
    for r, aff, grid, mode, width in ((image, A, "image", "image", 0.45), (label, B, "label", "label", 0.75)):
        rows = read_band(r, 0)
        if rows is not None:
            o.append(
                f'<path data-grid="{grid}" d="{_path(view, aff, edge_segments(rows, mode))}" stroke="{S[grid]}" '
                f'stroke-width="{width}" fill="none"/>'
            )
    for q, grid, dash in ((fa, "image", ' stroke-dasharray="5 3"'), (fb, "label", "")):
        o.append(
            f'<polygon data-grid="{grid}" points="{_poly(view, q)}" fill="none" stroke="{S[grid]}" stroke-width="1.3"{dash}/>'
        )
    for aff, grid in ((A, "image"), (B, "label")):
        cx, cy = view(aff.apply(0, 0))
        o.append(f'<circle cx="{_f(cx)}" cy="{_f(cy)}" r="3.2" fill="{S[grid]}" stroke="#FFFFFF" stroke-width="0.8"/>')
    o.append("</g>")
    bar = _nice((x1 - x0) / 5)
    bx, by = px + 14, py + ph - 16
    o.append(
        f'<g data-role="scalebar"><rect x="{bx}" y="{by}" width="{_f(bar * s)}" height="4" fill="{S["ink"]}"/>'
        f'<text x="{bx}" y="{by - 5}" font-size="10" fill="{S["ink"]}">{_f(bar)} map units</text></g>'
    )
    o.append(
        _letter("b", 660, py - 8) + f'<text x="676" y="{py - 8}" font-size="11.5" fill="{S["ink"]}">'
        "Corner grids (image vs label)</text>"
    )
    for k, (cx, cy, name) in enumerate(((0, 0, "UL"), (1, 0, "UR"), (0, 1, "LL"), (1, 1, "LR"))):
        o.append(_inset(A, B, image, label, cx, cy, name, 660 + (k % 2) * 160, py + (k // 2) * 172, 148, k))
    o.append(_letter("c", 660, 448) + f'<text x="676" y="448" font-size="11.5" fill="{S["ink"]}">Audit</text>')
    o.append(_metrics(report, 660, 470))
    ly = H - 16
    for k, (key, text) in enumerate(
        (
            ("image", "image grid · gradient edges"),
            ("label", "label grid · class boundary"),
            ("overlap", "common valid area"),
        )
    ):
        lx = px + 200 * k
        o.append(
            f'<rect x="{lx}" y="{ly - 9}" width="16" height="9" fill="{S[key]}" fill-opacity="0.35"/>'
            if key == "overlap"
            else f'<line x1="{lx}" y1="{ly - 4}" x2="{lx + 16}" y2="{ly - 4}" stroke="{S[key]}" stroke-width="2"'
            + (' stroke-dasharray="5 3"' if key == "image" else "")
            + "/>"
        )
        o.append(f'<text x="{lx + 22}" y="{ly}" font-size="10.5" fill="{S["ink"]}">{text}</text>')
    o.append(
        f'<text x="{W - 28}" y="{ly}" font-size="9.5" fill="{S["muted"]}" text-anchor="end">'
        "vector overlay at true map coordinates · no resampling</text></svg>"
    )
    return "\n".join(o)


def _letter(ch: str, x: float, y: float) -> str:
    return f'<text x="{x}" y="{y}" font-size="14" font-weight="700" fill="{STYLE["ink"]}">{ch}</text>'


def _short(p: str) -> str:
    p = p.replace("\\", "/")
    return p if len(p) <= 64 else "\u2026" + p[-62:]


def _inset(A, B, image, label, cx, cy, name, gx, gy, size, k) -> str:
    n, S = 3, STYLE
    ci, cj = cx * image.width, cy * image.height
    centre = A.apply(ci, cj)
    half = (n + 0.5) * max(A.pixel_size)
    view = View(centre[0] - half, centre[1] + half, size / (2 * half), gx, gy)
    lc = B.inverse().apply(*centre)
    o = [
        f'<g {view.attr()} data-role="inset"><clipPath id="rp-in{k}"><rect x="{gx}" y="{gy}" width="{size}" '
        f'height="{size}"/></clipPath><rect x="{gx}" y="{gy}" width="{size}" height="{size}" fill="{S["panel"]}" '
        f'stroke="{S["rule"]}" stroke-width="0.8"/><g clip-path="url(#rp-in{k})">'
    ]
    for aff, grid, (c0, c1), width, dash in (
        (A, "image", (ci, cj), 0.8, ' stroke-dasharray="3 2"'),
        (B, "label", (round(lc[0]), round(lc[1])), 1.0, ""),
    ):
        segs = [
            s
            for t in range(-n - 1, n + 2)
            for s in ((c0 + t, c1 - n - 1, c0 + t, c1 + n + 1), (c0 - n - 1, c1 + t, c0 + n + 1, c1 + t))
        ]
        o.append(
            f'<path data-grid="{grid}" d="{_path(view, aff, segs)}" stroke="{S[grid]}" stroke-width="{width}" '
            f'fill="none"{dash}/>'
        )
    p_img, p_lbl = view(centre), view(B.apply(cx * label.width, cy * label.height))
    if math.dist(p_img, p_lbl) > 2:
        o.append(
            f'<line x1="{_f(p_img[0])}" y1="{_f(p_img[1])}" x2="{_f(p_lbl[0])}" y2="{_f(p_lbl[1])}" '
            f'stroke="{S["ink"]}" stroke-width="1.1"/>'
        )
    for p, grid in ((p_img, "image"), (p_lbl, "label")):
        o.append(
            f'<circle cx="{_f(p[0])}" cy="{_f(p[1])}" r="3.2" fill="{S[grid]}" stroke="#FFFFFF" stroke-width="0.8"/>'
        )
    lp = A.inverse().apply(*B.apply(cx * label.width, cy * label.height))
    drift = max(abs(lp[0] - ci), abs(lp[1] - cj))
    o.append(
        f'</g><text x="{gx}" y="{gy + size + 14}" font-size="10.5" fill="{S["ink"]}"><tspan font-weight="700">'
        f"{name}</tspan>  drift {drift:.3f} px</text></g>"
    )
    return "".join(o)


def _metrics(report: dict | None, x: int, y: int) -> str:
    if not report:
        return ""
    m, S = report.get("metrics", {}), STYLE
    rows = []
    if "offset_px" in m:
        rows.append(("origin offset", f"({m['offset_px'][0]:+.3f}, {m['offset_px'][1]:+.3f}) px"))
    if "drift_max_px" in m:
        rows.append(("max corner drift", f"{m['drift_max_px']:.3f} px"))
    if "valid_iou" in m:
        rows.append(("common valid IoU", f"{m['valid_iou']:.3f}"))
    rows.append(("CRS (EPSG)", " / ".join(str(c) for c in m.get("crs", [None, None]))))
    rows.append(("pixel anchor", " / ".join(str(c) for c in m.get("raster_type", [None, None]))))
    o = ['<g data-role="metrics">']
    for k, (key, val) in enumerate(rows):
        o.append(
            f'<text x="{x}" y="{y + 15 * k}" font-size="10.5" fill="{S["muted"]}">{escape(key)}</text>'
            f'<text x="{x + 300}" y="{y + 15 * k}" font-size="10.5" fill="{S["ink"]}" text-anchor="end">{escape(val)}</text>'
        )
    fy = y + 15 * len(rows) + 6
    for f in [f for f in report.get("findings", []) if f["level"] != "INFO"][:3]:
        o.append(
            f'<text x="{x}" y="{fy}" font-size="9.5" fill="{S.get(f["level"], S["ink"])}">'
            f'<tspan font-weight="700">{escape(f["code"])}</tspan> {escape(f["message"][:52])}</text>'
        )
        fy += 13
    return "".join(o) + "</g>"
