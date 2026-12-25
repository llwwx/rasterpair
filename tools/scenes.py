"""Vector remote-sensing scenes rendered exactly onto arbitrary affine grids (dev-side, numpy + PIL).

A scene lives in physical (map) coordinates. ``rasterize`` maps every polygon into a grid's pixel
space through the inverse affine and fills it at ``ss``x supersampling, so labels for any grid
(shifted, rescaled, flipped) are produced from the same geometry without resampling a raster.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from PIL import Image, ImageDraw

Affine6 = tuple[float, float, float, float, float, float]


def inv(a: Affine6) -> Affine6:
    A, B, C, D, E, F = a
    det = A * E - B * D
    ia, ib, id_, ie = E / det, -B / det, -D / det, A / det
    return (ia, ib, -(ia * C + ib * F), id_, ie, -(id_ * C + ie * F))


def apply(a: Affine6, x, y):
    return a[0] * x + a[1] * y + a[2], a[3] * x + a[4] * y + a[5]


@dataclass
class Scene:
    kind: str
    origin: tuple[float, float]
    size_m: float
    polys: list[tuple[int, list[tuple[float, float]]]] = field(default_factory=list)  # (class, ring)
    n_classes: int = 2
    seed: int = 0

    def grid(self, n: int = 512) -> Affine6:
        px = self.size_m / n
        return (px, 0.0, self.origin[0], 0.0, -px, self.origin[1])


def _rect(cx, cy, w, h, ang):
    c, s = math.cos(ang), math.sin(ang)
    pts = [(-w / 2, -h / 2), (w / 2, -h / 2), (w / 2, h / 2), (-w / 2, h / 2)]
    return [(cx + x * c - y * s, cy + x * s + y * c) for x, y in pts]


def _buffer_polyline(pts, width):
    """Quads along each segment (union rendered by overlapping fill)."""
    out = []
    for (x0, y0), (x1, y1) in zip(pts[:-1], pts[1:]):
        dx, dy = x1 - x0, y1 - y0
        L = math.hypot(dx, dy) or 1.0
        nx, ny = -dy / L * width / 2, dx / L * width / 2
        ex, ey = dx / L * width / 2, dy / L * width / 2
        out.append(
            [
                (x0 - ex + nx, y0 - ey + ny),
                (x1 + ex + nx, y1 + ey + ny),
                (x1 + ex - nx, y1 + ey - ny),
                (x0 - ex - nx, y0 - ey - ny),
            ]
        )
    return out


def make_scene(kind: str, seed: int = 0, origin=(500000.0, 4000000.0), size_m: float = 512.0) -> Scene:
    rng = np.random.default_rng(seed)
    x0, ytop = origin
    sc = Scene(kind=kind, origin=origin, size_m=size_m, seed=seed)

    def rnd_xy(margin=0.05):
        return (x0 + size_m * rng.uniform(margin, 1 - margin), ytop - size_m * rng.uniform(margin, 1 - margin))

    u = size_m / 512.0
    if kind == "building":
        for _ in range(int(rng.integers(28, 44))):
            cx, cy = rnd_xy()
            w, h = rng.uniform(8, 34) * u, rng.uniform(8, 30) * u
            ang = rng.choice([0.0, rng.uniform(-0.6, 0.6)])
            sc.polys.append((1, _rect(cx, cy, w, h, ang)))
            if rng.random() < 0.3:  # L-shape wing
                sc.polys.append(
                    (1, _rect(cx + w * 0.4 * math.cos(ang), cy + w * 0.4 * math.sin(ang), w * 0.5, h * 1.6, ang))
                )
    elif kind == "road":
        for _ in range(int(rng.integers(5, 9))):
            pts = [rnd_xy(0.0)]
            ang = rng.uniform(0, 2 * math.pi)
            for _ in range(6):
                ang += rng.uniform(-0.5, 0.5)
                step = rng.uniform(60, 140) * u
                pts.append((pts[-1][0] + step * math.cos(ang), pts[-1][1] + step * math.sin(ang)))
            for q in _buffer_polyline(pts, rng.uniform(5, 11) * u):
                sc.polys.append((1, q))
    elif kind == "farmland":
        sc.n_classes = 5
        n = 7
        jit = size_m / n * 0.22
        pts = {}
        for i in range(n + 1):
            for j in range(n + 1):
                e = (i in (0, n)) or (j in (0, n))
                pts[(i, j)] = (
                    x0 + size_m * i / n + (0 if e else rng.uniform(-jit, jit)),
                    ytop - size_m * j / n + (0 if e else rng.uniform(-jit, jit)),
                )
        for i in range(n):
            for j in range(n):
                ring = [pts[(i, j)], pts[(i + 1, j)], pts[(i + 1, j + 1)], pts[(i, j + 1)]]
                cls = int(rng.integers(1, 5))
                # field margin: shrink parcel towards its centroid so boundaries exist between same classes
                cx = sum(p[0] for p in ring) / 4
                cy = sum(p[1] for p in ring) / 4
                ring = [(cx + (p[0] - cx) * 0.93, cy + (p[1] - cy) * 0.93) for p in ring]
                sc.polys.append((cls, ring))
    elif kind == "change":
        for _ in range(int(rng.integers(10, 18))):
            cx, cy = rnd_xy()
            r = rng.uniform(8, 26) * u
            k = int(rng.integers(5, 9))
            ring = [
                (
                    cx + r * rng.uniform(0.6, 1.0) * math.cos(2 * math.pi * t / k),
                    cy + r * rng.uniform(0.6, 1.0) * math.sin(2 * math.pi * t / k),
                )
                for t in range(k)
            ]
            sc.polys.append((1, ring))
    else:
        raise ValueError(kind)
    return sc


def rasterize(scene: Scene, grid: Affine6, w: int, h: int, ss: int = 4, coverage: bool = False) -> np.ndarray:
    """Class map (or per-class coverage when ``coverage``) of the scene on a grid."""
    gi = inv(grid)
    canvases = {}
    for cls, ring in scene.polys:
        if cls not in canvases:
            canvases[cls] = Image.new("L", (w * ss, h * ss), 0)
        pts = [apply(gi, x, y) for x, y in ring]
        ImageDraw.Draw(canvases[cls]).polygon([(px * ss, py * ss) for px, py in pts], fill=255)
    cov = np.zeros((scene.n_classes, h, w), dtype=np.float32)
    for cls, im in canvases.items():
        a = (np.asarray(im, dtype=np.float32) / 255.0).reshape(h, ss, w, ss).mean(axis=(1, 3))
        cov[cls] = np.maximum(cov[cls], a)
    cov[0] = np.clip(1.0 - cov[1:].sum(axis=0), 0, 1)
    if coverage:
        return cov
    return cov.argmax(axis=0).astype(np.uint8)


_PALETTE = {
    "building": [(96, 112, 88), (186, 172, 160)],
    "road": [(92, 118, 84), (150, 150, 146)],
    "farmland": [(120, 110, 90), (98, 140, 70), (170, 160, 92), (130, 160, 110), (80, 112, 60)],
    "change": [(104, 120, 92), (176, 150, 120)],
}


def render_image(
    scene: Scene, grid: Affine6, w: int, h: int, seed: int = 0, ss: int = 4, t2: bool = False
) -> np.ndarray:
    """RGB uint8 image integrated over pixel footprints (area-coverage mixing + physical texture)."""
    cov = rasterize(scene, grid, w, h, ss=ss, coverage=True)
    pal = np.array(_PALETTE[scene.kind], dtype=np.float32)
    if scene.kind == "change" and not t2:
        cov = np.stack([cov.sum(axis=0), np.zeros_like(cov[0])])
    rgb = np.einsum("chw,cb->hwb", cov[: len(pal)], pal[: cov.shape[0]])
    # physical texture: smooth field evaluated at pixel centres in map coordinates
    jj, ii = np.mgrid[0:h, 0:w].astype(np.float64) + 0.5
    X, Y = apply(grid, ii, jj)
    X = (X - scene.origin[0]) / scene.size_m
    Y = (Y - scene.origin[1]) / scene.size_m
    tex = 6 * np.sin(2 * math.pi * (3.1 * X + 1.7 * Y)) + 4 * np.cos(2 * math.pi * (7.3 * Y - 2.2 * X))
    rng = np.random.default_rng(seed)
    noise = rng.normal(0, 1.5, size=(h, w))
    rgb = rgb + (tex + noise)[:, :, None]
    return np.clip(np.round(rgb), 1, 255).astype(np.uint8)
