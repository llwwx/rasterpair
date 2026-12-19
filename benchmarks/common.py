"""Shared helpers for the dev-side benchmark suite (numpy allowed here, never in src/)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "src"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

RESULTS = ROOT / "benchmarks" / "results"
CACHE = ROOT / "benchmarks" / "_cache"


def save(name: str, obj) -> Path:
    RESULTS.mkdir(parents=True, exist_ok=True)
    p = RESULTS / f"{name}.json"
    p.write_text(json.dumps(obj, indent=1, sort_keys=True), encoding="utf-8")
    return p


def load(name: str):
    return json.loads((RESULTS / f"{name}.json").read_text(encoding="utf-8"))


# ---------------------------------------------------------------- metrics
def miou(pred: np.ndarray, ref: np.ndarray, n_classes: int, valid: np.ndarray | None = None) -> float:
    m = np.ones_like(ref, dtype=bool) if valid is None else valid
    ious = []
    for c in range(n_classes):
        p, r = (pred == c) & m, (ref == c) & m
        u = (p | r).sum()
        if u:
            ious.append((p & r).sum() / u)
    return float(np.mean(ious)) if ious else 1.0


def boundary(lbl: np.ndarray) -> np.ndarray:
    b = np.zeros_like(lbl, dtype=bool)
    b[:, :-1] |= lbl[:, :-1] != lbl[:, 1:]
    b[:, 1:] |= lbl[:, :-1] != lbl[:, 1:]
    b[:-1, :] |= lbl[:-1, :] != lbl[1:, :]
    b[1:, :] |= lbl[:-1, :] != lbl[1:, :]
    return b


def _dilate(b: np.ndarray, r: int) -> np.ndarray:
    if r <= 0:
        return b
    out = b.copy()
    h, w = b.shape
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            sh = np.zeros_like(b)
            ys = slice(max(0, dy), h + min(0, dy))
            yd = slice(max(0, -dy), h + min(0, -dy))
            xs = slice(max(0, dx), w + min(0, dx))
            xd = slice(max(0, -dx), w + min(0, -dx))
            sh[yd, xd] = b[ys, xs]
            out |= sh
    return out


def boundary_f1(pred: np.ndarray, ref: np.ndarray, tol: int = 1) -> float:
    bp, br = boundary(pred), boundary(ref)
    if not bp.any() and not br.any():
        return 1.0
    prec = (bp & _dilate(br, tol)).sum() / max(1, bp.sum())
    rec = (br & _dilate(bp, tol)).sum() / max(1, br.sum())
    return float(2 * prec * rec / (prec + rec)) if prec + rec else 0.0


# ---------------------------------------------------------------- grid algebra (independent of rasterpair)
def compose(g, t):
    """g ∘ t for (a,b,c,d,e,f) affines."""
    a, b, c, d, e, f = g
    A, B, C, D, E, F = t
    return (a * A + b * D, a * B + b * E, a * C + b * F + c, d * A + e * D, d * B + e * E, d * C + e * F + f)


def inverse(t):
    a, b, c, d, e, f = t
    det = a * e - b * d
    ia, ib, id_, ie = e / det, -b / det, -d / det, a / det
    return (ia, ib, -(ia * c + ib * f), id_, ie, -(id_ * c + ie * f))


def true_drift(t, w: int, h: int) -> float:
    """Max Chebyshev corner drift of label-pixel->image-pixel map t (both directions)."""
    ti = inverse(t)
    m = 0.0
    for tt in (t, ti):
        for x, y in ((0, 0), (w, 0), (0, h), (w, h)):
            X = tt[0] * x + tt[1] * y + tt[2]
            Y = tt[3] * x + tt[4] * y + tt[5]
            m = max(m, abs(X - x), abs(Y - y))
    return m
