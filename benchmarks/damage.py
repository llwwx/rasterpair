"""Downstream damage of silent misalignment: evaluation-ceiling and training-side drops.

Evaluation: a perfect predictor on the image grid is scored against the label array as stored
(misaligned grid, read by array index). Training: a 5x5-patch softmax classifier trained on the
misaligned labels is scored on held-out scenes with correct labels.
"""

from __future__ import annotations

import math
import time

import numpy as np
from common import boundary_f1, compose, miou, save, true_drift

from tools.scenes import make_scene, rasterize, render_image

N = 512
KINDS = {"building": 0.5, "road": 0.5, "farmland": 10.0, "change": 2.0}
SHIFTS = [0.0, 0.05, 0.1, 0.15, 0.25, 0.35, 0.5, 0.75, 1.0, 1.5, 2.0]


def defects():
    for d in SHIFTS:
        yield "shift", d, (1.0, 0.0, d, 0.0, 1.0, d)
    for drift in (0.25, 0.5, 1.0, 2.0, 4.0):
        s = 1.0 + drift / N
        yield "scale", drift, (s, 0.0, 0.0, 0.0, s, 0.0)
    for drift in (0.25, 0.5, 1.0, 2.0, 4.0):
        th = drift / (N / 2 * math.sqrt(2))  # small-angle rotation about the tile centre
        c, s = math.cos(th), math.sin(th)
        cx = cy = N / 2
        yield "rotate", drift, (c, -s, cx - c * cx + s * cy, s, c, cy - s * cx - c * cy)
    yield "flip", float(N), (1.0, 0.0, 0.0, 0.0, -1.0, float(N))


def scene_grid(kind, seed):
    gsd = KINDS[kind]
    sc = make_scene(kind, seed=seed, size_m=N * gsd)
    return sc, sc.grid(N)


def evaluation_damage(seeds=range(6)):
    rows = []
    for kind in KINDS:
        for seed in seeds:
            sc, gi = scene_grid(kind, seed)
            ref_true = rasterize(sc, gi, N, N)
            for dtype, mag, t in defects():
                gl = compose(gi, t)
                stored = rasterize(sc, gl, N, N)
                rows.append(
                    {
                        "kind": kind,
                        "seed": seed,
                        "defect": dtype,
                        "magnitude": mag,
                        "drift_true": true_drift(t, N, N),
                        "miou": miou(ref_true, stored, sc.n_classes),
                        "bf1": boundary_f1(ref_true, stored, tol=1),
                        "bf0": boundary_f1(ref_true, stored, tol=0),
                    }
                )
    return rows


# ---------------------------------------------------------------- training-side
def patches(img: np.ndarray, r: int = 2) -> np.ndarray:
    h, w, b = img.shape
    pad = np.pad(img.astype(np.float32) / 255.0, ((r, r), (r, r), (0, 0)), mode="edge")
    feats = [pad[dy : dy + h, dx : dx + w] for dy in range(2 * r + 1) for dx in range(2 * r + 1)]
    return np.concatenate(feats, axis=2).reshape(h * w, -1)


def train_softmax(X, y, k, steps=250, lr=0.05, seed=0):
    rng = np.random.default_rng(seed)
    mu, sd = X.mean(0), X.std(0) + 1e-6
    Xn = np.hstack([(X - mu) / sd, np.ones((len(X), 1), np.float32)])
    W = rng.normal(0, 0.01, (Xn.shape[1], k)).astype(np.float32)
    m = np.zeros_like(W)
    v = np.zeros_like(W)
    Y = np.eye(k, dtype=np.float32)[y]
    for t in range(1, steps + 1):
        z = Xn @ W
        z -= z.max(1, keepdims=True)
        p = np.exp(z)
        p /= p.sum(1, keepdims=True)
        g = Xn.T @ (p - Y) / len(Xn) + 1e-4 * W
        m = 0.9 * m + 0.1 * g
        v = 0.999 * v + 0.001 * g * g
        W -= lr * (m / (1 - 0.9**t)) / (np.sqrt(v / (1 - 0.999**t)) + 1e-8)
    return lambda Xq: np.argmax(np.hstack([(Xq - mu) / sd, np.ones((len(Xq), 1), np.float32)]) @ W, axis=1)


def features(kind, sc, grid, seed):
    img = render_image(sc, grid, N, N, seed=seed)
    if kind == "change":
        img = np.concatenate(
            [render_image(sc, grid, N, N, seed=seed + 7, t2=False), render_image(sc, grid, N, N, seed=seed, t2=True)],
            axis=2,
        )
    return patches(img)


def training_damage(seeds=range(3), mags=(0.0, 0.25, 0.5, 1.0, 2.0)):
    rows = []
    for kind in KINDS:
        for seed in seeds:
            sc_tr, gi = scene_grid(kind, seed)
            sc_te, gte = scene_grid(kind, 1000 + seed)
            Xtr = features(kind, sc_tr, gi, seed)
            Xte = features(kind, sc_te, gte, 1000 + seed)
            yte = rasterize(sc_te, gte, N, N)
            rng = np.random.default_rng(seed)
            idx = rng.choice(N * N, 40000, replace=False)
            cases = [("shift", d, (1.0, 0.0, d, 0.0, 1.0, d)) for d in mags] + [
                ("flip", float(N), (1.0, 0.0, 0.0, 0.0, -1.0, float(N)))
            ]
            for dtype, mag, t in cases:
                ytr = rasterize(sc_tr, compose(gi, t), N, N).reshape(-1)
                clf = train_softmax(Xtr[idx], ytr[idx], sc_tr.n_classes, seed=seed)
                pred = clf(Xte).reshape(N, N).astype(np.uint8)
                rows.append(
                    {
                        "kind": kind,
                        "seed": seed,
                        "defect": dtype,
                        "magnitude": mag,
                        "miou": miou(pred, yte, sc_te.n_classes),
                        "bf1": boundary_f1(pred, yte, 1),
                    }
                )
    return rows


def main():
    t0 = time.time()
    ev = evaluation_damage()
    print(f"evaluation damage: {len(ev)} rows in {time.time() - t0:.1f}s")
    t1 = time.time()
    tr = training_damage()
    print(f"training damage: {len(tr)} rows in {time.time() - t1:.1f}s")
    save("damage", {"evaluation": ev, "training": tr, "N": N})
    # quick console summary
    import collections

    agg = collections.defaultdict(list)
    for r in ev:
        agg[(r["defect"], r["magnitude"])].append((r["miou"], r["bf1"]))
    for k in sorted(agg):
        a = np.array(agg[k])
        print(f"{k[0]:7s} {k[1]:7.2f}  mIoU {100 * a[:, 0].mean():6.2f}  BF@1 {100 * a[:, 1].mean():6.2f}")
    agg = collections.defaultdict(list)
    for r in tr:
        agg[(r["kind"], r["defect"], r["magnitude"])].append((r["miou"], r["bf1"]))
    for k in sorted(agg):
        a = np.array(agg[k])
        print(
            f"train {k[0]:9s} {k[1]:6s} {k[2]:6.2f}  mIoU {100 * a[:, 0].mean():6.2f}  BF@1 {100 * a[:, 1].mean():6.2f}"
        )


if __name__ == "__main__":
    main()
