"""Reproducible publication figures (800 dpi PNG + EPS) from examples/ and benchmarks/results/.

Run after ``python benchmarks/run_all.py``. Palette and fonts are shared with the SVG overlay
(src/rasterpair/svg.py STYLE) and the static page (space/style.css).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.collections import LineCollection  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, to_rgb  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "benchmarks"), str(ROOT)]
import rasterpair as rp  # noqa: E402
from rasterpair.svg import STYLE, edge_segments  # noqa: E402

OUT = ROOT / "figures"
RES = ROOT / "benchmarks" / "results"
DPI = 800
MM = 1 / 25.4
FULL_W = 180 * MM  # double-column width
C_IMG, C_LBL, C_OV = STYLE["image"], STYLE["label"], STYLE["overlap"]
C_WARN, C_FAIL, C_PASS, INK, MUTED, RULE = (
    STYLE["WARN"],
    STYLE["FAIL"],
    STYLE["PASS"],
    STYLE["ink"],
    STYLE["muted"],
    STYLE["rule"],
)
GREY = "#9A9A9A"

mpl.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 7,
        "axes.titlesize": 7.5,
        "axes.labelsize": 7,
        "xtick.labelsize": 6.5,
        "ytick.labelsize": 6.5,
        "legend.fontsize": 6.5,
        "axes.linewidth": 0.6,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "lines.linewidth": 1.0,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": INK,
        "axes.labelcolor": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "text.color": INK,
        "legend.frameon": False,
        "ps.fonttype": 42,
        "pdf.fonttype": 42,
        "savefig.dpi": DPI,
        "axes.titleweight": "regular",
        "axes.titlepad": 4,
        "figure.dpi": 150,
    }
)


def tint(c, k):
    """Opaque mix of colour c with white (EPS has no transparency)."""
    r = np.array(to_rgb(c))
    return tuple(1 - k * (1 - r))


def letter(ax, s, x=-0.16, y=1.04):
    ax.text(x, y, s, transform=ax.transAxes, fontsize=9, fontweight="bold", va="bottom", ha="left")


def save(fig, name):
    OUT.mkdir(exist_ok=True)
    fig.savefig(OUT / f"{name}.png", dpi=DPI, bbox_inches="tight", pad_inches=0.03, facecolor="white")
    fig.savefig(OUT / f"{name}.eps", bbox_inches="tight", pad_inches=0.03, facecolor="white")
    plt.close(fig)


def pair(case):
    d = ROOT / "examples" / case
    img = rp.open_raster(next(p for p in d.iterdir() if "_img." in p.name and p.suffix in (".tif", ".hdr")))
    lbl = rp.open_raster(next(p for p in d.iterdir() if "_label." in p.name and p.suffix in (".tif", ".png")))
    return img, lbl, rp.audit_pair(img, lbl).to_dict()


def segs_xy(aff, segs, ox, oy):
    return [
        [(np.array(aff.apply(i0, j0)) - (ox, oy)), (np.array(aff.apply(i1, j1)) - (ox, oy))] for i0, j0, i1, j1 in segs
    ]


def rgb(r):
    bands = [np.array([list(x) for x in rp.read_band(r, b)], float) for b in range(min(3, r.bands))]
    a = np.stack(bands, -1)
    lo, hi = np.percentile(a, 2), np.percentile(a, 98)
    return np.clip((a - lo) / (hi - lo), 0, 1)


# ------------------------------------------------------------------------------------------- figure 1
def fig_alignment():
    img, lbl, rep = pair("broken/half_pixel_area_point")
    A, B = img.affine, lbl.affine
    ox, oy = A.c, A.f - img.height * abs(A.e)  # map origin at lower-left of the image tile
    im = rgb(img)
    lsegs = segs_xy(B, edge_segments([list(r) for r in rp.read_band(lbl, 0)], "label"), ox, oy)

    fig = plt.figure(figsize=(FULL_W, 118 * MM))
    gs = fig.add_gridspec(
        2, 3, width_ratios=[1.05, 1, 1], hspace=0.55, wspace=0.42, left=0.05, right=0.985, top=0.94, bottom=0.09
    )

    # a — whole 512 x 512 tile, both rasters at their own affine
    ax = fig.add_subplot(gs[0, 0])
    W, H = img.width * A.a, img.height * abs(A.e)
    ax.imshow(im, extent=(0, W, 0, H), interpolation="none", zorder=0)
    ax.add_collection(LineCollection(lsegs, colors=C_LBL, linewidths=0.35, zorder=2))
    zx, zy, zw = 0, H - 6.0, 6.0  # zoom window at the upper-left corner (map units)
    ax.add_patch(plt.Rectangle((zx, zy), zw, zw, fill=False, ec=INK, lw=0.7, zorder=3))
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.set_aspect("equal")
    ax.set_xlabel("Easting − E$_0$ (m)")
    ax.set_ylabel("Northing − N$_0$ (m)")
    ax.set_title("512 × 512 pair, identical tiepoint numbers", loc="left")
    letter(ax, "a", -0.3)

    # b — corner zoom: both pixel lattices in map coordinates (pcolormesh = exact pixel footprints)
    ax = fig.add_subplot(gs[0, 1])
    n = 12
    gray = im[:n, :n].mean(-1)
    xi = A.c - ox + A.a * np.arange(n + 1)
    yi = A.f - oy + A.e * np.arange(n + 1)
    ax.pcolormesh(
        xi, yi, gray, cmap=LinearSegmentedColormap.from_list("g", ["#E8E8E4", "#B9BDB4"]), shading="flat", zorder=0
    )
    xl = B.c - ox + B.a * np.arange(n + 2)
    yl = B.f - oy + B.e * np.arange(n + 2)
    for x in xi:
        ax.plot([x, x], [yi[-1], yi[0]], color=C_IMG, lw=0.45, ls=(0, (3, 2)), zorder=2)
    for y in yi:
        ax.plot([xi[0], xi[-1]], [y, y], color=C_IMG, lw=0.45, ls=(0, (3, 2)), zorder=2)
    for x in xl:
        ax.plot([x, x], [yl[-1], yl[0]], color=C_LBL, lw=0.55, zorder=2)
    for y in yl:
        ax.plot([xl[0], xl[-1]], [y, y], color=C_LBL, lw=0.55, zorder=2)
    ax.plot(A.c - ox, A.f - oy, "o", ms=3.2, color=C_IMG, mec="white", mew=0.5, zorder=4)
    ax.plot(B.c - ox, B.f - oy, "o", ms=3.2, color=C_LBL, mec="white", mew=0.5, zorder=4)
    ax.annotate(
        "",
        xy=(B.c - ox, B.f - oy),
        xytext=(A.c - ox, A.f - oy),
        arrowprops=dict(arrowstyle="-|>", lw=0.7, color=INK, shrinkA=2, shrinkB=2, mutation_scale=5),
        zorder=5,
    )
    ax.text(
        A.c - ox + 0.3,
        A.f - oy - 0.7,
        "offset (−0.5, −0.5) px",
        fontsize=6.5,
        zorder=6,
        bbox=dict(boxstyle="square,pad=0.15", fc="white", ec="none"),
    )
    ax.set_xlim(A.c - ox - 0.6, A.c - ox + 4.2)
    ax.set_ylim(A.f - oy - 4.2, A.f - oy + 0.6)
    ax.set_aspect("equal")
    ax.set_xlabel("Easting − E$_0$ (m)")
    ax.set_title("Upper-left corner, both pixel lattices", loc="left")
    ax.plot([], [], color=C_IMG, lw=0.8, ls=(0, (3, 2)), label="image (PixelIsArea)")
    ax.plot([], [], color=C_LBL, lw=0.8, label="label (PixelIsPoint)")
    ax.legend(
        loc="lower right",
        handlelength=1.8,
        borderaxespad=0.3,
        frameon=True,
        facecolor="white",
        edgecolor="none",
        framealpha=1,
    )
    letter(ax, "b")

    # c — drift field of the resolution micro-mismatch (affine, maximum at a corner)
    ax = fig.add_subplot(gs[0, 2])
    i2, l2, r2 = pair("broken/resolution_drift")
    M = i2.affine.inverse() * l2.affine
    jj, ii = np.mgrid[0:513:4, 0:513:4].astype(float)
    X, Y = M.apply(ii, jj)
    mag = np.maximum(np.abs(X - ii), np.abs(Y - jj))
    cmap = LinearSegmentedColormap.from_list("d", ["#FFFFFF", tint(C_WARN, 0.55), C_FAIL])
    cen = (ii[:-1, :-1] + 2, jj[:-1, :-1] + 2)
    X, Y = M.apply(*cen)
    mag_c = np.maximum(np.abs(X - cen[0]), np.abs(Y - cen[1]))
    pc = ax.pcolormesh(ii[0], jj[:, 0], mag_c, cmap=cmap, shading="flat", vmin=0, edgecolors="face", linewidth=0.1)
    cs = ax.contour(ii[0], jj[:, 0], mag, levels=[0.05, 0.25, 1.0], colors=[INK], linewidths=0.45)
    ax.clabel(cs, fmt=lambda v: f"{v:g} px", fontsize=5.5, inline_spacing=2)
    for (cx, cy), (dx, dy) in zip(((0, 0), (512, 0), (0, 512), (512, 512)), r2["metrics"]["corner_drift_px"]):
        v = max(abs(dx), abs(dy))
        ax.text(
            cx + (-12 if cx else 12),
            cy + (-14 if cy else 14),
            f"{v:.2f}",
            fontsize=6,
            ha="right" if cx else "left",
            va="bottom" if cy else "top",
            color="white" if v > 1.2 else INK,
            fontweight="bold",
        )
    ax.set_xlim(0, 512)
    ax.set_ylim(512, 0)
    ax.set_aspect("equal")
    ax.set_xlabel("column (px)")
    ax.set_ylabel("row (px)")
    ax.set_title("Resolution 10.00 vs 10.04 m", loc="left")
    cb = fig.colorbar(pc, ax=ax, fraction=0.046, pad=0.03)
    cb.set_label("drift (px)")
    cb.outline.set_linewidth(0.5)
    letter(ax, "c", -0.3)

    # d — per-case audit of examples/broken (drift, log scale)
    ax = fig.add_subplot(gs[1, 0])
    cases = [
        ("half_pixel_area_point", "Area/Point mix"),
        ("window_rounding", "window rounding"),
        ("resolution_drift", "resolution 0.4 %"),
        ("north_south_flip", "N–S flip"),
    ]
    vals = [pair(f"broken/{c}")[2]["metrics"]["drift_max_px"] for c, _ in cases]
    origins = [max(map(abs, pair(f"broken/{c}")[2]["metrics"]["offset_px"])) for c, _ in cases]
    y = np.arange(len(cases))[::-1]
    ax.barh(y + 0.18, vals, 0.34, color=C_FAIL, label="max corner drift")
    ax.barh(y - 0.18, np.maximum(origins, 1e-3), 0.34, color=tint(GREY, 0.6), label="origin offset only")
    for t, c in ((0.05, C_WARN), (0.25, C_FAIL)):
        ax.axvline(t, color=c, lw=0.6, ls=(0, (2, 2)))
    ax.set_xscale("log")
    ax.set_xlim(1e-3, 2e3)
    ax.set_yticks(y, [n for _, n in cases])
    ax.set_xlabel("pixels (log)")
    ax.text(0.045, -0.75, "WARN", color=C_WARN, fontsize=5.8, ha="right")
    ax.text(0.28, -0.75, "FAIL", color=C_FAIL, fontsize=5.8, ha="left")
    ax.set_ylim(-0.95, len(cases) - 0.45)
    ax.legend(loc="upper right", handlelength=1.2)
    ax.set_title("Corner drift vs origin-only check", loc="left")
    letter(ax, "d", -0.3)

    # e/f — downstream damage (benchmarks/damage.py)
    dmg = json.loads((RES / "damage.json").read_text())
    ev = dmg["evaluation"]

    def curve(defect, key):
        mags = sorted({r["magnitude"] for r in ev if r["defect"] == defect})
        rows = [[100 * (1 - r[key]) for r in ev if r["defect"] == defect and r["magnitude"] == m] for m in mags]
        return np.array(mags), np.array([np.mean(r) for r in rows]), np.array([np.std(r) for r in rows])

    ax = fig.add_subplot(gs[1, 1])
    for defect, color, lab_, mk in (
        ("shift", INK, "translation", "o"),
        ("scale", C_LBL, "scale", "s"),
        ("rotate", C_IMG, "rotation", "^"),
    ):
        x, m, s = curve(defect, "miou")
        if defect == "shift":
            x, m, s = x[1:], m[1:], s[1:]
        ax.fill_between(x, m - s, m + s, color=tint(color, 0.18), lw=0)
        ax.plot(x, m, marker=mk, ms=2.6, color=color, label=lab_)
    tr = dmg["training"]
    tx = sorted({r["magnitude"] for r in tr if r["defect"] == "shift" and r["magnitude"] > 0})
    base = {r["kind"] + str(r["seed"]): r["miou"] for r in tr if r["defect"] == "shift" and r["magnitude"] == 0}
    ty = [
        np.mean(
            [
                100 * (base[r["kind"] + str(r["seed"])] - r["miou"])
                for r in tr
                if r["defect"] == "shift" and r["magnitude"] == m
            ]
        )
        for m in tx
    ]
    ax.plot(tx, ty, ls="none", marker="D", ms=3, mfc="white", mec=C_OV, mew=0.9, label="trained on shifted labels")
    ax.axvspan(0.05, 0.25, color=tint(C_WARN, 0.18), lw=0, zorder=0)
    ax.axvspan(0.25, 4.5, color=tint(C_FAIL, 0.08), lw=0, zorder=0)
    ax.set_xscale("log")
    ax.set_xlim(0.04, 4.5)
    ax.set_ylim(0, 20)
    ax.set_xlabel("true max corner drift (px)")
    ax.set_ylabel("mIoU loss (points)")
    ax.legend(loc="upper left", handlelength=1.6)
    ax.set_title("Evaluation-ceiling loss, 24 scenes", loc="left")
    letter(ax, "e")

    ax = fig.add_subplot(gs[1, 2])
    for key, color, lab_ in (
        ("miou", INK, "mIoU"),
        ("bf0", C_LBL, "boundary F1 @0 px"),
        ("bf1", C_IMG, "boundary F1 @1 px"),
    ):
        x, m, s = curve("shift", key)
        ax.plot(x[1:], m[1:], marker="o", ms=2.4, color=color, label=lab_)
    ax.set_xscale("log")
    ax.set_xlim(0.04, 2.3)
    ax.set_xlabel("translation (px)")
    ax.set_ylabel("loss (points)")
    ax.legend(loc="upper left", handlelength=1.6)
    ax.set_title("Metric sensitivity to sub-pixel shift", loc="left")
    letter(ax, "f")
    save(fig, "fig1_alignment")


# ------------------------------------------------------------------------------------------- figure 2
def fig_dataset():
    ab = json.loads((RES / "ablation_main.json").read_text())
    truth = json.loads((ROOT / "benchmarks/_cache/corpus/truth.json").read_text())
    fig = plt.figure(figsize=(FULL_W, 62 * MM))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.35, 1, 1], wspace=0.55, left=0.17, right=0.985, top=0.86, bottom=0.2)

    ax = fig.add_subplot(gs[0, 0])
    order = [
        "full M3",
        "-M3b collision/cross-split interception",
        "-M3a stem normalisation",
        "naive _img→_label lookup",
        "replace: fuzzy difflib match",
    ]
    names = [
        "rasterpair M3",
        "− collision / cross-split pass",
        "− stem normalisation",
        "naive _img→_label",
        "fuzzy name match",
    ]
    cols = [
        ("pair_recall", "pairs"),
        ("orphan_image_recall", "orphan img"),
        ("orphan_label_recall", "orphan lbl"),
        ("collision_recall", "collision"),
        ("cross_split_recall", "cross-split"),
    ]
    mat = np.array([[ab["batch"][o][k] for k, _ in cols] for o in order])
    cmap = LinearSegmentedColormap.from_list("r", ["#FFFFFF", tint(C_OV, 0.45), C_OV])
    ax.pcolormesh(
        np.arange(len(cols) + 1) - 0.5,
        np.arange(len(order) + 1) - 0.5,
        mat,
        cmap=cmap,
        vmin=0,
        vmax=1,
        edgecolors="white",
        linewidth=0.8,
    )
    ax.set_ylim(len(order) - 0.5, -0.5)
    for (i, j), v in np.ndenumerate(mat):
        ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=6, color="white" if v > 0.75 else INK)
    for i, o in enumerate(order):
        b = ab["batch"][o]
        ax.text(
            len(cols) + 0.35,
            i,
            f"{b['false_orphans']} / {b['wrong_pairs']}",
            va="center",
            ha="center",
            fontsize=6,
            color=C_FAIL if b["false_orphans"] or b["wrong_pairs"] else INK,
        )
    ax.set_xticks(
        list(range(len(cols))) + [len(cols) + 0.35],
        [c for _, c in cols] + ["false orph. / wrong"],
        rotation=30,
        ha="right",
    )
    ax.set_yticks(range(len(order)), names)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xlim(-0.5, len(cols) + 1.0)
    ax.set_title("Batch pairing recall (160-tile directory)", loc="left", x=-0.02)
    letter(ax, "a", -0.62, 1.04)

    ax = fig.add_subplot(gs[0, 1])
    vals = {}
    for r in truth:
        if r["category"] in ("collar", "healthy_collar", "healthy"):
            rep = rp.audit_pair(rp.open_raster(r["image"]), rp.open_raster(r["label"])).metrics
            vals.setdefault(r["category"], []).append(rep.get("valid_iou", 1.0))
    bins = np.linspace(0.3, 1.0, 29)
    cats = (
        ("collar", C_FAIL, "collar, full label"),
        ("healthy_collar", C_OV, "matched NoData"),
        ("healthy", tint(GREY, 0.6), "no NoData"),
    )
    ax.hist(
        [np.clip(vals[c], 0.3, 1.0) for c, _, _ in cats],
        bins=bins,
        stacked=True,
        color=[c for _, c, _ in cats],
        label=[f"{t} ({len(vals[c])})" for c, _, t in cats],
        rwidth=0.9,
    )
    top = 18
    ax.set_ylim(0, top)
    ax.text(
        0.988,
        top * 1.01,
        f"{len(vals['healthy']) + len(vals['healthy_collar'])}↑",
        fontsize=6,
        ha="center",
        va="bottom",
        clip_on=False,
    )
    for t, c, n in ((0.9, C_WARN, "WARN"), (0.5, C_FAIL, "FAIL")):
        ax.axvline(t, color=c, lw=0.6, ls=(0, (2, 2)))
        ax.text(t - 0.01, top * 0.55, n, color=c, fontsize=5.8, ha="right", rotation=90)
    ax.set_xlabel("common valid-area IoU")
    ax.set_ylabel("pairs")
    ax.legend(
        loc="upper left",
        handlelength=1.0,
        bbox_to_anchor=(0.0, 1.0),
        frameon=True,
        facecolor="white",
        edgecolor="none",
        framealpha=1,
    )
    ax.set_title("NoData collar audit", loc="left")
    letter(ax, "b", -0.3)

    ax = fig.add_subplot(gs[0, 2])
    healthy = [r for r in truth if not r["defect"]]
    defect = [
        r
        for r in truth
        if r["defect"] and r["category"] in ("shift", "scale", "rotate", "rotate_ul", "half_area_point", "flip")
    ]
    xs = np.logspace(-3, 3, 200)
    for grp, color, lab_ in ((healthy, C_OV, "healthy"), (defect, C_FAIL, "defective")):
        d = np.array([r["drift_true"] for r in grp])
        ax.plot(xs, [(d >= x).mean() for x in xs], color=color, label=f"{lab_} ({len(grp)})")
    ax.axvline(0.05, color=C_WARN, lw=0.6, ls=(0, (2, 2)))
    ax.set_xscale("log")
    ax.set_xlabel("true max corner drift (px)")
    ax.set_ylabel("fraction ≥ drift")
    ax.text(30, 0.14, f"defective ({len(defect)})", color=C_FAIL, fontsize=6.5, ha="center")
    ax.text(18, 0.03, f"healthy ({len(healthy)})", color=C_OV, fontsize=6.5, ha="center")
    ax.text(0.06, 0.55, "WARN 0.05 px", color=C_WARN, fontsize=5.8, rotation=90, ha="left", va="center")
    ax.set_title("True drift, healthy vs defective", loc="left")
    letter(ax, "c", -0.3)
    save(fig, "fig2_dataset")


# ------------------------------------------------------------------------------------------- figure 3
VARIANTS = [
    ("pre-upgrade v1 (11 rules)", "pre-upgrade (11 rules)"),
    ("full (M1+M2+M3)", "rasterpair (M1+M2+M3)"),
    ("-M1 anchor semantics", "− M1 anchor semantics"),
    ("-M2b valid-region audit", "− M2 valid-region audit"),
    ("-M2a corner drift -> origin", "− M2 drift → origin only"),
    ("-M2 (origin only, no valid audit)", "− M2 entirely"),
    ("replace: origin+res+flip checks", "≡ origin + res + flip"),
    ("replace: centre-point drift", "≡ centre-point drift"),
    ("raw UL numbers (shape+CRS+origin)", "raw UL numbers"),
    ("shape-only baseline", "shape only"),
]
CATS = [
    ("half_area_point", "Area/Point"),
    ("shift", "shift"),
    ("scale", "scale"),
    ("rotate", "rot. centre"),
    ("rotate_ul", "rot. UL"),
    ("flip", "flip"),
    ("zone", "UTM zone"),
    ("collar", "NoData collar"),
    ("shape", "shape"),
    ("sidecar_conflict", "sidecar"),
    ("healthy", "healthy*"),
    ("healthy_subtol", "sub-tol.*"),
    ("healthy_collar", "coll. ok*"),
]


def fig_ablation():
    ab = json.loads((RES / "ablation_main.json").read_text())["pairs"]
    perf = json.loads((RES / "perf.json").read_text())
    fig = plt.figure(figsize=(FULL_W, 112 * MM))
    gs = fig.add_gridspec(
        2,
        2,
        width_ratios=[1, 1.45],
        height_ratios=[1, 0.8],
        hspace=0.62,
        wspace=0.62,
        left=0.17,
        right=0.985,
        top=0.95,
        bottom=0.08,
    )
    names = [n for _, n in VARIANTS]
    y = np.arange(len(VARIANTS))[::-1]

    ax = fig.add_subplot(gs[0, 0])
    rec = [ab[k]["recall"] for k, _ in VARIANTS]
    fpr = [ab[k]["fpr"] for k, _ in VARIANTS]
    for yy, r, f in zip(y, rec, fpr):
        ax.plot([f, r], [yy, yy], color=RULE, lw=1.2, zorder=1)
    ax.scatter(rec, y, s=14, color=C_OV, zorder=3, label="recall (defects)")
    ax.scatter(fpr, y, s=14, color=C_FAIL, marker="s", zorder=3, label="false-positive rate")
    for yy, r in zip(y, rec):
        ax.text(1.03, yy, f"{r:.3f}", va="center", fontsize=6)
    ax.set_yticks(y, names)
    ax.get_yticklabels()[1].set_fontweight("bold")
    ax.set_xlim(-0.03, 1.18)
    ax.set_ylim(-0.5, len(VARIANTS) - 0.5)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_xlabel("rate (236 pairs, 135 defective)")
    ax.legend(loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=2, handletextpad=0.2, columnspacing=1.0)
    letter(ax, "a", -0.95, 1.08)

    ax = fig.add_subplot(gs[0, 1])
    mat = np.array([[ab[k]["per_category"].get(c, np.nan) for c, _ in CATS] for k, _ in VARIANTS])
    cmap = LinearSegmentedColormap.from_list("h", ["#FFFFFF", tint(C_IMG, 0.45), C_IMG])
    ax.pcolormesh(
        np.arange(len(CATS) + 1) - 0.5,
        np.arange(len(VARIANTS) + 1) - 0.5,
        mat,
        cmap=cmap,
        vmin=0,
        vmax=1,
        edgecolors="white",
        linewidth=0.6,
    )
    ax.set_ylim(len(VARIANTS) - 0.5, -0.5)
    for (i, j), v in np.ndenumerate(mat):
        healthy = CATS[j][1].endswith("*")
        txt = f"{v:.2f}".lstrip("0") if 0 < v < 1 else f"{v:.0f}"
        ax.text(
            j,
            i,
            txt,
            ha="center",
            va="center",
            fontsize=5.6,
            color=(C_FAIL if healthy and v > 0 else "white" if v > 0.7 else INK),
            fontweight="bold" if healthy and v > 0 else None,
        )
    ax.set_xticks(range(len(CATS)), [c for _, c in CATS], rotation=40, ha="right")
    ax.set_yticks(range(len(VARIANTS)), [])
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.axvline(len(CATS) - 3.5, color=INK, lw=0.6)
    ax.set_title("Flag rate per category (* healthy: any flag is a false positive)", loc="left")
    letter(ax, "b", -0.06, 1.08)

    ax = fig.add_subplot(gs[1, 0])
    esc = [ab[k]["damage_escaped_miou_pts"] for k, _ in VARIANTS]
    ax.barh(y, esc, 0.62, color=[C_OV if k == "full (M1+M2+M3)" else tint(INK, 0.55) for k, _ in VARIANTS])
    for yy, e in zip(y, esc):
        ax.text(e + 25, yy, f"{e:.0f}", va="center", fontsize=6)
    ax.set_yticks(y, names)
    ax.get_yticklabels()[1].set_fontweight("bold")
    ax.set_xlim(0, 2900)
    ax.set_xlabel("escaped damage (Σ mIoU points)")
    letter(ax, "c", -0.95, 1.06)

    ax = fig.add_subplot(gs[1, 1])
    rows = perf["rows"]
    keys = [
        ("open classic_201MB", "open 201 MB TIFF"),
        ("open bigtiff_mm_201MB", "open 201 MB BigTIFF (MM)"),
        ("valid_spans collar_2048_raw", "NoData scan, raw"),
        ("valid_spans collar_2048_deflate_pred", "NoData scan, Deflate+pred."),
        ("corpus audit (236 pairs)", "audit 236 pairs"),
    ]
    yy = np.arange(len(keys))[::-1]
    sp = [rows[k]["speedup"] for k, _ in keys]
    mem = [rows[k]["memory_ratio"] for k, _ in keys]
    ax.barh(yy + 0.19, sp, 0.36, color=C_IMG, label="speed-up (×)")
    ax.barh(yy - 0.19, mem, 0.36, color=tint(C_LBL, 0.75), label="peak-memory reduction (×)")
    for a, b, v1, v2 in zip(yy, yy, sp, mem):
        ax.text(v1 * 1.15, a + 0.19, f"{v1:,.0f}", va="center", fontsize=5.8)
        ax.text(v2 * 1.15, b - 0.19, f"{v2:,.0f}", va="center", fontsize=5.8)
    ax.axvline(100, color=MUTED, lw=0.5, ls=(0, (2, 2)))
    ax.axvline(10, color=MUTED, lw=0.5, ls=(0, (1, 2)))
    ax.set_xscale("log")
    ax.set_xlim(1, 2e5)
    ax.set_yticks(yy, [n for _, n in keys])
    ax.set_xlabel("v2 streaming core vs v1 (log)")
    ax.legend(loc="lower right", handlelength=1.0)
    letter(ax, "d", -0.42, 1.06)
    save(fig, "fig3_ablation")


FIGURES = {"fig1": fig_alignment, "fig2": fig_dataset, "fig3": fig_ablation}

if __name__ == "__main__":
    for key in sys.argv[1:] or FIGURES:
        FIGURES[key]()
    for p in sorted(OUT.glob("*")):
        print(p.name, p.stat().st_size)
