"""Ablation of the three core mechanisms on the detection and batch corpora.

M1  pixel-anchor semantics (PixelIsArea vs PixelIsPoint / world-file centre) normalisation
M2  full-domain affine corner drift + directed valid-region intersection
M3  deterministic bipartite stem pairing with collision / cross-split interception

Usage: python benchmarks/ablation.py [--engine v1|current]
"""

from __future__ import annotations

import argparse
import dataclasses
import difflib
import json
import re
import time
from collections import Counter, defaultdict
from pathlib import Path

from common import save
from corpus import BATCH, CORPUS

HEALTHY = {"healthy", "healthy_collar", "healthy_subtol"}


def engine(name: str):
    if name == "v1":
        import legacy_v1 as rp  # frozen pre-refactor reference (benchmarks/legacy_v1)
    else:
        import rasterpair as rp
    return rp


# ------------------------------------------------------------------ pair-level variants
def make_variants(rp):
    """Round-2 variants on the upgraded engine (core rules: SHAPE NOGEO CRS SRC DRIFT VALID)."""
    ALL = tuple(rp.ALL_RULES)
    BASE = tuple(r for r in ALL if r not in ("DRIFT", "VALID"))

    def run(img, lbl, rules=ALL):
        return rp.audit_pair(img, lbl, rules=tuple(r for r in rules if r in ALL))

    def raw(r):  # ignore GTRasterTypeGeoKey / world-file centre semantics
        return dataclasses.replace(r, affine=r.raw_affine)

    def with_check(check, rules):
        """Run core rules, then an equal-cost geometric substitute computed on the same affines."""

        def fn(img, lbl, pre=lambda r: r):
            i2, l2 = pre(img), pre(lbl)
            rep = run(i2, l2, rules)
            if i2.affine is not None and l2.affine is not None and "SHAPE" not in {f.code for f in rep.findings}:
                M = i2.affine.inverse() * l2.affine
                d = check(M, l2)
                if d >= 0.05:
                    rep.add("ALT", "FAIL" if d >= 0.25 else "WARN", f"substitute {d:.3f}")
            return rep

        return fn

    def origin(M, lbl):
        return max(abs(M.c), abs(M.f))

    def centre(M, lbl):
        cx, cy = lbl.width / 2, lbl.height / 2
        x, y = M.apply(cx, cy)
        return max(abs(x - cx), abs(y - cy))

    def decomposed(M, lbl):  # origin + per-axis pixel-size ratio + flip, the usual separate checks
        sx, sy = M.pixel_size
        res = max(abs(sx - 1) * lbl.width, abs(sy - 1) * lbl.height)
        return max(origin(M, lbl), res, 1e9 if M.determinant < 0 else 0.0)

    def pre_upgrade(img, lbl, drop=()):
        """Pre-ablation v1 rule set: core + RTYPE, RES, ORIGIN, FLIP, BBOX (as shipped before pruning)."""
        rep = run(img, lbl, tuple(r for r in ALL if r not in drop))
        if img.affine is None or lbl.affine is None or img.crs != lbl.crs and None not in (img.crs, lbl.crs):
            return rep
        if img.raster_type != lbl.raster_type and "RTYPE" not in drop:
            rep.add("RTYPE", "WARN", "raster type differs")
        A, B = img.affine, lbl.affine
        if "RES" not in drop and any(abs(x - y) > 1e-9 * max(x, y) for x, y in zip(A.pixel_size, B.pixel_size)):
            rep.add("RES", "WARN", "pixel size differs")
        M = A.inverse() * B
        o = origin(M, lbl)
        if o >= 0.05 and "ORIGIN" not in drop:
            rep.add("ORIGIN", "FAIL" if o >= 0.25 else "WARN", "origin offset")
        if M.determinant < 0 and "FLIP" not in drop:
            rep.add("FLIP", "FAIL", "flip")
        fa = [A.apply(x, y) for x, y in ((0, 0), (img.width, 0), (img.width, img.height), (0, img.height))]
        fb = [B.apply(x, y) for x, y in ((0, 0), (lbl.width, 0), (lbl.width, lbl.height), (0, lbl.height))]
        bb = [(min(p[0] for p in f), min(p[1] for p in f), max(p[0] for p in f), max(p[1] for p in f)) for f in (fa, fb)]
        ix = max(0.0, min(bb[0][2], bb[1][2]) - max(bb[0][0], bb[1][0]))
        iy = max(0.0, min(bb[0][3], bb[1][3]) - max(bb[0][1], bb[1][1]))
        ua = sum((b[2] - b[0]) * (b[3] - b[1]) for b in bb) - ix * iy
        if ua > 0 and ix * iy / ua < 0.99 and "BBOX" not in drop:
            rep.add("BBOX", "WARN", "bbox IoU")
        return rep

    no_m2 = BASE
    v = {
        "pre-upgrade v1 (11 rules)": pre_upgrade,
        "full (M1+M2+M3)": lambda i, lb: run(i, lb),
        "-M1 anchor semantics": lambda i, lb: run(raw(i), raw(lb)),
        "-M2 (origin only, no valid audit)": lambda i, lb: with_check(origin, no_m2)(i, lb),
        "-M2a corner drift -> origin": lambda i, lb: with_check(origin, BASE + ("VALID",))(i, lb),
        "-M2b valid-region audit": lambda i, lb: run(i, lb, BASE + ("DRIFT",)),
        "shape-only baseline": lambda i, lb: run(i, lb, ("SHAPE",)),
        "raw UL numbers (shape+CRS+origin)": lambda i, lb: with_check(origin, ("SHAPE", "CRS"))(i, lb, raw),
        "replace: centre-point drift": lambda i, lb: with_check(centre, BASE + ("VALID",))(i, lb),
        "replace: origin+res+flip checks": lambda i, lb: with_check(decomposed, BASE + ("VALID",))(i, lb),
    }
    for rule in ("RTYPE", "RES", "ORIGIN", "FLIP", "BBOX", "SRC", "CRS", "VALID", "DRIFT"):
        v[f"pre-upgrade -{rule}"] = (lambda rr: (lambda i, lb: pre_upgrade(i, lb, (rr,))))(rule)
    for rule in ("SRC", "CRS", "VALID", "DRIFT"):
        v[f"full -{rule}"] = (lambda rr: (lambda i, lb: run(i, lb, tuple(r for r in ALL if r != rr))))(rule)
    return v


def evaluate_pairs(rp, variants):
    truth = json.loads((CORPUS / "truth.json").read_text(encoding="utf-8"))
    opened = [(rec, rp.open_raster(rec["image"]), rp.open_raster(rec["label"])) for rec in truth]
    out = {}
    for name, fn in variants.items():
        t0 = time.perf_counter()
        per_cat = defaultdict(lambda: [0, 0])
        tp = fp = fn_ = tn = 0
        dmg_all = dmg_hit = 0.0
        fp_codes = Counter()
        detected_ids = []
        for rec, img, lbl in opened:
            rep = fn(img, lbl)
            flagged = rep.verdict != "PASS"
            per_cat[rec["category"]][0] += flagged
            per_cat[rec["category"]][1] += 1
            if rec["defect"]:
                tp += flagged
                fn_ += not flagged
                if rec["damage_miou"] is not None:
                    dmg_all += rec["damage_miou"]
                    dmg_hit += rec["damage_miou"] if flagged else 0.0
            else:
                fp += flagged
                tn += not flagged
                if flagged:
                    fp_codes.update({f.code for f in rep.findings if f.level in ("WARN", "FAIL")})
            if flagged:
                detected_ids.append(rec["id"])
        out[name] = {
            "recall": tp / max(1, tp + fn_),
            "fpr": fp / max(1, fp + tn),
            "precision": tp / max(1, tp + fp),
            "tp": tp, "fp": fp, "fn": fn_, "tn": tn,
            "damage_intercepted": dmg_hit / dmg_all if dmg_all else 0.0,
            "damage_escaped_miou_pts": 100 * (dmg_all - dmg_hit),
            "per_category": {k: v[0] / v[1] for k, v in sorted(per_cat.items())},
            "fp_codes": dict(fp_codes),
            "seconds": time.perf_counter() - t0,
            "detected": detected_ids,
        }
    return out


def unique_contribution(rp, pair_results):
    """Detections lost when one rule is removed (leave-one-rule-out), for both rule sets."""
    truth = {r["id"]: r for r in json.loads((CORPUS / "truth.json").read_text(encoding="utf-8"))}
    out = {}
    for ref, prefix in (("pre-upgrade v1 (11 rules)", "pre-upgrade -"), ("full (M1+M2+M3)", "full -")):
        base = set(pair_results[ref]["detected"])
        rows = {}
        for name, res in pair_results.items():
            if name.startswith(prefix):
                lost = base - set(res["detected"])
                rows[name[len(prefix):]] = {"unique_tp": sum(truth[i]["defect"] for i in lost),
                                            "unique_fp": sum(not truth[i]["defect"] for i in lost)}
        out["pre_upgrade" if ref.startswith("pre") else "upgraded"] = rows
    return out


# ------------------------------------------------------------------ batch-level variants
_K = re.compile(r"(\d{4})")


def _k(p) -> int:
    return int(_K.search(Path(p).name).group(1))


def batch_full(rp, iroot, lroot):
    ims, lbs = rp.scan(iroot), rp.scan(lroot)
    res = rp.pair_files(ims, lbs, iroot, lroot)
    rs = [rp.open_raster(p) for p in ims]
    dup = rp.geometric_duplicates(rs, [rp.split_of(Path(p).relative_to(iroot)) for p in ims])
    cross = {int(_K.search(c["stem"]).group(1)) for c in res.cross_split} | {_k(f) for c in dup for f in c["files"]}
    return {
        "pairs": [(_k(a), _k(b)) for a, b in res.pairs],
        "orphan_images": [_k(p) for p in res.orphan_images],
        "orphan_labels": [_k(p) for p in res.orphan_labels],
        "collisions": [int(_K.search(c["stem"]).group(1)) for c in res.collisions],
        "cross_split": sorted(cross),
    }


def _pairing_dict(ims, lbs, iroot, lroot, key, keep_collisions=True):
    gi, gl = defaultdict(list), defaultdict(list)
    for p in ims:
        gi[(p.relative_to(iroot).parent.as_posix(), key(p.name))].append(p)
    for p in lbs:
        gl[(p.relative_to(lroot).parent.as_posix(), key(p.name))].append(p)
    out = {"pairs": [], "orphan_images": [], "orphan_labels": [], "collisions": [], "cross_split": []}
    for k in sorted(set(gi) | set(gl)):
        a, b = sorted(gi.get(k, [])), sorted(gl.get(k, []))
        if keep_collisions and (len(a) > 1 or len(b) > 1):
            out["collisions"].append(_k(a[0] if a else b[0]))
        elif a and b:
            out["pairs"].append((_k(a[-1]), _k(b[-1])))  # last write wins
        elif a:
            out["orphan_images"].append(_k(a[0]))
        else:
            out["orphan_labels"].append(_k(b[0]))
    return out


def batch_no_normalisation(rp, iroot, lroot):
    """-M3a: role suffix stripped, but no case/separator/token normalisation."""
    key = lambda n: re.sub(r"_(img|label)$", "", Path(n).stem)  # noqa: E731
    return _pairing_dict(rp.scan(iroot), rp.scan(lroot), iroot, lroot, key)


def batch_no_collision(rp, iroot, lroot):
    """-M3b: full normalisation, but a plain dict (last write wins, no collision / cross-split pass)."""
    return _pairing_dict(rp.scan(iroot), rp.scan(lroot), iroot, lroot, rp.normalize_stem, keep_collisions=False)


def batch_naive(rp, iroot, lroot):
    """Typical training-script pairing: label path = image path with _img -> _label."""
    out = {"pairs": [], "orphan_images": [], "orphan_labels": [], "collisions": [], "cross_split": []}
    for p in rp.scan(iroot):
        rel = p.relative_to(iroot)
        cand = lroot / rel.parent / rel.name.replace("_img", "_label")
        if cand.exists():
            out["pairs"].append((_k(p), _k(cand)))
        else:
            out["orphan_images"].append(_k(p))
    return out


def batch_fuzzy(rp, iroot, lroot):
    """difflib closest-name matching per split (silently resolves collisions)."""
    out = {"pairs": [], "orphan_images": [], "orphan_labels": [], "collisions": [], "cross_split": []}
    labels = defaultdict(list)
    for p in rp.scan(lroot):
        labels[p.relative_to(lroot).parent.as_posix()].append(p)
    used = set()
    for p in rp.scan(iroot):
        split = p.relative_to(iroot).parent.as_posix()
        names = [q.stem.lower() for q in labels[split]]
        m = difflib.get_close_matches(p.stem.lower(), names, n=1, cutoff=0.6)
        if m:
            q = labels[split][names.index(m[0])]
            out["pairs"].append((_k(p), _k(q)))
            used.add(q)
        else:
            out["orphan_images"].append(_k(p))
    out["orphan_labels"] = [_k(q) for s in labels.values() for q in s if q not in used]
    return out


def evaluate_batch(rp):
    truth = json.loads((BATCH / "truth.json").read_text(encoding="utf-8"))
    iroot, lroot = BATCH / "images", BATCH / "labels"
    variants = {
        "full M3": batch_full,
        "-M3a stem normalisation": batch_no_normalisation,
        "-M3b collision/cross-split interception": batch_no_collision,
        "naive _img→_label lookup": batch_naive,
        "replace: fuzzy difflib match": batch_fuzzy,
    }
    true_pairs = set(truth["pairs"])
    out = {}
    for name, fn in variants.items():
        t0 = time.perf_counter()
        r = fn(rp, iroot, lroot)
        good = [a for a, b in r["pairs"] if a == b and a in true_pairs]
        wrong = [a for a, b in r["pairs"] if a != b or a not in true_pairs]

        def rec(key, r=r):
            t = set(truth[key])
            return len(t & set(r[key])) / len(t) if t else 1.0

        false_orphans = len((set(r["orphan_images"]) | set(r["orphan_labels"])) & true_pairs)
        out[name] = {
            "pair_recall": len(set(good)) / len(true_pairs),
            "wrong_pairs": len(wrong),
            "orphan_image_recall": rec("orphan_images"),
            "orphan_label_recall": rec("orphan_labels"),
            "collision_recall": rec("collisions"),
            "cross_split_recall": rec("cross_split"),
            "false_orphans": false_orphans,
            "seconds": time.perf_counter() - t0,
        }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", default="current")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    rp = engine(a.engine)
    pr = evaluate_pairs(rp, make_variants(rp))
    uc = unique_contribution(rp, pr)
    br = evaluate_batch(rp)
    tag = a.tag or a.engine
    save(f"ablation_{tag}", {"pairs": pr, "unique": uc, "batch": br})
    print(f"{'variant':44s} recall   FPR   prec  dmg-int  escaped(mIoU-pt)")
    for k, v in pr.items():
        print(f"{k:44s} {v['recall']:.3f}  {v['fpr']:.3f}  {v['precision']:.3f}  {v['damage_intercepted']:.3f}  {v['damage_escaped_miou_pts']:8.1f}  fp:{v['fp_codes']}")
    print("\nunique contribution per rule:", json.dumps(uc))
    print()
    for k, v in br.items():
        print(f"{k:32s}", {kk: round(vv, 3) for kk, vv in v.items()})


if __name__ == "__main__":
    main()
