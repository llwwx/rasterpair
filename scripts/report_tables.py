"""Render result tables from benchmarks/results/*.json into the docs between <!-- table:NAME --> markers.

python scripts/report_tables.py          # rewrite docs in place
python scripts/report_tables.py --check  # exit 1 if any doc table is stale (used by tests)
"""

from __future__ import annotations

import json
import re
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "benchmarks" / "results"
DOCS = [
    ROOT / "README.md",
    ROOT / "README.zh-CN.md",
    ROOT / "docs" / "ablation.md",
    ROOT / "docs" / "technical_report.md",
]


def _load(name):
    return json.loads((RES / f"{name}.json").read_text(encoding="utf-8"))


def _md(header, rows):
    out = [
        "| " + " | ".join(header) + " |",
        "|" + "|".join("---" if k == 0 else "---:" for k in range(len(header))) + "|",
    ]
    return "\n".join(out + ["| " + " | ".join(str(c) for c in r) + " |" for r in rows])


PAIR_ROWS = [
    ("pre-upgrade v1 (11 rules)", "pre-upgrade v1 (11 rules)"),
    ("full (M1+M2+M3)", "**rasterpair (M1+M2+M3)**"),
    ("-M1 anchor semantics", "− M1 anchor semantics"),
    ("-M2b valid-region audit", "− M2 valid-region audit"),
    ("-M2a corner drift -> origin", "− M2 corner drift → origin only"),
    ("-M2 (origin only, no valid audit)", "− M2 entirely"),
    ("replace: origin+res+flip checks", "replace: origin + res + flip (equal cost)"),
    ("replace: centre-point drift", "replace: centre-point drift (equal cost)"),
    ("raw UL numbers (shape+CRS+origin)", "raw upper-left numbers, no anchor key"),
    ("shape-only baseline", "array shape only"),
]


def t_ablation():
    p = _load("ablation_main")["pairs"]
    return _md(
        ["variant", "recall", "FPR", "precision", "damage intercepted", "escaped Σ mIoU-pt"],
        [
            [
                n,
                f"{p[k]['recall']:.3f}",
                f"{p[k]['fpr']:.3f}",
                f"{p[k]['precision']:.3f}",
                f"{p[k]['damage_intercepted']:.3f}",
                f"{p[k]['damage_escaped_miou_pts']:.1f}",
            ]
            for k, n in PAIR_ROWS
        ],
    )


def t_rules():
    u = _load("ablation_main")["unique"]
    rows = [[r, "pre-upgrade", v["unique_tp"], v["unique_fp"]] for r, v in u["pre_upgrade"].items()]
    rows += [[r, "upgraded", v["unique_tp"], v["unique_fp"]] for r, v in u["upgraded"].items()]
    return _md(["rule removed", "rule set", "detections lost (TP)", "false alarms removed (FP)"], rows)


def t_batch():
    b = _load("ablation_main")["batch"]
    names = {
        "full M3": "**rasterpair M3**",
        "-M3a stem normalisation": "− stem normalisation",
        "-M3b collision/cross-split interception": "− collision / cross-split pass",
        "naive _img→_label lookup": "naive `_img`→`_label` lookup",
        "replace: fuzzy difflib match": "replace: fuzzy name match",
    }
    return _md(
        [
            "variant",
            "pair recall",
            "orphan img",
            "orphan lbl",
            "collision",
            "cross-split",
            "false orphans",
            "wrong pairs",
        ],
        [
            [
                n,
                f"{b[k]['pair_recall']:.3f}",
                f"{b[k]['orphan_image_recall']:.2f}",
                f"{b[k]['orphan_label_recall']:.2f}",
                f"{b[k]['collision_recall']:.2f}",
                f"{b[k]['cross_split_recall']:.2f}",
                b[k]["false_orphans"],
                b[k]["wrong_pairs"],
            ]
            for k, n in names.items()
        ],
    )


def t_damage():
    d = _load("damage")
    ev = defaultdict(list)
    for r in d["evaluation"]:
        if r["defect"] == "shift":
            ev[r["magnitude"]].append(r)
    tr = defaultdict(list)
    base = {(r["kind"], r["seed"]): r["miou"] for r in d["training"] if r["defect"] == "shift" and r["magnitude"] == 0}
    for r in d["training"]:
        if r["defect"] == "shift":
            tr[r["magnitude"]].append(100 * (base[(r["kind"], r["seed"])] - r["miou"]))
    rows = []
    for m in sorted(ev):
        if m == 0:
            continue
        e = ev[m]
        mean = lambda k, e=e: 100 * (1 - sum(r[k] for r in e) / len(e))  # noqa: E731
        rows.append(
            [
                f"{m:g}",
                f"{mean('miou'):.2f}",
                f"{sum(tr[m]) / len(tr[m]):.2f}" if tr.get(m) else "–",
                f"{mean('bf0'):.2f}",
                f"{mean('bf1'):.2f}",
            ]
        )
    return _md(["translation (px)", "mIoU loss, eval ceiling", "mIoU loss, trained", "BF@0 loss", "BF@1 loss"], rows)


def t_perf():
    p = _load("perf")
    names = {
        "open classic_201MB": "open 201 MB Classic TIFF",
        "open bigtiff_mm_201MB": "open 201 MB BigTIFF (MM, tiled)",
        "valid_spans collar_2048_raw": "NoData scan 2048² RGB, raw",
        "valid_spans collar_2048_deflate_pred": "NoData scan 2048² RGB, Deflate + predictor",
        "corpus audit (236 pairs)": "audit 236-pair corpus",
    }
    rows = [
        [
            n,
            f"{p['rows'][k]['v1_s'] * 1e3:.1f}",
            f"{p['rows'][k]['v2_s'] * 1e3:.2f}",
            f"{p['rows'][k]['speedup']:,.0f}×",
            f"{p['rows'][k]['v1_peak_B'] / 2**20:.1f}",
            f"{p['rows'][k]['v2_peak_B'] / 2**20:.3f}",
            f"{p['rows'][k]['memory_ratio']:,.0f}×",
        ]
        for k, n in names.items()
    ]
    rows.append(
        [
            "source lines (non-blank, non-comment)",
            p["sloc"]["v1"],
            p["sloc"]["v2"],
            f"−{100 * p['sloc']['reduction']:.0f} %",
            "",
            "",
            "",
        ]
    )
    return _md(["workload", "v1 ms", "v2 ms", "speed-up", "v1 peak MiB", "v2 peak MiB", "memory ÷"], rows)


def t_headline():
    p = _load("ablation_main")["pairs"]
    f, pre = p["full (M1+M2+M3)"], p["pre-upgrade v1 (11 rules)"]
    perf = _load("perf")["rows"]
    return _md(
        ["measure", "value"],
        [
            ["defect recall / false-positive rate (236 pairs)", f"{f['recall']:.3f} / {f['fpr']:.3f}"],
            ["false-positive rate before ablation-driven pruning", f"{pre['fpr']:.3f}"],
            ["recall of array-shape check alone", f"{p['shape-only baseline']['recall']:.3f}"],
            ["batch pairing: pairs / collisions / cross-split recall", "1.00 / 1.00 / 1.00"],
            [
                "open a 201 MB TIFF: bytes read, speed-up",
                f"{_load('perf')['rows']['open classic_201MB']['v2_bytes_read']} B, "
                f"{perf['open classic_201MB']['speedup']:,.0f}×",
            ],
        ],
    )


TABLES = {
    "ablation": t_ablation,
    "rules": t_rules,
    "batch": t_batch,
    "damage": t_damage,
    "perf": t_perf,
    "headline": t_headline,
}
MARK = re.compile(r"(<!-- table:(\w+) -->\n)(.*?)(\n<!-- /table:\2 -->)", re.S)


def render(text: str) -> str:
    return MARK.sub(lambda m: m.group(1) + TABLES[m.group(2)]() + m.group(4), text)


def main() -> int:
    stale = []
    for doc in DOCS:
        if not doc.exists():
            continue
        old = doc.read_text(encoding="utf-8")
        new = render(old)
        if new != old:
            stale.append(doc.name)
            if "--check" not in sys.argv:
                doc.write_text(new, encoding="utf-8")
    if "--check" in sys.argv and stale:
        print("stale tables in:", ", ".join(stale))
        return 1
    print("tables", "checked" if "--check" in sys.argv else "written", [d.name for d in DOCS if d.exists()])
    return 0


if __name__ == "__main__":
    sys.exit(main())
