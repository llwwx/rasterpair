"""Regenerate every benchmark result, check v1/v2 ablation equality, rebuild figures and doc tables.

python benchmarks/run_all.py [--skip-damage]   (damage.py takes ~6 min; its JSON is reused when skipped)
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable


def run(*args: str) -> None:
    print("$", " ".join(args), flush=True)
    subprocess.run([PY, *args], cwd=ROOT, check=True)


def main() -> None:
    run("scripts/make_examples.py")
    run("scripts/sync_space.py")
    run("benchmarks/corpus.py")
    if "--skip-damage" not in sys.argv or not (ROOT / "benchmarks/results/damage.json").exists():
        run("benchmarks/damage.py")
    run("benchmarks/ablation.py", "--engine", "current", "--tag", "main")
    run("benchmarks/ablation.py", "--engine", "v1", "--tag", "v1")

    def strip(d):
        return {k: strip(v) for k, v in d.items() if k != "seconds"} if isinstance(d, dict) else d

    res = ROOT / "benchmarks" / "results"
    a, b = (json.loads((res / f"ablation_{t}.json").read_text(encoding="utf-8")) for t in ("main", "v1"))
    assert strip(a) == strip(b), "refactored engine diverges from the v1 oracle"
    print("ablation: v2 == v1 oracle (all variants, all pairs)")
    run("benchmarks/perf.py")
    run("scripts/make_figures.py")
    run("scripts/report_tables.py")


if __name__ == "__main__":
    main()
