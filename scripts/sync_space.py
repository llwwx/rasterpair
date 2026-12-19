"""Copy examples/ into space/examples/ (byte-identical) and write the demo manifest."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC, DST = ROOT / "examples", ROOT / "space" / "examples"


def cases() -> dict[str, list[str]]:
    out = {}
    for d in sorted(p for p in SRC.glob("*/*") if p.is_dir()):
        out[d.relative_to(SRC).as_posix()] = sorted(f.relative_to(SRC).as_posix() for f in d.rglob("*") if f.is_file())
    return out


def main() -> None:
    shutil.rmtree(DST, ignore_errors=True)
    shutil.copytree(SRC, DST)
    (DST / "manifest.json").write_text(json.dumps({"cases": cases()}, indent=1), encoding="utf-8")
    print(f"synced {sum(len(v) for v in cases().values())} files")


if __name__ == "__main__":
    main()
