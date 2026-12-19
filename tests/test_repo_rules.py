"""Repository rules as executable checks: artefacts, shared style, shared examples, docs hygiene, frozen oracle."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import re
import subprocess
import sys
from pathlib import Path

import pytest
from PIL import Image

from rasterpair.svg import STYLE

ROOT = Path(__file__).resolve().parents[1]
FIGURES = ("fig1_alignment", "fig2_dataset", "fig3_ablation")
PROSE = [ROOT / "README.md", ROOT / "README.zh-CN.md", *sorted((ROOT / "docs").glob("*.md")), ROOT / "space" / "index.html",
         ROOT / "space" / "README.md", ROOT / "AGENTS.md"]


# ---- figures: 800 dpi PNG + structurally complete EPS with matching geometry
@pytest.mark.parametrize("name", FIGURES)
def test_figure_artefacts(name):
    png, eps = ROOT / "figures" / f"{name}.png", ROOT / "figures" / f"{name}.eps"
    im = Image.open(png)
    im.verify()
    im = Image.open(png)
    assert all(abs(d - 800) < 1 for d in im.info["dpi"]), im.info.get("dpi")
    assert im.width >= 180 / 25.4 * 800 * 0.9  # full double-column width at 800 dpi
    raw = eps.read_bytes()
    assert raw.startswith(b"%!PS-Adobe-3.0 EPSF-3.0") and raw.rstrip().endswith((b"%%EOF", b"showpage"))
    bb = re.search(rb"%%HiResBoundingBox: ([\d.]+) ([\d.]+) ([\d.]+) ([\d.]+)", raw)
    w, h = float(bb[3]) - float(bb[1]), float(bb[4]) - float(bb[2])
    assert abs(w / h - im.width / im.height) / (im.width / im.height) < 0.02
    assert b"/FontType 42" in raw or b"Type42" in raw or b"FontType 42" in raw  # embedded outline fonts


# ---- one palette for SVG overlay, static page and figures
def test_palette_single_source():
    css = (ROOT / "space" / "style.css").read_text(encoding="utf-8")
    for key in ("image", "label", "overlap", "ink", "muted", "rule", "panel"):
        assert re.search(rf"--{key}:\s*{re.escape(STYLE[key])}", css, re.I), key
    for key in ("PASS", "WARN", "FAIL"):
        assert re.search(rf"--{key.lower()}:\s*{re.escape(STYLE[key])}", css, re.I), key
    app = (ROOT / "space" / "app.js").read_text(encoding="utf-8")
    for key in ("image", "label", "overlap"):
        assert f'{key}: "{STYLE[key]}"' in app, key
    figs = (ROOT / "scripts" / "make_figures.py").read_text(encoding="utf-8")
    assert "from rasterpair.svg import STYLE" in figs
    assert set(re.findall(r"#[0-9A-Fa-f]{6}", figs)) <= {"#FFFFFF", "#9A9A9A", "#E8E8E4", "#B9BDB4"}  # neutrals only


# ---- the static page serves exactly the repository example set
def _digest(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def test_space_examples_identical():
    src, dst = ROOT / "examples", ROOT / "space" / "examples"
    a = {p.relative_to(src).as_posix(): _digest(p) for p in src.rglob("*") if p.is_file()}
    b = {p.relative_to(dst).as_posix(): _digest(p) for p in dst.rglob("*") if p.is_file() and p.name != "manifest.json"}
    assert a == b
    man = json.loads((dst / "manifest.json").read_text(encoding="utf-8"))["cases"]
    assert sorted(f for files in man.values() for f in files) == sorted(a)


# ---- every result table in the docs is generated from benchmarks/results
def test_doc_tables_in_sync():
    spec = importlib.util.spec_from_file_location("report_tables", ROOT / "scripts" / "report_tables.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    for doc in mod.DOCS:
        text = doc.read_text(encoding="utf-8")
        assert mod.render(text) == text, f"{doc.name}: run scripts/report_tables.py"
        assert "<!-- table:" in text


def test_relative_links_resolve():
    for doc in (ROOT / "README.md", ROOT / "README.zh-CN.md", *(ROOT / "docs").glob("*.md")):
        for target in re.findall(r"\]\(([^)#:]+)(?:#[^)]*)?\)", doc.read_text(encoding="utf-8")):
            assert (doc.parent / target).exists(), f"{doc.name} -> {target}"


# ---- non-core statements live only in 补充声明.txt; prose stays direct
HEDGES = ["抱歉", "或许", "也许", "我们相信", "不可否认", "值得一提的是", "尽管如此", "免责声明", "详见声明", "另附说明",
          "补充声明", "Unfortunately", "we believe", "Please note", "Disclaimer", "might possibly", "sorry"]


def test_statement_file_is_separate_and_unreferenced():
    assert (ROOT / "补充声明.txt").read_text(encoding="utf-8").strip()
    for doc in PROSE:
        text = doc.read_text(encoding="utf-8")
        for phrase in HEDGES:
            assert phrase.lower() not in text.lower(), f"{doc.name}: '{phrase}'"


def test_agent_files_hold_only_judgement_calls():
    assert (ROOT / "CLAUDE.md").read_text(encoding="utf-8").strip() == "@AGENTS.md"
    agents = (ROOT / "AGENTS.md").read_text(encoding="utf-8")
    assert len([ln for ln in agents.splitlines() if ln.strip()]) <= 12
    for enforced in ("zero dependenc", "standard library only", "exit code", "800 dpi", "no third-party"):
        assert enforced not in agents.lower(), f"AGENTS.md restates a tested rule: {enforced}"


# ---- the pre-refactor oracle stays frozen
FROZEN = {
    "__init__.py": "94686732e3452919", "__main__.py": "13a1a5b340cdcfc1", "affine.py": "37de749a89ab1509",
    "batch.py": "cb5bdaa367a448f7", "cli.py": "159d1d23f46bf6c1", "geometry.py": "093fc22b5f61b9e4",
    "georef.py": "c471e58366fc29a7", "pairaudit.py": "f983b1cdfca45329", "sidecars.py": "4974ace1a995f0b6",
    "svg.py": "dc616c7493c9f714", "tiff.py": "cf8ecb012e39e193",
}


def test_legacy_oracle_frozen():
    got = {p.name: hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()[:16]
           for p in (ROOT / "benchmarks" / "legacy_v1").glob("*.py")}
    assert got == FROZEN


# ---- lint is part of the test run
def test_ruff_clean():
    r = subprocess.run([sys.executable, "-m", "ruff", "check", str(ROOT)], capture_output=True, text=True)
    if "No module named ruff" in r.stderr:
        pytest.skip("ruff not installed")
    assert r.returncode == 0, r.stdout + r.stderr
