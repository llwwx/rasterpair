"""CLI exit-code and output contract: 0 no FAIL, 1 FAIL (or WARN with --strict), 2 usage / unreadable input."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from rasterpair.cli import EXIT_FAIL, EXIT_OK, EXIT_USAGE, main

EX = Path(__file__).resolve().parents[1] / "examples"


def pair(d: Path):
    img = next(p for p in d.iterdir() if "_img." in p.name and p.suffix in (".tif", ".hdr"))
    return str(img), str(next(p for p in d.iterdir() if "_label." in p.name and p.suffix in (".tif", ".png")))


EXPECTED = {
    "broken/half_pixel_area_point": ("FAIL", EXIT_FAIL), "broken/window_rounding": ("FAIL", EXIT_FAIL),
    "broken/resolution_drift": ("FAIL", EXIT_FAIL), "broken/north_south_flip": ("FAIL", EXIT_FAIL),
    "broken/utm_zone_mismatch": ("FAIL", EXIT_FAIL), "broken/oblique_nodata": ("WARN", EXIT_OK),
    "healthy/building_area": ("PASS", EXIT_OK), "healthy/farmland_point_compensated": ("PASS", EXIT_OK),
    "healthy/road_bigtiff_mm": ("PASS", EXIT_OK), "healthy/change_worldfile": ("PASS", EXIT_OK),
    "healthy/envi_pair": ("PASS", EXIT_OK),
}


@pytest.mark.parametrize("case", sorted(EXPECTED))
def test_check_verdict_and_exit(case, capsys):
    verdict, code = EXPECTED[case]
    assert main(["check", *pair(EX / case), "--json"]) == code
    assert json.loads(capsys.readouterr().out)["verdict"] == verdict


def test_every_example_dir_has_an_expectation():
    dirs = {f"{d.parent.name}/{d.name}" for d in EX.glob("*/*") if d.is_dir() and d.name != "batch"}
    assert dirs == set(EXPECTED)


def test_strict_turns_warn_into_failure(capsys):
    assert main(["check", *pair(EX / "broken/oblique_nodata"), "--strict"]) == EXIT_FAIL


def test_batch_exit_and_findings(capsys):
    b = EX / "broken/batch"
    assert main(["batch", "--images", str(b / "images"), "--labels", str(b / "labels"), "--json"]) == EXIT_FAIL
    out = json.loads(capsys.readouterr().out)
    s = out["summary"]
    assert (s["orphan_images"], s["orphan_labels"], s["collisions"], s["cross_split"]) == (1, 1, 1, 2)
    assert s["verdicts"] == {"FAIL": 1, "PASS": 6}


def test_usage_and_io_errors(tmp_path, capsys):
    assert main(["check", str(tmp_path / "missing.tif"), str(tmp_path / "x.tif")]) == EXIT_USAGE
    (tmp_path / "junk.tif").write_bytes(b"not a tiff")
    assert main(["info", str(tmp_path / "junk.tif")]) == EXIT_USAGE
    assert main(["batch", "--images", str(tmp_path / "nope"), "--labels", str(tmp_path)]) == EXIT_USAGE
    with pytest.raises(SystemExit) as e:
        main(["check"])
    assert e.value.code == EXIT_USAGE


def test_module_entry_point_exit_code():
    r = subprocess.run([sys.executable, "-m", "rasterpair", "check", *pair(EX / "broken/half_pixel_area_point")],
                       capture_output=True, text=True)
    assert r.returncode == EXIT_FAIL and "DRIFT" in r.stdout
