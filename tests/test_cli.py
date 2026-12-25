"""CLI exit-code and output contract: 0 no FAIL, 1 FAIL (or WARN with --strict), 2 usage / unreadable input."""

from __future__ import annotations

import json
import shutil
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
    "broken/half_pixel_area_point": ("FAIL", EXIT_FAIL),
    "broken/window_rounding": ("FAIL", EXIT_FAIL),
    "broken/resolution_drift": ("FAIL", EXIT_FAIL),
    "broken/north_south_flip": ("FAIL", EXIT_FAIL),
    "broken/utm_zone_mismatch": ("FAIL", EXIT_FAIL),
    "broken/oblique_nodata": ("WARN", EXIT_OK),
    "healthy/building_area": ("PASS", EXIT_OK),
    "healthy/farmland_point_compensated": ("PASS", EXIT_OK),
    "healthy/road_bigtiff_mm": ("PASS", EXIT_OK),
    "healthy/change_worldfile": ("PASS", EXIT_OK),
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
    r = subprocess.run(
        [sys.executable, "-m", "rasterpair", "check", *pair(EX / "broken/half_pixel_area_point")],
        capture_output=True,
        text=True,
    )
    assert r.returncode == EXIT_FAIL and "DRIFT" in r.stdout


@pytest.mark.parametrize(
    "args",
    [
        ["--drift-warn", "nan"],
        ["--drift-fail", "inf"],
        ["--drift-warn", "-0.1"],
        ["--drift-warn", "1", "--drift-fail", "0.5"],
        ["--valid-fail", "0.95"],
        ["--valid-warn", "1.01"],
        ["--valid-warn", "nan"],
    ],
)
def test_invalid_thresholds_fail_without_audit(args, capsys):
    assert main(["check", *pair(EX / "healthy/building_area"), *args]) == EXIT_USAGE
    captured = capsys.readouterr()
    assert not captured.out and "require" in captured.err


def test_empty_batch_is_usage_error(tmp_path, capsys):
    images, labels = (tmp_path / n for n in ("images", "labels"))
    images.mkdir()
    labels.mkdir()
    args = ["batch", "--images", str(images), "--labels", str(labels), "--json"]
    assert main(args) == EXIT_USAGE
    assert "no raster files matched" in capsys.readouterr().err


def test_svg_refuses_overwrite_source(tmp_path, capsys):
    source, label = pair(EX / "healthy/building_area")
    img = tmp_path / "image.tif"
    shutil.copyfile(source, img)
    before = img.read_bytes()
    assert main(["check", str(img), label, "--svg", str(img)]) == EXIT_USAGE
    assert img.read_bytes() == before


def test_batch_svg_paths_keep_repeated_stems(tmp_path, capsys):
    source, label = map(Path, pair(EX / "healthy/building_area"))
    images, labels, overlays = (tmp_path / n for n in ("images", "labels", "overlays"))
    for split in ("train", "val"):
        for folder, original in ((images, source), (labels, label)):
            target = folder / split / original.name
            target.parent.mkdir(parents=True)
            shutil.copyfile(original, target)
    args = ["batch", "--images", str(images), "--labels", str(labels), "--svg-dir", str(overlays)]
    # Identical data in two splits is a scientifically meaningful leakage failure,
    # but neither overlay must be silently replaced by the second.
    assert main(args) == EXIT_FAIL
    files = {p.relative_to(overlays).as_posix() for p in overlays.rglob("*.svg")}
    assert files == {f"{split}/{source.name}.svg" for split in ("train", "val")}
    assert main(args) == EXIT_USAGE  # no silent overwrite of existing SVGs
