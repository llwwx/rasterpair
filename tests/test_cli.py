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


def mixed_batch(tmp_path):
    source, label = pair(EX / "healthy/building_area")
    images, labels = tmp_path / "images", tmp_path / "labels"
    images.mkdir()
    labels.mkdir()
    for name in ["a", "b", "c"]:
        shutil.copyfile(source, images / f"{name}_img.tif")
        shutil.copyfile(label, labels / f"{name}_label.tif")
    (images / "a_img.tif").write_bytes(b"bad")
    (labels / "b_label.tif").write_bytes(b"bad")
    return ["batch", "--images", str(images), "--labels", str(labels)]


def test_keep_going_reports_partial_batch_without_false_passes(tmp_path, capsys):
    args = mixed_batch(tmp_path)
    assert main([*args, "--json"]) == EXIT_USAGE
    assert not capsys.readouterr().out
    assert main([*args, "--keep-going", "--json", "--strict"]) == EXIT_USAGE
    captured = capsys.readouterr()
    report = json.loads(captured.out)
    assert "2 of 3" in captured.err
    assert [Path(e["image"]).name for e in report["errors"]] == ["a_img.tif", "b_img.tif"]
    assert all(e["error"] and e["label"] for e in report["errors"])
    s = report["summary"]
    assert s["unreadable"] == 2 and s["matched"] == 3
    assert s["measured_drifts"] == s["pairs"] == len(report["pairs"]) == 1
    assert s["verdicts"] == {"PASS": 1}
    assert main([*args, "--keep-going"]) == EXIT_USAGE
    assert capsys.readouterr().out.count("[ERROR]") == 2


def test_all_unreadable_is_not_zero_drift(tmp_path, capsys):
    args = mixed_batch(tmp_path)
    (tmp_path / "images/c_img.tif").write_bytes(b"")
    assert main([*args, "--keep-going", "--json"]) == EXIT_USAGE
    report = json.loads(capsys.readouterr().out)
    assert not report["pairs"] and len(report["errors"]) == 3
    assert report["summary"]["drift_max"] is report["summary"]["drift_p50"] is None


def test_keep_going_does_not_mask_output_errors(tmp_path, capsys):
    args = mixed_batch(tmp_path)
    existing = tmp_path / "c_img.tif.svg"
    existing.write_text("previous", encoding="utf-8")
    assert main([*args, "--keep-going", "--svg-dir", str(tmp_path), "--json"]) == EXIT_USAGE
    assert not capsys.readouterr().out
    assert existing.read_text(encoding="utf-8") == "previous"


def test_keep_going_preserves_confirmed_defects(capsys):
    root = EX / "broken/batch"
    args = ["batch", "--images", str(root / "images"), "--labels", str(root / "labels"), "--json"]
    assert main(args) == EXIT_FAIL
    regular = json.loads(capsys.readouterr().out)
    assert "errors" not in regular and "unreadable" not in regular["summary"]
    assert main([*args, "--keep-going"]) == EXIT_FAIL
    partial = json.loads(capsys.readouterr().out)
    assert partial["pairs"] == regular["pairs"] and partial["errors"] == []
    assert partial["summary"]["matched"] == 7


@pytest.mark.parametrize(
    ("suffix", "header", "reason"),
    [
        (".hdr", b"ENVI\nlines = 4\n", "samples"),
        (".hdr", b"ENVI\nsamples = 4\n", "lines"),
        (".hdr", b"ENVI\nsamples = 0\nlines = 4\n", "samples"),
        (".hdr", b"ENVI\nsamples = 1\nlines = 4\nbands = -1\n", "bands"),
        (".hdr", b"ENVI\nsamples = 1\nlines = 4\nmap info = {UTM,1,1,nan,0,1,1}\n", "map info"),
        (".png", b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR", "PNG"),
        (".tif", b"II*\0\x08\0\0\0\x01\0\0\x01\x04\0" + b"\0" * 12, "empty TIFF tag 256"),
    ],
)
def test_malformed_metadata_preserves_the_rest_of_the_batch(tmp_path, capsys, suffix, header, reason):
    args = mixed_batch(tmp_path)
    image = tmp_path / "images/a_img.tif"
    image.unlink()
    image.with_suffix(suffix).write_bytes(header)
    assert main([*args, "--keep-going", "--json"]) == EXIT_USAGE
    report = json.loads(capsys.readouterr().out)
    assert report["summary"]["verdicts"] == {"PASS": 1}
    assert report["summary"]["unreadable"] == 2
    assert reason in report["errors"][0]["error"]
