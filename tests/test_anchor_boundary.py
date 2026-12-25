"""The displayed drift and the strict/non-strict gates must agree."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from rasterpair import audit_pair, open_raster
from rasterpair.cli import main

CASE = Path(__file__).resolve().parents[1] / "examples/broken/half_pixel_area_point"
PAIR = [str(CASE / f"building_{role}.tif") for role in ("img", "label")]


@pytest.mark.parametrize(
    ("limit", "strict", "verdict", "code"),
    [("0.5", False, "FAIL", 1), ("0.500001", False, "WARN", 0), ("0.500001", True, "WARN", 1)],
)
def test_drift_includes_exact_threshold(limit, strict, verdict, code, capsys):
    args = ["check", *PAIR, "--json", "--drift-fail", limit]
    if strict:
        args.append("--strict")
    assert main(args) == code
    data = json.loads(capsys.readouterr().out)
    assert data["verdict"] == verdict
    assert data["metrics"]["drift_max_px"] == 0.5
    assert data["metrics"]["offset_px"] == [-0.5, -0.5]


def test_swap_reverses_offset_but_preserves_absolute_drift():
    for pair, expected in [(PAIR, -0.5), (PAIR[::-1], 0.5)]:
        result = audit_pair(*map(open_raster, pair)).to_dict()
        assert result["metrics"]["offset_px"] == [expected, expected]
        assert result["metrics"]["drift_max_px"] == 0.5


def test_module_returns_same_json_as_library():
    proc = subprocess.run(
        [sys.executable, "-m", "rasterpair", "check", *PAIR, "--json"], text=True, capture_output=True, check=False
    )
    assert proc.returncode == 1, proc.stderr
    report = audit_pair(*map(open_raster, PAIR)).to_dict()
    assert json.loads(proc.stdout) == json.loads(json.dumps(report))
