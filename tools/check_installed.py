"""Exercise the built rasterpair wheel without source imports or dev extras."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import tempfile
import venv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def check_installed(wheel: Path) -> None:
    env = {key: value for key, value in os.environ.items() if key.upper() not in ("PYTHONPATH", "PYTHONHOME")}
    env["PIP_DISABLE_PIP_VERSION_CHECK"] = "1"
    env["PYTHONUTF8"] = "1"
    with tempfile.TemporaryDirectory(prefix="rasterpair-wheel-") as directory:
        base = Path(directory)
        # Separate the venv and working directory from the source checkout.
        venv.EnvBuilder(with_pip=True).create(base / "venv")
        if os.name == "nt":
            python = base / "venv" / "Scripts" / "python.exe"
            cli = python.with_name("rasterpair.exe")
        else:
            python = base / "venv" / "bin" / "python"
            cli = python.with_name("rasterpair")
        subprocess.run(
            [str(python), "-m", "pip", "install", "--no-index", "--no-deps", str(wheel.resolve())],
            cwd=base,
            env=env,
            check=True,
        )

        def run(args: list[str], expected: int) -> str:
            result = subprocess.run(
                [str(cli), *args],
                cwd=base,
                env=env,
                capture_output=True,
                text=True,
                encoding="utf-8",
            )
            if result.returncode != expected:
                raise RuntimeError(
                    f"Expected exit {expected}, got {result.returncode}: {args}\n{result.stdout}\n{result.stderr}"
                )
            return result.stdout

        def pair(case: str) -> list[str]:
            folder = ROOT / "examples" / case
            return [str(folder / "building_img.tif"), str(folder / "building_label.tif")]

        run(["--help"], 0)
        healthy = json.loads(run(["check", *pair("healthy/building_area"), "--json"], 0))
        broken = json.loads(run(["check", *pair("broken/half_pixel_area_point"), "--json"], 1))
        if healthy["verdict"] != "PASS" or broken["verdict"] != "FAIL":
            raise RuntimeError(f"Unexpected wheel verdicts: {healthy['verdict']}, {broken['verdict']}")
        if "DRIFT" not in run(["check", *pair("broken/half_pixel_area_point")], 1):
            raise RuntimeError("Missing DRIFT diagnostic")
        run(["check", str(base / "missing.tif"), pair("healthy/building_area")[1]], 2)
    print("Installed wheel checks passed: help, PASS, FAIL, DRIFT, missing input.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dist", type=Path, help="directory containing exactly one wheel")
    args = parser.parse_args()
    (wheel,) = args.dist.glob("*.whl")
    check_installed(wheel)


if __name__ == "__main__":
    main()
