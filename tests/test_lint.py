"""Unused names and undefined names are bugs here: one unused variable once meant exports of the wrong sequence."""

import subprocess
import sys
from pathlib import Path


def test_no_unused_or_undefined_names():
    root = Path(__file__).resolve().parents[1]
    r = subprocess.run([sys.executable, "-m", "ruff", "check", "src", "tests", "--select", "F,E9", "--output-format", "concise"], cwd=root, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
