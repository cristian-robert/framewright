"""Runs bin/fw-audio, the Swift helper around Apple's audio frameworks."""

from __future__ import annotations

import json
import subprocess
from collections.abc import Callable
from pathlib import Path
from typing import Any

from ..core.errors import UserError
from ..core.paths import REPO

HELPER = REPO / "bin" / "fw-audio"


def available() -> bool:
    return HELPER.exists()


def call(args: list[str], on: Callable[[dict[str, Any]], None] | None = None) -> dict[str, Any]:
    """Runs one command; every line is a JSON object, the last one is the result."""
    if not available():
        raise UserError("The Apple audio helper is not built", "Run: sh swift/build_audio.sh (needs Xcode or its command line tools)")
    p = subprocess.Popen([str(HELPER), *args], stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
    assert p.stdout
    last: dict[str, Any] = {}
    try:
        for line in p.stdout:
            try:
                d = json.loads(line)
            except json.JSONDecodeError:
                continue
            if "error" in d:
                raise UserError(f"Apple audio helper: {d['error']}")
            last = d
            if on:
                on(d)
    finally:
        if p.poll() is None:
            if not last.get("done"):
                p.kill()
            p.wait()
    if p.returncode != 0:
        raise UserError(f"The Apple audio helper stopped with code {p.returncode}", "Rebuild it with: sh swift/build_audio.sh")
    return last


def isolate(src: str | Path, dst: str | Path, high_quality: bool, progress: Callable[[float], None]) -> int:
    """Voice only, fully wet. Returns the delay of the output in samples."""
    r = call(["isolate", str(src), str(dst), "--mode", "high_quality" if high_quality else "voice"], on=lambda d: progress(d["progress"]) if "progress" in d else None)
    return int(r["latency"] * r["sampleRate"] + 1e-6)
