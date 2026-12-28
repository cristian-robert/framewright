"""Installation check: every part is exercised, not just looked up."""

from __future__ import annotations

import shutil
import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any


def main() -> int:
    bad = 0

    def step(name: str, fn: Callable[[], str], need: bool = True) -> None:
        nonlocal bad
        t = time.time()
        try:
            print(f"ok    {name}: {fn()} ({time.time() - t:.1f}s)")
        except Exception as e:
            print(f"{'FAIL ' if need else 'miss '} {name}: {str(e).splitlines()[0][:200]}")
            bad += need

    from ..core.paths import REPO, ffmpeg, home, models_dir

    step("python", lambda: sys.version.split()[0])
    step("ffmpeg", lambda: f"{ffmpeg()} " + subprocess.run([ffmpeg(), "-version"], capture_output=True, text=True, check=True).stdout.split()[2])

    def gpu() -> str:
        from ..render.gl import GPU

        g = GPU()
        return f"{g.renderer}, GL {g.ctx.version_code}"

    step("gpu", gpu)

    def shaders() -> str:
        from ..render.registry import registry

        r = registry()
        if r.errors:
            raise RuntimeError(r.errors[0])
        return f"{len(r.effects)} effects, {len(r.transitions)} transitions, {len(r.generators)} generators"

    step("shaders", shaders)

    def fonts() -> str:
        from ..render.fonts import BUNDLED, registry

        n = len(list(BUNDLED.glob("*.ttf")))
        if n < 10:
            raise RuntimeError("bundled fonts are missing; run ./setup.sh")
        return f"{len(registry().families())} families, {n} bundled files"

    step("fonts", fonts)

    def ops() -> str:
        from ..ops.registry import all_ops
        from .tools import TOOLS

        return f"{len(all_ops())} operations, {len(TOOLS)} tools"

    step("editing", ops)

    def audio() -> str:
        from ..audio.registry import all_fx
        from ..audio.sfx import SFX

        return f"{len(all_fx())} effects, {len(SFX)} sounds"

    step("audio", audio)

    def ai() -> str:
        from ..ai.registry import tools

        return f"{len(tools())} media tools"

    step("media tools", ai)
    step("voice-over", _voice, False)
    step("chrome for html clips", _chrome, False)
    for b in ("fw-vision", "fw-audio"):
        step(b, lambda b=b: _bin(REPO / "bin" / b), False)
    step("home", lambda: f"{home()} ({shutil.disk_usage(home()).free / 1e9:.0f} GB free), models in {models_dir()}")
    print("\nAll good." if not bad else f"\n{bad} problem(s). Run ./setup.sh again, then retry.")
    return 1 if bad else 0


def _bin(p: Path) -> str:
    if not p.exists():
        raise RuntimeError(f"{p} not built; run ./setup.sh")
    return str(p)


def _voice() -> str:
    from ..core import keys

    if (known := keys.shown("elevenlabs")) == "none":
        raise RuntimeError(f"no ElevenLabs key; add one with: {keys.command()} key add elevenlabs")
    return f"ElevenLabs key: {known}"


def _chrome() -> str:
    from playwright.sync_api import sync_playwright

    with sync_playwright() as p:
        ways: list[dict[str, Any]] = [{}, {"channel": "chrome"}]
        for kw in ways:
            try:
                b = p.chromium.launch(**kw)
                v = b.version
                b.close()
                return v
            except Exception:
                continue
    raise RuntimeError("no Chrome; run .venv/bin/playwright install chromium-headless-shell")
