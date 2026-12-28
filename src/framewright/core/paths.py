"""Where everything lives on disk."""

from __future__ import annotations

import hashlib
import os
import shutil
import tempfile
import time
from functools import lru_cache
from pathlib import Path

PACKAGE = Path(__file__).resolve().parent.parent
REPO = PACKAGE.parent.parent


@lru_cache
def home() -> Path:
    p = Path(os.environ.get("FRAMEWRIGHT_HOME", "~/Framewright")).expanduser()
    p.mkdir(parents=True, exist_ok=True)
    return p


def sub(*parts: str) -> Path:
    p = home().joinpath(*parts)
    p.mkdir(parents=True, exist_ok=True)
    return p


def projects_dir() -> Path:
    return sub("projects")


def cache_dir(kind: str = "") -> Path:
    """Working files. They hold what recordings show and say, so nobody but the owner of this account may look in."""
    top = sub("cache")
    if top.stat().st_mode & 0o077:
        top.chmod(0o700)
    return sub("cache", kind) if kind else top


WEEK = 7 * 86400.0
_swept = 0.0


def reading_file(key: str) -> Path:
    """Where text read from a recording is kept, so that reading it again costs nothing. Write it with write_private. It may be the very text
    somebody wants hidden, so it goes after a week."""
    global _swept
    d = cache_dir("read")
    if time.time() - _swept > 600:
        _swept = time.time()
        for f in d.glob("*.json"):
            if time.time() - f.stat().st_mtime > WEEK:
                f.unlink(missing_ok=True)
    return d / (hashlib.sha1(key.encode()).hexdigest()[:24] + ".json")


def write_private(f: Path, text: str) -> None:
    """A file only this account can read, from its first moment on, and never half written."""
    fd, tmp = tempfile.mkstemp(dir=f.parent)  # made with mode 600
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as out:
            out.write(text)
        os.replace(tmp, f)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def models_dir() -> Path:
    override = os.environ.get("FRAMEWRIGHT_MODELS")
    if override:
        p = Path(override).expanduser()
        p.mkdir(parents=True, exist_ok=True)
        return p
    return sub("models")


@lru_cache
def ffmpeg() -> str:
    """Prefer the full Homebrew build (libass, vidstab, zimg) over the slim one."""
    for c in ("/opt/homebrew/opt/ffmpeg-full/bin/ffmpeg", "/usr/local/opt/ffmpeg-full/bin/ffmpeg"):
        if Path(c).exists():
            return c
    found = shutil.which("ffmpeg")
    if not found:
        raise RuntimeError("ffmpeg not found. Install it with: brew install ffmpeg-full")
    return found


@lru_cache
def ffprobe() -> str:
    return str(Path(ffmpeg()).with_name("ffprobe"))
