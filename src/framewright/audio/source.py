"""Decoded audio, cached on disk as 48 kHz stereo so any slice is instant."""

from __future__ import annotations

import hashlib
import os
import subprocess
import threading
from pathlib import Path

import numpy as np

from ..core.errors import UserError
from ..core.model import Asset
from ..core.paths import cache_dir, ffmpeg

SR = 48000
_lock = threading.Lock()


def _key(path: str, mtime: float, stream: int) -> str:
    return hashlib.sha1(f"{path}|{mtime}|{stream}|{SR}".encode()).hexdigest()[:20]


def load(asset: Asset, stream: int = 0) -> np.ndarray:
    """Memory-mapped [n, 2] array. float32 for normal lengths, int16 for very long files."""
    if not asset.has_audio and asset.kind != "audio":
        return np.zeros((0, 2), np.float32)
    long = asset.duration > 1500
    ext = "s16" if long else "f32"
    f = cache_dir("audio") / f"{_key(asset.path, asset.mtime, stream)}.{ext}"
    with _lock:
        if not f.exists():
            tmp = f.with_suffix(f".{os.getpid()}.tmp")
            r = subprocess.run(
                [ffmpeg(), "-v", "error", "-nostdin", "-y", "-i", asset.path, "-map", f"0:a:{stream}", "-af", "aresample=async=1:first_pts=0", "-ac", "2", "-ar", str(SR), "-f", "s16le" if long else "f32le", str(tmp)],
                capture_output=True, text=True,
            )  # fmt: skip
            if r.returncode != 0:
                tmp.unlink(missing_ok=True)
                raise UserError(f"Cannot decode audio of {asset.name}: {r.stderr.strip()[-300:]}")
            tmp.replace(f)
    dt = np.int16 if long else np.float32
    if f.stat().st_size == 0:
        return np.zeros((0, 2), dt)
    return np.memmap(f, dt, "r").reshape(-1, 2)


def as_float(a: np.ndarray) -> np.ndarray:
    return a.astype(np.float32) / 32768 if a.dtype == np.int16 else np.asarray(a, np.float32)


def slice_seconds(a: np.ndarray, t0: float, n: int) -> np.ndarray:
    """n samples from t0 seconds, zero-padded outside the file."""
    i = int(round(t0 * SR))
    out = np.zeros((n, 2), np.float32)
    lo, hi = max(0, i), min(len(a), i + n)
    if hi > lo:
        out[lo - i : hi - i] = as_float(a[lo:hi])
    return out


def write_wav(path: str | Path, x: np.ndarray, sr: int = SR, subtype: str = "PCM_24") -> str:
    import soundfile as sf

    Path(path).parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), x, sr, subtype=subtype, format="WAVEX" if x.ndim == 2 and x.shape[1] > 2 else None)
    return str(path)
