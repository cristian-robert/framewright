"""5.1 surround: where each track sits in the room.

Channels are FL FR FC LFE BL BR, the order WAV, AAC and ffmpeg's "5.1" use. A track names a place ("voice", "music", ...) or gives a position,
{"x": -1 left..1 right, "y": -1 behind..1 in front}, which may be animated. Without either, its bus decides.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ..core.anim import EvalCtx, is_animated
from ..core.errors import UserError
from ..core.model import Track
from .registry import envelope

SR = 48000
CHANNELS = ("FL", "FR", "FC", "LFE", "BL", "BR")
FIVE = [0, 1, 2, 4, 5]  # the channels that count for loudness (BS.1770 leaves the LFE out)
# front: the stereo picture; center: what both sides share moves to the centre speaker; rear: a delayed, softer copy behind; lfe: deep bass
PLACES: dict[str, dict[str, float]] = {
    "voice": {"front": 1.0, "center": 1.0, "rear": 0.0, "lfe": 0.0},
    "music": {"front": 1.0, "center": 0.0, "rear": 0.42, "lfe": 0.35},
    "effects": {"front": 1.0, "center": 0.25, "rear": 0.5, "lfe": 0.5},
    "ambience": {"front": 0.8, "center": 0.0, "rear": 0.75, "lfe": 0.0},
    "front": {"front": 1.0, "center": 0.0, "rear": 0.0, "lfe": 0.0},
    "rear": {"front": 0.0, "center": 0.0, "rear": 1.0, "lfe": 0.0},
}
BY_BUS = {"dialogue": "voice", "music": "music", "sfx": "effects", "ambience": "ambience", "ambient": "ambience"}
OWN = {"x", "y", "lfe", "place", *PLACES["voice"]}


def spec_for(tr: Track) -> Any:
    return tr.surround if tr.surround is not None else BY_BUS.get(tr.bus or "", "voice" if tr.type == "video" else "front")


def check(spec: Any) -> None:
    if isinstance(spec, str) and spec not in PLACES:
        raise UserError(f"Unknown surround place {spec!r}", f'Places: {", ".join(PLACES)}, or {{"x": -1..1, "y": -1 behind..1 front}}')
    if isinstance(spec, dict):
        bad = [k for k in spec if k not in OWN]
        if bad:
            raise UserError(f"surround has no field {', '.join(map(repr, bad))}", f"Fields: {', '.join(sorted(OWN))}")


def _low(x: np.ndarray, hz: float) -> np.ndarray:
    from scipy.signal import butter, sosfilt

    return np.asarray(sosfilt(butter(4, hz, "low", fs=SR, output="sos"), x), np.float32)


def _behind(x: np.ndarray) -> np.ndarray:
    """A copy for the rear: later (so the front keeps the direction), duller, and different on each side."""
    out = np.zeros_like(x)
    for ch, ms in ((0, 17.0), (1, 23.0)):
        d = int(SR * ms / 1000)
        out[d:, ch] = _low(x[: len(x) - d, ch], 7500) if len(x) > d else 0
    return out


def place(x: np.ndarray, spec: Any, ctx: EvalCtx) -> np.ndarray:
    """Stereo in, six channels out."""
    check(spec)
    n = len(x)
    out = np.zeros((n, 6), np.float32)
    if isinstance(spec, dict) and ("x" in spec or "y" in spec):
        env = lambda v: envelope(v, n, SR, ctx) if is_animated(v) else np.full(n, float(v), np.float32)  # noqa: E731
        px, py = np.clip(env(spec.get("x", 0)), -1, 1), np.clip(env(spec.get("y", 1)), -1, 1)
        mono = x.mean(1) * np.float32(np.sqrt(2))
        side, depth = (px + 1) * np.pi / 4, (1 - py) * np.pi / 4  # equal power across and back
        left, right, front, back = np.cos(side), np.sin(side), np.cos(depth), np.sin(depth)
        mid = np.clip(1 - np.abs(px) * 1.6, 0, 1) * 0.7  # something straight ahead comes mostly from the centre speaker
        keep = np.sqrt(1 - mid**2)
        out[:, 0], out[:, 1], out[:, 2] = mono * left * front * keep, mono * right * front * keep, mono * front * mid
        out[:, 4], out[:, 5] = mono * left * back, mono * right * back
        lfe = float(spec.get("lfe", 0))
    else:
        p = PLACES[spec] if isinstance(spec, str) else {**PLACES[spec.get("place", "front")], **{k: float(v) for k, v in spec.items() if k != "place"}}
        mid = x.mean(1)
        c = p["center"]
        out[:, :2] = (x - (mid * c)[:, None]) * p["front"]
        out[:, 2] = mid * c * np.sqrt(2)
        if p["rear"]:
            out[:, 4:6] = (x if p["front"] == 0 else _behind(x)) * p["rear"]
        lfe = p["lfe"]
    if lfe:
        out[:, 3] = _low(x.mean(1), 110) * lfe
    return out


def fold_down(x: np.ndarray) -> np.ndarray:
    """What a stereo player makes of it (ITU-R BS.775)."""
    k = np.float32(np.sqrt(0.5))
    return np.stack([x[:, 0] + k * x[:, 2] + k * x[:, 4], x[:, 1] + k * x[:, 2] + k * x[:, 5]], 1)
