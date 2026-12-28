"""Operations that look at the picture first: auto correction, shot matching, black bar removal."""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from ..core.errors import UserError
from ..core.model import Clip, Effect, Project, Sequence, Track
from .clips import Ref
from .registry import Ed, op


def look_at(ed: Ed, c: Clip, n: int = 5, keep_effects: bool = False, width: int = 320) -> list[np.ndarray]:
    """Frames of one clip alone, colour-managed but without its grade."""
    if ed.grab is None or not c.asset:
        raise UserError(f"{c.id} has no picture to analyse")
    a = ed.asset(c.asset)
    w, h = max(16, a.width // 2 * 2), max(16, a.height // 2 * 2)
    q = Clip(kind=c.kind, asset=c.asset, start=0, duration=c.duration, src_in=c.src_in, retime=c.retime)
    q.id = c.id
    if keep_effects:
        q.effects = c.effects
    d = Project(id="_look", name="x", active="s", assets={a.id: a}, sequences={"s": Sequence(id="s", width=w, height=h, fps=ed.fps, tracks=[Track(id="v1", clips=[q])])})
    ts = [c.duration * (i + 0.5) / n for i in range(n)] if c.kind != "image" else [0.0]
    return [f[..., :3] for f in ed.grab(d, "s", ts, min(width, w))]


def oklab(rgb: np.ndarray) -> np.ndarray:
    c = rgb.reshape(-1, 3).astype(np.float64) / 255
    lin = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    m = np.array([[0.4122214708, 0.5363325363, 0.0514459929], [0.2119034982, 0.6806995451, 0.1073969566], [0.0883024619, 0.2817188376, 0.6299787005]])
    k = np.cbrt(lin @ m.T)
    m2 = np.array([[0.2104542553, 0.7936177850, -0.0040720468], [1.9779984951, -2.4285922050, 0.4505937099], [0.0259040371, 0.7827717662, -0.8086757660]])
    return k @ m2.T


def _balance(ed: Ed, c: Clip, strength: float) -> dict[str, float]:
    """Temperature and tint that make the neutral parts neutral, solved against the real effect."""
    from .looks import make_effect

    def shoot(t: float, g: float) -> np.ndarray:
        q = c.model_copy(deep=True)
        q.effects = [make_effect({"type": "basic_correction", "params": {"temperature": t, "tint": g}}, ed.fps, c.duration)] if t or g else []
        return np.concatenate([f.reshape(-1, 3) for f in look_at(ed, q, 3, True, 200)]).astype(np.float64) / 255

    base = shoot(0, 0)
    y = base @ np.array([0.2126, 0.7152, 0.0722])
    mid = (y > 0.15) & (y < 0.9) & (base.max(1) < 0.985)
    if mid.sum() < 200:
        return {}
    # shades-of-grey estimate of the light, then keep the pixels that look neutral under it
    est = (base[mid] ** 4).mean(0) ** 0.25
    even = base * (est.mean() / est)
    neutral = mid & (np.ptp(even, axis=1) < 0.07)
    if neutral.sum() < len(base) * 0.015:
        return {}

    def cast(px: np.ndarray) -> np.ndarray:
        r, g, b = np.median(px[neutral], axis=0)
        return np.array([r - b, g - (r + b) / 2])

    c0 = cast(base)
    if np.abs(c0).max() < 0.012:
        return {}
    J = np.stack([(cast(shoot(25, 0)) - c0) / 25, (cast(shoot(0, 25)) - c0) / 25], 1)
    if abs(np.linalg.det(J)) < 1e-9:
        return {}
    v = np.linalg.solve(J, -c0)
    v += np.linalg.solve(J, -cast(shoot(*np.clip(v, -70, 70)))) * 0.8  # one refinement: the effect is not linear
    t, g = np.clip(v, -70, 70) * strength
    return {"temperature": round(float(t)), "tint": round(float(g))}


@op("colour")
def auto_colour(ed: Ed, clip: Ref, strength: float = 0.8, white_balance: bool = True, tone: bool = True) -> dict[str, Any]:
    """Correct exposure, contrast and white balance from what is in the picture, as an ordinary basic_correction effect you can refine.
    Gentle on purpose; run view(scopes=true) afterwards."""
    out = {}
    for _, c in ed.select(clip):
        if c.kind not in ("video", "image"):
            continue
        px = np.concatenate([f.reshape(-1, 3) for f in look_at(ed, c)]).astype(np.float64) / 255
        y = px @ np.array([0.2126, 0.7152, 0.0722])
        lo, mid, hi = np.percentile(y, [0.8, 50, 99.2])
        p: dict[str, float] = {}
        if tone:
            ev = 0.0
            if mid < 0.36 or mid > 0.6:
                want = 0.42 if mid < 0.36 else 0.52
                ev = float(np.log2((want / max(mid, 0.03)) ** 2.2)) * 0.45
                ev = max(-1.2, min(1.6, ev))
                if ev > 0:
                    ev = min(ev, float(np.log2((0.98 / max(hi, 0.2)) ** 2.2)) + 0.55)
            p["exposure"] = round(ev * strength, 2)
            if hi > 0.965:
                p["highlights"] = round(-30 * strength)
            elif hi < 0.86:
                p["whites"] = round(min(40, (0.93 - hi) * 160) * strength)
            if lo > 0.05:
                p["blacks"] = round(-min(40, (lo - 0.03) * 220) * strength)
            elif lo < 0.01 and mid < 0.3:
                p["shadows"] = round(18 * strength)
        if white_balance:
            p |= _balance(ed, c, strength)
        p = {k: v for k, v in p.items() if abs(v) >= (0.04 if k == "exposure" else 2)}
        c.effects = [e for e in c.effects if e.id != f"auto_{c.id}"]
        if p:
            from .looks import make_effect

            e = make_effect({"type": "basic_correction", "params": p}, ed.fps, c.duration)
            e.id = f"auto_{c.id}"
            c.effects.insert(0, e)
        out[c.id] = p or "already balanced"
        ed.touched.append(c.id)
    if not out:
        raise UserError("No video or image clips there")
    return out


@op("colour")
def match_colour(ed: Ed, clip: Ref, reference: str, amount: float = 1.0, tone: float = 0.8) -> dict[str, Any]:
    """Make clips look like a reference clip (or image asset): cast, saturation and, by ``tone``, brightness and contrast."""
    hit = ed.seq.find(reference)
    if hit:
        ref = look_at(ed, hit[1], keep_effects=True)
    else:
        a = ed.asset(reference)
        ref = look_at(ed, Clip(kind="image" if a.kind == "image" else "video", asset=a.id, duration=max(1.0, a.duration)))

    def stats(fr: list[np.ndarray]) -> tuple[list[float], list[float]]:
        lab = oklab(np.concatenate([f.reshape(-1, 3) for f in fr]))
        # ignore the extremes so a lamp or a black border does not steer the match
        k = (lab[:, 0] > 0.08) & (lab[:, 0] < 0.97)
        lab = lab[k] if k.sum() > 200 else lab
        return [round(float(v), 5) for v in lab.mean(0)], [round(float(v), 5) for v in lab.std(0)]

    rm, rs = stats(ref)
    done = []
    for _, c in ed.select(clip):
        if c.kind not in ("video", "image") or c.id == reference:
            continue
        others = [e for e in c.effects if e.type not in ("color_match", "lut")]
        probe = c.model_copy(update={"effects": others})
        sm, ss = stats(look_at(ed, probe, keep_effects=True))
        fx = Effect(type="color_match", params={"stats": {"sm": sm, "ss": ss, "rm": rm, "rs": rs}, "amount": amount, "tone": tone})
        luts = [e for e in c.effects if e.type == "lut"]
        c.effects = [*others, fx, *luts]
        ed.touched.append(c.id)
        done.append(c.id)
    if not done:
        raise UserError("Nothing to match")
    return {"matched": done, "to": reference}


@op("colour")
def crop_bars(ed: Ed, clip: Ref, fill: bool = True) -> dict[str, Any]:
    """Find black bars baked into footage and crop them; fill=true enlarges the picture to cover the canvas."""
    out = {}
    for _, c in ed.select(clip):
        if c.kind not in ("video", "image"):
            continue
        fr = look_at(ed, c, 7, width=640)
        g = np.max([cv2.cvtColor(f, cv2.COLOR_RGB2GRAY) for f in fr], axis=0)
        h, w = g.shape
        rows, cols = np.flatnonzero(np.percentile(g, 98, axis=1) > 26), np.flatnonzero(np.percentile(g, 98, axis=0) > 26)
        if len(rows) < h * 0.2 or len(cols) < w * 0.2:
            continue
        t, b, le, r = rows[0] / h, 1 - (rows[-1] + 1) / h, cols[0] / w, 1 - (cols[-1] + 1) / w
        t, b, le, r = (round(v + (0.004 if v > 0.01 else 0), 4) if v > 0.01 else 0.0 for v in (t, b, le, r))
        if not any((t, b, le, r)):
            out[c.id] = "no bars"
            continue
        c.crop.top, c.crop.bottom, c.crop.left, c.crop.right = t, b, le, r
        if fill:
            a = ed.asset(c.asset or "")
            vw, vh = a.width * (1 - le - r), a.height * (1 - t - b)
            k = max(ed.seq.width / vw, ed.seq.height / vh)
            c.size = [round(a.width * k, 2), round(a.height * k, 2)]
            c.transform.x = round(ed.seq.width / 2 + (0.5 - (le + (1 - r)) / 2) * a.width * k, 2)
            c.transform.y = round(ed.seq.height / 2 + (0.5 - (t + (1 - b)) / 2) * a.height * k, 2)
        out[c.id] = {"top": t, "bottom": b, "left": le, "right": r}
        ed.touched.append(c.id)
    return out or {"note": "nothing to crop"}


