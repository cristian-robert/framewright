"""Light and colour steps."""

from __future__ import annotations

import colorsys
import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from ..core.color import parse_color, to_hex
from ..core.errors import UserError
from ..core.model import Effect
from . import see
from .base import Pic, gauss, lin, luma, oklab, smooth, srgb, unoklab
from .schema import REQUIRED, E, N, T, check, step

# --------------------------------------------------------------------------- measuring


def neutral(rgb: np.ndarray) -> tuple[np.ndarray, float]:
    """Colour the light gives to a grey surface (linear, luma 1) and how sure that is, 0..1."""
    x = lin(rgb.reshape(-1, 3))
    y = x @ [0.2126, 0.7152, 0.0722]
    ok = (rgb.reshape(-1, 3).max(1) < 0.975) & (y > 0.012)
    x, y = x[ok], y[ok]
    if len(x) < 200:
        return np.ones(3), 0.0
    norm = lambda c: c / (c @ [0.2126, 0.7152, 0.0722])
    mid = np.exp(-((srgb(y) - 0.55) ** 2) / 0.12)

    def near(c: np.ndarray, width: float) -> np.ndarray:
        lab = oklab(srgb(x / c))
        return np.exp(-(lab[:, 1] ** 2 + lab[:, 2] ** 2) / width**2) * mid

    def cost(c: np.ndarray) -> float:  # far-off light needs much better evidence; green or magenta light even more
        o = oklab(srgb(c / max(1.0, c.max())))
        return 1 + 5.0 * abs(o[2]) + 14.0 * abs(o[1])

    starts = [np.ones(3), norm((x**6).mean(0) ** (1 / 6)), norm(x.mean(0)), norm(np.percentile(x, 95, 0))]
    best, score = np.ones(3), 0.0
    for c in starts:
        for width in (0.05, 0.035, 0.025, 0.02):
            w = near(c, width)
            if w.sum() < 20:
                break
            c = norm((x * w[:, None]).sum(0) / w.sum())
        s = float(near(c, 0.018).mean()) / cost(c)
        if s > score * 1.05:
            best, score = c, s
    return best, float(np.clip(score / 0.06, 0, 1))


def cast_name(c: np.ndarray) -> tuple[str, float]:
    o = oklab(srgb(c / max(1.0, float(c.max()))))
    a, b = float(o[1]), float(o[2])
    mag = math.hypot(a, b) * 100
    if mag < 0.8:
        return "neutral", mag
    if abs(b) > abs(a) * 0.8:
        return ("warm" if b > 0 else "cool"), mag
    return ("magenta" if a > 0 else "green"), mag


def auto_tone(p: Pic) -> dict[str, float]:
    """Settings for basic_correction that a careful retoucher would start from."""
    s = p.small(700)
    y = luma(s)
    q = lambda v, t: float(np.percentile(v, t))
    mid, hi = max(0.02, q(y, 50)), max(0.05, q(y, 99))
    ev = lambda a, b: math.log2(float(lin(np.array(a))) / float(lin(np.array(b))))
    e_mid, e_hi = ev(0.46, mid), ev(0.94, hi)
    # the median asks for light, the highlights say how much there is room for
    e = 0.40 * e_mid + 0.32 * min(e_hi, 2.0)
    e = min(e, e_hi + 0.45) if e > 0 else min(0.0, max(e_mid, -1.6) + 0.6) * 0.5 * float(smooth(np.array(hi), 0.82, 0.97))  # bright is often meant; only glare gets darker
    e = float(np.clip(e, -0.9, 1.6)) if abs(e) > 0.06 else 0.0
    z = srgb(np.minimum(lin(y) * 2**e, 1.4))
    lo_part, hi_part = float((z < 0.14).mean()), float((z > 0.93).mean())
    shadows = float(np.clip((lo_part - 0.10) * 95, 0, 42))
    highs = -float(np.clip((hi_part - 0.015) * 420, 0, 55))
    black, white = q(z, 0.5), q(z, 99.6)
    blacks = float(np.clip((0.022 - black) * 900, -55, 0))
    whites = float(np.clip((0.955 - white) * 260, 0, 38)) if hi_part < 0.02 else 0.0
    spread = q(z, 90) - q(z, 10)
    contrast = float(np.clip((0.56 - spread) * 60, 0, 22))
    lab = oklab(s)
    c = float(np.hypot(lab[..., 1], lab[..., 2]).mean())
    vib = float(np.clip((0.085 - c) * 420, 0, 24)) if c > 0.006 else 0.0
    return {"exposure": e, "contrast": contrast, "highlights": highs, "shadows": shadows, "whites": whites, "blacks": blacks, "vibrance": vib}


def _fmt(d: dict[str, float]) -> str:
    return ", ".join(f"{k} {v:+.2f}" if k == "exposure" else f"{k} {v:+.0f}" for k, v in d.items() if abs(v) >= (0.03 if k == "exposure" else 0.8))


# --------------------------------------------------------------------------- steps


@step("auto", "light", "Balanced light, contrast and colour from measurements", {
    "strength": N(1.0, 0, 1.5), "white_balance": T("bool", True), "tone": T("bool", True), "color": T("bool", True, desc="a little vibrance when the picture is dull"),
})  # fmt: skip
def auto(p: Pic, o: dict[str, Any]) -> str:
    said = []
    if o["white_balance"]:
        c, sure = neutral(p.small(500))
        name, mag = cast_name(c)
        big = float(smooth(np.array(mag), 4.5, 11.0))  # slight warmth and blue water are meant that way; a strong cast, green or magenta are not
        taste = {"warm": 0.5 + 0.35 * big, "cool": 0.45 + 0.3 * big}.get(name, 0.8)
        k = float(np.clip(o["strength"], 0, 1)) * taste * sure * float(smooth(np.array(mag), 0.7, 2.0))
        if k > 0.08:
            p.fx("white_balance", neutral_point=_as_color(c), strength=k)
            said.append(f"{name} cast of {mag:.1f} reduced by {k * 100:.0f}%")
    if o["tone"] or o["color"]:
        s = auto_tone(p)
        if not o["tone"]:
            s = {"vibrance": s["vibrance"]}
        elif not o["color"]:
            s.pop("vibrance")
        s = {k: v * o["strength"] for k, v in s.items()}
        if _fmt(s):
            p.fx("basic_correction", **s)
            said.append(_fmt(s))
    return "; ".join(said) or "already balanced, nothing changed"


def _as_color(c: np.ndarray) -> list[float]:
    v = srgb(c / max(1e-6, float(c.max())) * 0.8)
    return [float(x) for x in v]


ADJUST = {
    "exposure": N(0, -5, 5, "stops"), "contrast": N(0, -100, 100), "highlights": N(0, -100, 100, "minus recovers bright areas"), "shadows": N(0, -100, 100, "plus opens dark areas"),
    "whites": N(0, -100, 100), "blacks": N(0, -100, 100, "minus deepens"), "temperature": N(0, -100, 100, "plus is warmer"), "tint": N(0, -100, 100, "plus is more magenta"),
    "vibrance": N(0, -100, 100, "protects skin"), "saturation": N(0, -100, 100), "clarity": N(0, -100, 100), "texture": N(0, -100, 100), "dehaze": N(0, -100, 100),
    "sharpen": N(0, 0, 150), "noise_reduction": N(0, 0, 100), "vignette": N(0, -100, 100, "minus darkens the corners"), "grain": N(0, 0, 100),
}  # fmt: skip
ADJUST_ALIAS = {"temp": "temperature", "warmth": "temperature", "brightness": "exposure", "noise": "noise_reduction", "sharpness": "sharpen", "sharpening": "sharpen", "highlight": "highlights", "shadow": "shadows"}


@step("adjust", "light", "Lightroom-style sliders", ADJUST, alias=ADJUST_ALIAS)
def adjust(p: Pic, o: dict[str, Any]) -> str:
    v = {k: float(x) for k, x in o.items() if x}
    if not v:
        raise UserError("adjust: every slider is 0", f"Set one of {', '.join(ADJUST)}")
    if v.get("noise_reduction"):
        noise(p, v["noise_reduction"], None)
    basic = {k: v[k] for k in ("temperature", "tint", "exposure", "contrast", "highlights", "shadows", "whites", "blacks", "vibrance", "saturation") if k in v}
    if "dehaze" in v:
        p.fx("dehaze", amount=v["dehaze"] / 100 * 0.8)
    if basic:
        p.fx("basic_correction", **basic)
    if "clarity" in v:
        p.fx("clarity", amount=v["clarity"] / 100 * 0.75)
    if "texture" in v:
        p.fx("texture", amount=v["texture"] / 100 * 0.8)
    if "sharpen" in v:
        sharp(p, v["sharpen"], None, 40)
    if "vignette" in v:
        a = -v["vignette"] / 100 * 0.62
        p.fx("vignette", amount=a, size=0.45, softness=1.0, roundness=0.35)
    if "grain" in v:
        p.fx("film_grain", amount=v["grain"] / 100 * 0.7, size=1.6, fps=0)
    return _fmt(v)


def noise(p: Pic, amount: float, color: float | None) -> None:
    c = max(amount, 45.0) if color is None else color
    p.fx("denoise", luma=amount / 100 * 0.95, color=c / 100, detail=0.32 - amount / 100 * 0.2)


def sharp(p: Pic, amount: float, radius: float | None, masking: float) -> float:
    r = radius if radius is not None else float(np.clip(1.0 * math.sqrt(max(p.k, 0.3)), 0.7, 2.2))
    p.fx("smart_sharpen", amount=amount / 100 * 0.95, radius=r / p.k, masking=masking / 100)
    return r


def _curve(pts: Any, where: str) -> list[list[float]] | None:
    if pts is None:
        return None
    try:
        q = [[float(a), float(b)] for a, b in pts]
    except (TypeError, ValueError):
        raise UserError(f"{where}: a curve is a list of [in, out] points, got {pts!r}") from None
    if len(q) < 2:
        raise UserError(f"{where}: a curve needs at least 2 points", "For example [[0, 0], [0.25, 0.2], [0.75, 0.8], [1, 1]]")
    if max(max(a, b) for a, b in q) > 1.0:
        q = [[a / 255, b / 255] for a, b in q]
    q.sort()
    if len({a for a, _ in q}) != len(q):
        raise UserError(f"{where}: two points share the same input value")
    return q


CURVES = {
    "medium_contrast": [[0, 0], [0.25, 0.215], [0.5, 0.5], [0.75, 0.785], [1, 1]], "strong_contrast": [[0, 0], [0.25, 0.18], [0.5, 0.5], [0.75, 0.82], [1, 1]],
    "matte": [[0, 0.07], [0.25, 0.25], [0.75, 0.77], [1, 0.96]], "brighten": [[0, 0], [0.5, 0.58], [1, 1]], "darken": [[0, 0], [0.5, 0.42], [1, 1]],
}  # fmt: skip


@step("curves", "light", "Tone curves, points in 0..1 or 0..255", {
    "master": T("points"), "red": T("points"), "green": T("points"), "blue": T("points"), "luma": T("points", desc="brightness only, colours stay"),
    "preset": E(None, list(CURVES)), "amount": N(1, 0, 1),
}, alias={"r": "red", "g": "green", "b": "blue", "rgb": "master", "points": "master"})  # fmt: skip
def curves(p: Pic, o: dict[str, Any]) -> str:
    c = {k: _curve(o[k], f"curves.{k}") for k in ("master", "red", "green", "blue", "luma")}
    if o["preset"]:
        c["master"] = c["master"] or CURVES[o["preset"]]
    c = {k: v for k, v in c.items() if v}
    if not c:
        raise UserError("curves needs points for master, red, green, blue or luma, or a preset", f"Presets: {', '.join(CURVES)}")
    p.todo.append(Effect(type="curves", params={"amount": o["amount"], **c}))
    return f"curve on {', '.join(c)}"


@step("levels", "light", "Black point, white point, gamma; values in 0..1 or 0..255", {
    "black": N(0, 0, 254), "white": N(1, 0.01, 255), "gamma": N(1, 0.1, 9.99, "above 1 brightens"), "out_black": N(0, 0, 254), "out_white": N(1, 0, 255),
    "auto": T("bool", False, desc="stretch to the darkest and brightest pixels"), "per_channel": T("bool", False, desc="with auto: also removes a cast"), "clip": N(0.1, 0, 5, "percent ignored at each end"),
})  # fmt: skip
def levels(p: Pic, o: dict[str, Any]) -> str:
    if o["auto"]:
        s = p.small(900)
        lo, hi = o["clip"], 100 - o["clip"]
        if o["per_channel"]:
            v = {}
            for i, n in enumerate(("red", "green", "blue")):
                a, b = np.percentile(s[..., i], [lo, hi])
                v |= {f"{n}_black": float(min(a, 0.4)), f"{n}_white": float(max(b, 0.6))}
            p.fx("levels", gamma=o["gamma"], **v)
            return "levels stretched per channel: " + ", ".join(f"{k} {x * 255:.0f}" for k, x in v.items())
        a, b = float(np.percentile(s.min(-1), lo)), float(np.percentile(s.max(-1), hi))
        o["black"], o["white"] = min(a, 0.4), max(b, 0.6)
    wide = max(o["black"], o["white"], o["out_black"], o["out_white"]) > 1
    f = lambda v: v / 255 if wide and v != 1 else v
    b, w, ob, ow = f(o["black"]), f(o["white"]), f(o["out_black"]), f(o["out_white"])
    if w - b < 0.02:
        raise UserError("levels: the white point must be above the black point")
    p.fx("levels", in_black=b, in_white=w, gamma=o["gamma"], out_black=ob, out_white=ow)
    return f"levels {b * 255:.0f} to {w * 255:.0f}, gamma {o['gamma']:g}"


COLORS8 = ("red", "orange", "yellow", "green", "aqua", "blue", "purple", "magenta")


@step("hsl", "colour", "Hue, saturation and luminance of eight colours: {\"green\": {\"hue\": 10, \"sat\": -30, \"lum\": 5}} or [h, s, l], each -100..100", {c: T("any") for c in COLORS8}, alias={"cyan": "aqua", "teal": "aqua", "violet": "purple", "pink": "magenta"})  # fmt: skip
def hsl(p: Pic, o: dict[str, Any]) -> str:
    v: dict[str, float] = {}
    for c in COLORS8:
        x = o[c]
        if x is None:
            continue
        if isinstance(x, (list, tuple)) and len(x) == 3:
            x = dict(zip(("hue", "sat", "lum"), x))
        if not isinstance(x, dict):
            raise UserError(f"hsl.{c}: use {{\"hue\": 0, \"sat\": 0, \"lum\": 0}} or [h, s, l], got {x!r}")
        for k, q in x.items():
            n = {"h": "hue", "s": "sat", "saturation": "sat", "l": "lum", "luminance": "lum"}.get(k, k)
            if n not in ("hue", "sat", "lum") or not isinstance(q, (int, float)) or abs(q) > 100:
                raise UserError(f"hsl.{c}.{k}: {q!r} is not valid", "Fields hue, sat, lum, each -100..100")
            v[f"{c}_{n}"] = float(q)
    if not v:
        raise UserError("hsl needs at least one colour", f"Colours: {', '.join(COLORS8)}")
    p.fx("hsl_mixer", **v)
    return ", ".join(f"{k.replace('_', ' ')} {x:+.0f}" for k, x in v.items())


@step("color_grade", "colour", "Tint shadows, midtones, highlights or everything. Each is a colour, or {\"hue\": 0..360, \"sat\": 0..100, \"lum\": -100..100, \"color\": \"#..\"}", {
    "shadows": T("any"), "midtones": T("any"), "highlights": T("any"), "global": T("any"), "blending": N(50, 0, 100), "balance": N(0, -100, 100, "plus favours highlights"),
})  # fmt: skip
def color_grade(p: Pic, o: dict[str, Any]) -> str:
    v: dict[str, float] = {}
    for part in ("shadows", "midtones", "highlights", "global"):
        x = o[part]
        if x is None:
            continue
        if isinstance(x, str) or (isinstance(x, (list, tuple)) and len(x) in (3, 4)):
            x = {"color": x}
        if not isinstance(x, dict) or set(x) - {"color", "hue", "sat", "lum", "saturation", "luminance"}:
            raise UserError(f"color_grade.{part}: got {x!r}", 'Use a colour such as "#2E5E7E", or {"hue": 210, "sat": 20, "lum": -5}')
        if x.get("color") is not None:
            h, s, _ = colorsys.rgb_to_hsv(*parse_color(x["color"])[:3])
            v |= {f"{part}_hue": h * 360, f"{part}_sat": s * 45}
        for k, n in (("hue", "hue"), ("sat", "sat"), ("saturation", "sat"), ("lum", "lum"), ("luminance", "lum")):
            if k in x:
                q = x[k]
                if isinstance(q, bool) or not isinstance(q, (int, float)):
                    raise UserError(f"color_grade.{part}.{k}: expected a number, got {q!r}")
                v[f"{part}_{n}"] = float(q)
    if not v:
        raise UserError("color_grade needs shadows, midtones, highlights or global")
    p.fx("color_grading", blending=o["blending"], balance=o["balance"], **v)
    return ", ".join(f"{k.replace('_', ' ')} {x:.0f}" for k, x in v.items())


@step("white_balance", "colour", "Remove or add a colour cast", {
    "mode": E(None, ["auto", "pick", "kelvin", "manual"]), "pick": T("point", desc="a spot that should be neutral grey"), "kelvin": N(None, 2000, 20000, "as in Lightroom: higher is warmer, 6500 leaves it"),
    "temperature": N(0, -100, 100), "tint": N(0, -100, 100), "strength": N(1, 0, 1),
})  # fmt: skip
def white_balance(p: Pic, o: dict[str, Any]) -> str:
    mode = o["mode"] or ("pick" if o["pick"] else "kelvin" if o["kelvin"] else "manual" if o["temperature"] or o["tint"] else "auto")
    extra = {"temperature": o["temperature"], "tint": o["tint"]}
    if mode == "pick":
        if not o["pick"]:
            raise UserError("white_balance: mode pick needs 'pick': [x, y]")
        c = see.sample(p, o["pick"])
        if c.max() > 0.985 or c.max() < 0.03:
            raise UserError(f"The picked spot is {'blown out' if c.max() > 0.5 else 'black'} ({to_hex((float(c[0]), float(c[1]), float(c[2]), 1.0))}), so it says nothing about the light", "Pick a mid grey or an off-white area")
        p.fx("white_balance", neutral_point=[float(x) for x in c], strength=o["strength"], **extra)
        n, mag = cast_name(lin(c) / float(luma(lin(c))))
        return f"picked {to_hex((float(c[0]), float(c[1]), float(c[2]), 1.0))} as neutral, {n} cast of {mag:.1f} removed"
    if mode == "kelvin":
        t = (153.846 - 1e6 / (o["kelvin"] or 6500)) / 95 * 100
        c2 = float(np.clip(t, -100, 100))
        p.fx("white_balance", temperature=c2, tint=o["tint"], strength=0)
        return f"{o['kelvin'] or 6500:.0f} K, temperature {c2:+.0f}" + (" (the limit)" if c2 != t else "")
    if mode == "manual":
        p.fx("white_balance", strength=0, **extra)
        return _fmt(extra)
    c, sure = neutral(p.small(500))
    n, mag = cast_name(c)
    if mag < 0.4:
        return "no colour cast found"
    p.fx("white_balance", neutral_point=_as_color(c), strength=o["strength"] * max(0.5, sure), **extra)
    return f"{n} cast of {mag:.1f} reduced by {o['strength'] * max(0.5, sure) * 100:.0f}%" + ("" if sure > 0.4 else " (few neutral areas, so this is a guess: check it or use pick)")


BW = {
    "neutral": (45, 65, 42, 58, 20, 75), "red_filter": (105, 95, 25, -5, -25, 60), "orange_filter": (90, 90, 35, 10, -8, 65), "yellow_filter": (60, 95, 60, 35, -2, 50), "green_filter": (15, 70, 85, 60, 5, 20),
    "blue_filter": (0, 15, 30, 95, 110, 60), "portrait": (70, 80, 40, 45, 15, 80),
}  # fmt: skip


@step("black_white", "colour", "Monochrome with control over how bright each colour becomes", {
    "mix": E("neutral", list(BW)), "contrast": N(15, -100, 100), "tone": T("color", desc="tint such as sepia #B08D5B"), "tone_amount": N(0.5, 0, 1), "reds": N(None, -200, 300), "yellows": N(None, -200, 300),
    "greens": N(None, -200, 300), "cyans": N(None, -200, 300), "blues": N(None, -200, 300), "magentas": N(None, -200, 300),
}, alias={"filter": "mix", "tint": "tone"})  # fmt: skip
def black_white(p: Pic, o: dict[str, Any]) -> str:
    names = ("reds", "yellows", "greens", "cyans", "blues", "magentas")
    v = {n: (o[n] if o[n] is not None else d) for n, d in zip(names, BW[o["mix"]])}
    p.fx("black_white", contrast=o["contrast"] / 100, tint=o["tone"] or "#B08D5B", tint_amount=o["tone_amount"] if o["tone"] else 0, **v)
    return f"black and white, {o['mix'].replace('_', ' ')} mix" + (", toned" if o["tone"] else "")


@step("look", "colour", "A film look or a .cube file (catalog kind=\"luts\")", {"name": T("str", REQUIRED), "amount": N(1, 0, 1)}, alias={"id": "name", "lut": "name"})  # fmt: skip
def look(p: Pic, o: dict[str, Any]) -> str:
    from ..library.luts import lut_table

    lut_table(o["name"])
    p.fx("lut", lut=o["name"], amount=o["amount"])
    return f"look {o['name']} at {o['amount'] * 100:.0f}%"


@step("effect", "effect", "Any effect from catalog kind=\"effects\"", {"type": T("str", REQUIRED), "params": T("obj", {}), "mix": N(1, 0, 1)}, alias={"id": "type", "name": "type", "amount": "mix"})  # fmt: skip
def effect(p: Pic, o: dict[str, Any]) -> str:
    from ..render.registry import registry, resolve_params

    s = registry().get("effect", o["type"])
    if s.raw.get("time"):
        raise UserError(f"{s.id} works over time and does nothing on a photo")
    resolve_params(s, o["params"])
    if s.expand and p.a[..., 3].min() < 0.5:
        from .compose import grow

        grow(p, s, o["params"])
    p.todo.append(Effect(type=o["type"], mix=o["mix"], params={k: _file(v) for k, v in o["params"].items()}))
    return s.name


def _file(v: Any) -> Any:
    return str(Path(v).expanduser()) if isinstance(v, str) and v.startswith("~") else v


@step("denoise", "detail", "Noise reduction", {"amount": N(50, 0, 100), "color": N(None, 0, 100, "colour noise; default follows amount"), "auto": T("bool", False, desc="measure the noise and choose")})
def denoise(p: Pic, o: dict[str, Any]) -> str:
    s = grain_level(p)
    a = float(np.clip((s - 0.004) * 2600, 0, 85)) if o["auto"] else o["amount"]
    if a < 3 and not o["color"]:
        return f"noise {s * 255:.1f} of 255 is too low to matter, nothing done"
    if s > 0.02 and a > 40:  # strong noise: average over similar patches first, the shader cleans up
        nlm(p, s, a / 100)
        a *= 0.45
    noise(p, a, o["color"])
    b = grain_level(p)
    return f"noise from {s * 255:.1f} to {b * 255:.1f} (of 255)"


def grain_level(p: Pic) -> float:
    """Noise standard deviation in flat areas, 0..1."""
    a = p.a
    c = a[max(0, p.h // 2 - 900) : p.h // 2 + 900, max(0, p.w // 2 - 900) : p.w // 2 + 900]
    y = luma(np.clip(c, 0, 1))
    k = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], np.float32) / 6
    d = np.abs(cv2.filter2D(y, -1, k))[2:-2, 2:-2]
    if d.size < 64:
        return 0.0
    tiles = [np.median(d[i : i + 24, j : j + 24]) for i in range(0, d.shape[0] - 23, 24) for j in range(0, d.shape[1] - 23, 24)] or [np.median(d)]
    return float(np.percentile(tiles, 30) * 1.4826)


def nlm(p: Pic, sigma: float, strength: float) -> None:
    ycc = cv2.cvtColor(np.clip(p.a[..., :3], 0, 1), cv2.COLOR_RGB2YCrCb)
    u = (ycc * 255 + 0.5).astype(np.uint8)
    h = float(sigma * 255 * (0.55 + 0.6 * strength))
    y = cv2.fastNlMeansDenoising(u[..., 0], None, h, 5, 15).astype(np.float32) / 255
    f = 2
    small = cv2.resize(u[..., 1:], (max(1, p.w // f), max(1, p.h // f)), interpolation=cv2.INTER_AREA)
    ch = [cv2.resize(cv2.fastNlMeansDenoising(small[..., i], None, h * 0.9, 5, 21).astype(np.float32) / 255, (p.w, p.h), interpolation=cv2.INTER_CUBIC) for i in range(2)]
    keep = 0.16 * (1 - strength * 0.6)
    out = cv2.cvtColor(np.dstack([y * (1 - keep) + ycc[..., 0] * keep, *ch]).astype(np.float32), cv2.COLOR_YCrCb2RGB)
    p.tone(np.maximum(out, 0))


@step("sharpen", "detail", "Sharpening that leaves flat areas alone", {"amount": N(60, 0, 200), "radius": N(None, 0.3, 10, "real pixels; default fits the picture"), "masking": N(40, 0, 100, "higher touches only strong edges")})
def sharpen(p: Pic, o: dict[str, Any]) -> str:
    r = sharp(p, o["amount"], o["radius"], o["masking"])
    return f"sharpened {o['amount']:.0f} at {r:.1f} px"


@step("blur", "detail", "Blur everything (for the background only use 'background' or 'lens_blur')", {"radius": N(20, 0, 500), "type": E("gaussian", ["gaussian", "motion", "radial", "zoom", "surface", "pixelate"]), "angle": N(0, -360, 360), "center": T("point")})
def blur(p: Pic, o: dict[str, Any]) -> str:
    r, t = o["radius"], o["type"]
    c = (p.points([o["center"] or [0.5, 0.5]])[0] / [p.w, p.h]).tolist()
    if t == "gaussian":
        p.fx("gaussian_blur", radius=r)
    elif t == "surface":
        p.fx("surface_blur", radius=r)
    elif t == "pixelate":
        z = max(2, round(r * p.k))
        s = cv2.resize(p.a, (max(1, round(p.w / z)), max(1, round(p.h / z))), interpolation=cv2.INTER_AREA)
        p.a = cv2.resize(s, (p.w, p.h), interpolation=cv2.INTER_NEAREST)
    else:
        from ..render.registry import registry

        s2 = registry().get("effect", {"motion": "directional_blur", "radial": "radial_blur", "zoom": "zoom_blur"}[t])
        v: dict[str, Any] = {}
        for n, q in s2.params.items():
            if n in ("radius", "length", "distance", "amount", "strength"):
                v[n] = r if q.get("unit") == "px" else min(q.get("max", 1), r / 100 * q.get("max", 1))
                break
        if "angle" in s2.params and t == "motion":
            v["angle"] = o["angle"]
        if "center" in s2.params:
            v["center"] = c
        p.fx(s2.id, **v)
    return f"{t} blur, {r:g} px"


@step("dodge_burn", "retouch", "Lighten and darken like a darkroom print", {
    "sculpt": N(0, 0, 1.5, "deepens the form that is already there"), "shadows": N(0, -2, 2, "stops"), "midtones": N(0, -2, 2), "highlights": N(0, -2, 2),
    "dodge": T("list", desc="[[x, y, radius, stops], ...]"), "burn": T("list", desc="[[x, y, radius, stops], ...]"),
})  # fmt: skip
def dodge_burn(p: Pic, o: dict[str, Any]) -> str:
    v = {k: o[k] for k in ("sculpt", "shadows", "midtones", "highlights")}
    said = []
    if any(v.values()):
        p.fx("dodge_burn", **v)
        said.append(_fmt(v) or f"sculpt {v['sculpt']:g}")
    ev = np.zeros((p.h, p.w), np.float32)
    n = 0
    for name, sign in (("dodge", 1), ("burn", -1)):
        for s in o[name] or []:
            if not isinstance(s, (list, tuple)) or len(s) < 3:
                raise UserError(f"dodge_burn.{name}: expected [x, y, radius, stops], got {s!r}")
            q = p.points([s[:2]])[0]
            r = s[2] * min(p.w, p.h) if s[2] <= 1 else s[2]
            ev += sign * float(s[3] if len(s) > 3 else 0.35) * see.ellipse(p, q[0], q[1], r, r, 0.95)
            n += 1
    if n:
        y = np.clip(luma(p.a), 0, 1)
        ev *= 0.35 + 0.65 * smooth(y, 0.02, 0.2) * (1 - smooth(y, 0.85, 1.0))
        p.tone(srgb(lin(p.a[..., :3]) * np.exp2(ev)[..., None]))
        said.append(f"{n} spot{'s' * (n != 1)}")
    if not said:
        raise UserError("dodge_burn needs sculpt, shadows, midtones, highlights, dodge or burn")
    return ", ".join(said)


SAFE_GROUPS = ("light", "colour", "detail", "effect", "retouch")


@step("local", "mask", "Any light, colour or effect change inside a selection", {
    "mask": T("any", REQUIRED, desc="see Masks"), "edits": T("list", [], desc="nested steps"), "adjust": T("obj", {}, desc="adjust sliders; they can also stand directly in the step"),
    "effect": T("any", desc="effect id or {type, params}"), "invert": T("bool", False), "feather": N(0, 0, 1000), "strength": N(1, 0, 1), "show_mask": T("bool", False, desc="red overlay, for checking"),
}, open=lambda k: k in ADJUST or k in ADJUST_ALIAS)  # fmt: skip
def local(p: Pic, o: dict[str, Any]) -> str:
    m, how = see.select(p, o["mask"], "local.mask")
    if o["feather"]:
        m = gauss(m, o["feather"] * p.k / 2)
    if o["invert"]:
        m, how = 1 - m, f"everything except {how}"
    cover = float(m.mean())
    if o["show_mask"]:
        p.tone(p.a[..., :3] * (1 - 0.55 * m[..., None]) + np.array([1.0, 0.1, 0.1], np.float32) * 0.55 * m[..., None])
        return f"showing {how}, {cover * 100:.0f}% of the picture"
    if cover < 0.0005:
        raise UserError(f"local: the mask ({how}) selects nothing")
    todo = list(o["edits"])
    sliders = {ADJUST_ALIAS.get(k, k): v for k, v in o.items() if k in ADJUST or k in ADJUST_ALIAS} | o["adjust"]
    if sliders:
        todo.insert(0, {"do": "adjust", **sliders})
    if o["effect"] is not None:
        todo.append({"do": "effect", **(o["effect"] if isinstance(o["effect"], dict) else {"type": o["effect"]})})
    if not todo:
        raise UserError("local needs something to do inside the mask", 'Add sliders ("exposure": 0.4), "effect" or "edits"')
    q = Pic(p.eng, p.a, p.path, memo=dict(p.memo), space=p.space)
    said = []
    for i, e in enumerate(todo):
        s, v = check(e, f"local.edits[{i}]")
        if s.group not in SAFE_GROUPS:
            raise UserError(f"local: {s.id} changes the whole picture and cannot be limited by a mask", f"Usable: {', '.join(sorted(x for x, y in _steps().items() if y.group in SAFE_GROUPS))}")
        said.append(s.fn(q, v))
    b = q.a
    if b.shape != p.a.shape:
        raise UserError("local: a nested step changed the size of the picture")
    p.tone(p.a[..., :3] + (b[..., :3] - p.a[..., :3]) * (m * o["strength"])[..., None])
    return f"{'; '.join(said)} on {how}, {cover * 100:.0f}% of the picture"


def _steps() -> dict[str, Any]:
    from .schema import STEPS

    return STEPS


@step("colour_match", "colour", "Take over the colours of a reference picture", {"reference": T("str", REQUIRED, desc="path"), "amount": N(0.8, 0, 1), "tone": T("bool", True, desc="also match brightness and contrast")}, alias={"image": "reference", "path": "reference"})  # fmt: skip
def colour_match(p: Pic, o: dict[str, Any]) -> str:
    from .files import read

    ref = read(p.eng, Path(o["reference"]).expanduser(), space=p.space).small(500)
    a, b = oklab(p.small(500)).reshape(-1, 3), oklab(ref).reshape(-1, 3)
    ma, mb = a.mean(0), b.mean(0)
    # colour: the linear map that turns one spread into the other with the least change (Monge-Kantorovich)
    ca, cb = np.cov(a[:, 1:].T) + np.eye(2) * 2e-5, np.cov(b[:, 1:].T) + np.eye(2) * 2e-5

    def root(m: np.ndarray) -> np.ndarray:
        w, v = np.linalg.eigh(m)
        return v @ np.diag(np.sqrt(np.maximum(w, 1e-9))) @ v.T

    ra = root(ca)
    ri = np.linalg.inv(ra)
    m = ri @ root(ra @ cb @ ra) @ ri
    w, v = np.linalg.eigh(m)
    m = v @ np.diag(np.clip(w, 0.45, 1.7)) @ v.T
    lab = oklab(np.clip(p.a[..., :3], 0, None))
    L = lab[..., 0]
    out = np.empty_like(lab)
    if o["tone"]:
        qs = np.linspace(1, 99, 15)
        x, y = np.percentile(a[:, 0], qs), np.percentile(b[:, 0], qs)
        x, y = np.concatenate([[0], x, [1.0]]), np.concatenate([[0], 0.35 * x + 0.65 * y, [1.0]])
        x = np.maximum.accumulate(x + np.arange(len(x)) * 1e-5)
        out[..., 0] = np.interp(L, x, np.maximum.accumulate(y)) + np.maximum(L - 1, 0)
    else:
        out[..., 0] = L
    fade = (smooth(L, 0.02, 0.2) * (1 - 0.6 * smooth(L, 0.88, 1.0)))[..., None]
    out[..., 1:] = lab[..., 1:] + ((lab[..., 1:] - ma[1:]) @ m.T.astype(np.float32) + mb[1:] - lab[..., 1:]) * fade
    d = (mb - ma) * 100
    p.tone(p.a[..., :3] + (unoklab(out.astype(np.float32)) - p.a[..., :3]) * o["amount"])
    return f"matched to {Path(o['reference']).name}: average moved {d[0] if o['tone'] else 0:+.1f} in brightness, {math.hypot(d[1], d[2]):.1f} in colour, at {o['amount'] * 100:.0f}%"
