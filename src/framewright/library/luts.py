"""Looks and LUT files: built-in looks baked from short recipes, .cube and .3dl reading, .cube writing.

A table is float32 [n, n, n, 3], indexed [blue][green][red], values gamma-encoded Rec.709 in and out.

Recipe keys (all optional, applied in this order):
  ev           stops                          temp, tint   -100..100, warm / magenta are plus
  mix          3x3 channel matrix (rows R, G, B)
  gamma        midtones, above 1 is brighter  con, pivot   contrast -1..1 around a pivot
  toe          0..1 softer, lifted shadows    shoulder     0..1 softer highlights
  curve, r, g, b   [(x, y), ...] tone curves
  bw           (red, yellow, green, cyan, blue, magenta) brightness in percent: makes the look monochrome
  hue          {"green": (hue, sat, lum), ...} -100..100 for the eight Lightroom colour ranges
  teal         0..1 pulls colours onto the teal / orange axis
  sat, vib     saturation factor, vibrance -1..1; sat_lo, sat_hi  saturation factor in shadows / highlights
  dens         0..1 film density: strong colours get deeper
  lo, mid, hi  (colour, amount) toning of shadows, midtones, highlights
  black, white output levels, black may be a colour (tinted fade)
  duo          2 or 3 colours: replaces all colour by a gradient
  skin         0..1 how firmly skin is kept believable (default 0.92, creative looks 0)
"""

from __future__ import annotations

import difflib
import threading
from collections.abc import Callable, Hashable
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import NDArray

from ..core.color import parse_color
from ..core.errors import UserError

if TYPE_CHECKING:
    from ..core.model import Clip, Effect, Project
    from ..render.compositor import Renderer

A = NDArray[np.floating[Any]]
Pts = list[tuple[float, float]]
SIZE = 33
MAX_SIZE = 129
LUMA = np.array([0.2126, 0.7152, 0.0722], np.float32)

# ---------------------------------------------------------------- colour maths (mirrors shaders/core/common.glsl)


def _lin(c: A) -> A:
    a = np.abs(c)
    return np.sign(c) * np.where(a <= 0.04045, a / 12.92, ((a + 0.055) / 1.055) ** 2.4)


def _srgb(c: A) -> A:
    a = np.abs(c)
    return np.sign(c) * np.where(a <= 0.0031308, a * 12.92, 1.055 * a ** (1 / 2.4) - 0.055)


_M1 = np.array(
    [
        [0.4122214708, 0.5363325363, 0.0514459929],
        [0.2119034982, 0.6806995451, 0.1073969566],
        [0.0883024619, 0.2817188376, 0.6299787005],
    ]
)
_M2 = np.array(
    [
        [0.2104542553, 0.7936177850, -0.0040720468],
        [1.9779984951, -2.4285922050, 0.4505937099],
        [0.0259040371, 0.7827717662, -0.8086757660],
    ]
)
_M1I, _M2I = np.linalg.inv(_M1), np.linalg.inv(_M2)


def _lab(c: A) -> A:
    return np.cbrt(_lin(c) @ _M1.T) @ _M2.T


def _fit(lin: A) -> A:
    """Pull out-of-range colours towards their own grey instead of clipping one channel."""
    y = np.clip(lin @ LUMA, 0, None)[..., None]
    lo = lin.min(-1, keepdims=True)
    lin = np.where(lo < 0, y + (lin - y) * (y / (y - lo + 1e-6)), lin)
    hi = lin.max(-1, keepdims=True)
    return np.where((hi > 1) & (hi > y), y + (lin - y) * (np.clip(1 - y, 0, None) / np.maximum(hi - y, 1e-6)), lin)


def _unlab(o: A) -> A:
    return _srgb(_fit((o @ _M2I.T) ** 3 @ _M1I.T))


def _ss(a: float, b: float, x: A) -> A:
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def _hex(c: str) -> A:
    return np.array(parse_color(c)[:3], np.float32)


_BRAD = np.array([[0.8951, 0.2664, -0.1614], [-0.7502, 1.7135, 0.0367], [0.0389, -0.0685, 1.0296]])
_RGB_XYZ = np.array([[0.4123908, 0.3575843, 0.1804808], [0.2126390, 0.7151687, 0.0721923], [0.0193308, 0.1191948, 0.9505322]])
_LMS = _BRAD @ _RGB_XYZ


def _daylight(mired: float, tint: float) -> A:
    t = 1e6 / min(max(mired, 40.0), 250.0)
    if t <= 7000:
        x = 0.244063 + 99.11 / t + 2.9678e6 / t**2 - 4.607e9 / t**3
    else:
        x = 0.23704 + 247.48 / t + 1.9018e6 / t**2 - 2.0064e9 / t**3
    y = -3 * x * x + 2.87 * x - 0.275
    x, y = x + tint * 0.012, y - tint * 0.034
    return _BRAD @ np.array([x / y, 1.0, (1 - x - y) / y])


def _wb(lin: A, temp: float, tint: float) -> A:
    k = _daylight(153.8 + temp * 0.95, tint * 0.01) / _daylight(153.8, 0.0)
    return lin @ (np.linalg.inv(_LMS) @ np.diag(k) @ _LMS).T


def _contrast(x: A, k: float, p: float) -> A:
    if k <= 0:
        return p + (x - p) * (1 + k)
    g = 2 ** (k * 1.3)
    lo = p * (np.clip(x, 0, None) / p) ** g
    hi = 1 - (1 - p) * (np.clip(1 - x, 0, None) / (1 - p)) ** g
    return np.where(x > 1, x, np.where(x < p, lo, hi))


def _curve(x: A, pts: Pts) -> A:
    from scipy.interpolate import PchipInterpolator

    xs, ys = zip(*sorted(pts))
    return PchipInterpolator(xs, ys)(np.clip(x, xs[0], xs[-1]))


def _skin(o: A) -> A:
    h, c = np.degrees(np.arctan2(o[..., 2], o[..., 1])), np.hypot(o[..., 1], o[..., 2])
    return _ss(12, 34, h) * (1 - _ss(72, 92, h)) * _ss(0.01, 0.034, c) * (1 - _ss(0.15, 0.23, c)) * _ss(0.05, 0.2, o[..., 0])


BANDS = {"red": 0, "orange": 28, "yellow": 58, "green": 115, "aqua": 180, "blue": 235, "purple": 272, "magenta": 312}


def _hsv_hue(c: A) -> A:
    mx, mn = c.max(-1), c.min(-1)
    d = np.maximum(mx - mn, 1e-6)
    r, g, b = c[..., 0], c[..., 1], c[..., 2]
    h = np.where(mx == r, ((g - b) / d) % 6, np.where(mx == g, (b - r) / d + 2, (r - g) / d + 4))
    return h * 60


# ---------------------------------------------------------------- recipe -> table


def grade(c: A, r: dict[str, Any], creative: bool = False) -> A:
    """Apply a recipe to gamma-encoded RGB of any shape [..., 3]."""
    src = _lab(c)
    lin = _lin(c) * 2 ** r.get("ev", 0.0)
    if r.get("temp") or r.get("tint"):
        lin = _wb(lin, r.get("temp", 0.0), r.get("tint", 0.0))
    if "mix" in r:
        lin = lin @ np.array(r["mix"], np.float64).T
    x = _srgb(_fit(lin))
    if "gamma" in r:
        x = np.clip(x, 0, None) ** (1 / r["gamma"])
    x = _contrast(x, r.get("con", 0.0), r.get("pivot", 0.43))
    if t := r.get("toe", 0.0):
        x = x + t * 0.09 * np.clip(1 - x / 0.45, 0, 1) ** 2
    if s := r.get("shoulder", 0.0):
        k = 0.62
        over = k + (1 - k) * 0.93 * (1 - np.exp(-(np.maximum(x, k) - k) / (1 - k) * 1.35)) / (1 - np.exp(-1.35))
        x = np.where(x > k, x + (over - x) * s, x)
    if "curve" in r:
        x = _curve(x, r["curve"])
    for i, ch in enumerate("rgb"):
        if ch in r:
            x = np.concatenate([x[..., :i], _curve(x[..., i : i + 1], r[ch]), x[..., i + 1 :]], -1)
    if "bw" in r:
        x = np.clip(x, 0, None)
        m = x.min(-1)
        d = x - m[..., None]
        yy, cy, mg = np.minimum(d[..., 0], d[..., 1]), np.minimum(d[..., 1], d[..., 2]), np.minimum(d[..., 0], d[..., 2])
        w = [q / 100 for q in r["bw"]]
        v = (
            m
            + (d[..., 0] - yy - mg) * w[0]
            + yy * w[1]
            + (d[..., 1] - yy - cy) * w[2]
            + cy * w[3]
            + (d[..., 2] - cy - mg) * w[4]
            + mg * w[5]
        )
        x = np.repeat(np.clip(v, 0, 1)[..., None], 3, -1)
    o = _lab(x)
    L, C = np.clip(o[..., 0], 0, 1), np.hypot(o[..., 1], o[..., 2])
    ab = o[..., 1:]
    skin = _skin(src)

    if "hue" in r:
        h = _hsv_hue(np.clip(x, 0, None))
        nodes = [*BANDS.values(), 360]
        adj = np.zeros((*h.shape, 3))
        vals = [np.array(r["hue"].get(n, (0, 0, 0)), float) / 100 for n in BANDS]
        vals.append(vals[0])
        for i in range(8):
            t = np.clip((h - nodes[i]) / (nodes[i + 1] - nodes[i]), 0, 1)
            t = (t * t * (3 - 2 * t))[..., None]
            adj = np.where(((h >= nodes[i]) & (h <= nodes[i + 1]))[..., None], vals[i] * (1 - t) + vals[i + 1] * t, adj)
        w = _ss(0.01, 0.05, C)
        ab = _rot(ab, np.radians(adj[..., 0] * 34 * w)) * np.clip(1 + adj[..., 1] * w, 0, None)[..., None]
        L = L * 2 ** (adj[..., 2] * _ss(0.01, 0.12, C) * 0.5)
    if t := r.get("teal", 0.0):
        C = np.hypot(ab[..., 0], ab[..., 1])
        warm, cool = (np.array([np.cos(np.radians(a)), np.sin(np.radians(a))]) for a in (57.0, 212.0))
        s = (ab @ warm) / np.maximum(C, 1e-5)
        m = _ss(-0.35, 0.45, s)[..., None]
        ab = ab + ((cool * (1 - m) + warm * m) * C[..., None] - ab) * (t * 0.75 * (1 - 0.5 * skin))[..., None]
    C = np.hypot(ab[..., 0], ab[..., 1])
    k = np.full_like(C, r.get("sat", 1.0))
    if v := r.get("vib", 0.0):
        k = k * (1 + v * (1.15 * (1 - _ss(0.02, 0.25, C)) if v > 0 else 0.85 * (1 - 0.6 * _ss(0.04, 0.25, C))) * (1 - 0.7 * skin))
    k = k * (1 + (r.get("sat_lo", 1.0) - 1) * (1 - _ss(0.15, 0.55, L))) * (1 + (r.get("sat_hi", 1.0) - 1) * _ss(0.6, 0.95, L))
    if d := r.get("dens", 0.0):
        L = L - d * C * k * 0.42 * (1 - 0.5 * skin)
        k = k * (1 + 0.15 * d)
    ab = ab * k[..., None]
    lo = (1 - _ss(0.05, 0.62, L)) * _ss(0.0, 0.2, L)
    hi = _ss(0.45, 0.95, L) * (1 - 0.6 * _ss(0.9, 1.0, L))
    md = np.clip(1 - np.abs(L - 0.52) / 0.38, 0, 1)
    for key, w in (("lo", lo), ("mid", md), ("hi", hi)):
        if key in r:
            col, amt = r[key]
            ab = ab + _lab(_hex(col))[1:] * (w * amt * 0.62)[..., None]
    o = np.concatenate([L[..., None], ab], -1)
    guard = r.get("skin", 0.0 if creative or "bw" in r or "duo" in r else 0.92)
    if guard:
        o = _keep_skin(o, src, skin * guard)
    x = _unlab(o)
    if "duo" in r:
        cols = [_lab(_hex(q)) for q in r["duo"]]
        y = np.clip(x @ LUMA, 0, 1)
        g = np.stack([np.interp(y, np.linspace(0, 1, len(cols)), [q[i] for q in cols]) for i in range(3)], -1)
        x = _unlab(g)
    black = r.get("black", 0.0)
    b = _hex(black) if isinstance(black, str) else np.full(3, black, np.float32)
    w = r.get("white", 1.0)
    x = b + np.clip(x, 0, 1) * ((_hex(w) if isinstance(w, str) else w) - b)
    return np.clip(x, 0, 1)


def _rot(ab: A, a: A) -> A:
    c, s = np.cos(a), np.sin(a)
    return np.stack([ab[..., 0] * c - ab[..., 1] * s, ab[..., 0] * s + ab[..., 1] * c], -1)


def _keep_skin(o: A, src: A, k: A) -> A:
    """Skin may shift with the look, but not turn green, magenta or neon."""
    h, c = np.degrees(np.arctan2(o[..., 2], o[..., 1])), np.hypot(o[..., 1], o[..., 2])
    c0 = np.hypot(src[..., 1], src[..., 2])
    # A tone opposite to skin first loses its colour, then takes the nearest skin hue
    near = np.radians(np.where(np.abs((h - 55 + 180) % 360 - 180) < 100, np.clip(h, 38, 70), 52))
    c2 = np.clip(c * np.clip(np.cos(np.radians(h) - near), 0, 1), c0 * 0.6, c0 * 1.3 + 0.004)
    good = np.stack([np.cos(near) * c2, np.sin(near) * c2], -1)
    ab = o[..., 1:] + (good - o[..., 1:]) * k[..., None]
    return np.concatenate([o[..., :1], ab], -1)


def bake(recipe: dict[str, Any], size: int = SIZE, creative: bool = False) -> A:
    g = np.linspace(0, 1, size)
    b, gr, r = np.meshgrid(g, g, g, indexing="ij")
    return grade(np.stack([r, gr, b], -1), recipe, creative).astype(np.float32)


# ---------------------------------------------------------------- the looks

LOOKS: dict[str, dict[str, Any]] = {}


def _cat(category: str) -> Callable[..., None]:
    def add(lid: str, name: str, desc: str, tags: str = "", **recipe: Any) -> None:
        LOOKS[lid] = {"name": name, "category": category, "desc": desc, "tags": tags, "recipe": recipe}

    return add


# fmt: off
_ = _cat("cinematic")
_("teal_and_orange", "Teal & Orange", "Warm skin against teal shadows", "blockbuster hollywood action", teal=0.75, con=0.25, lo=("#0F6E7C", 0.45), hi=("#F0B070", 0.3), sat=1.05, shoulder=0.4)
_("clean_cinema", "Clean Cinema", "Neutral digital-cinema grade with soft highlights", "neutral natural film commercial", con=0.2, shoulder=0.7, toe=0.15, dens=0.35, sat=0.98, temp=4)
_("modern_blockbuster", "Modern Blockbuster", "Steel-blue shadows, controlled colour, strong contrast", "superhero action trailer", con=0.38, lo=("#2A5C86", 0.4), sat=0.86, vib=0.1, shoulder=0.55, dens=0.45, hue={"green": (20, -35, -15), "yellow": (-10, -20, 0)})
_("indie_drama", "Indie Drama", "Low contrast, muted greens, quiet warmth", "arthouse festival soft", con=0.05, toe=0.6, shoulder=0.6, sat=0.82, hue={"green": (22, -40, -8), "blue": (-15, -25, 0)}, hi=("#EBCF9E", 0.25), lo=("#3C5C58", 0.2), black=0.025)
_("epic_fantasy", "Epic Fantasy", "Golden light and deep green-blue shade", "adventure kingdom saga", con=0.3, temp=10, hi=("#F2C068", 0.4), lo=("#22525A", 0.45), dens=0.5, sat=1.02, shoulder=0.5)
_("scifi_cold", "Cold Sci-Fi", "Cyan-blue world with clean, pale skin", "space future technology", temp=-24, con=0.3, lo=("#0E5C7C", 0.5), sat=0.82, hue={"orange": (0, -8, 6)}, shoulder=0.4)
_("wasteland", "Wasteland", "Burnt orange land under a teal sky", "desert apocalypse road", temp=24, con=0.42, teal=0.8, sat=1.12, hi=("#F2A24C", 0.4), lo=("#1F5F66", 0.35), dens=0.4)
_("nordic_noir", "Nordic Noir", "Cool, grey and restrained", "scandinavian crime thriller", temp=-16, sat=0.62, con=0.2, lo=("#35506A", 0.4), shoulder=0.5, black=0.02)
_("courtroom", "Prestige Drama", "Tobacco warmth with olive shadows", "period political series", temp=12, tint=-5, con=0.24, sat=0.86, dens=0.45, lo=("#4A4A28", 0.45), hi=("#EBCB95", 0.3), shoulder=0.6)
_("spy_thriller", "Spy Thriller", "Cyan steel with green-tinted mids", "action agent tense", temp=-10, tint=-7, con=0.36, sat=0.78, lo=("#1C5558", 0.45), shoulder=0.4, dens=0.3)
_("romance", "Romance", "Soft rose light and creamy highlights", "love story soft warm", temp=10, tint=7, con=0.02, toe=0.45, shoulder=0.75, sat=0.94, hi=("#F5C8B4", 0.4), lo=("#5A4A62", 0.25))
_("western_dust", "Dusty Western", "Sun-bleached sand and leather browns", "cowboy desert spaghetti", temp=22, con=0.18, sat=0.8, toe=0.4, shoulder=0.4, hue={"blue": (-25, -30, 8), "green": (-40, -35, 0)}, hi=("#EBC68A", 0.35), lo=("#5A3A20", 0.35))
_("green_code", "Green Code", "Green-shifted digital world", "matrix hacker cyber", temp=-6, tint=-26, con=0.36, sat=0.72, lo=("#0E4A2A", 0.55), mid=("#4F8A5C", 0.2), skin=0.85)
_("period_candle", "Period Candle", "Amber interior light with deep browns", "historical costume painting", temp=26, con=0.26, sat=0.9, dens=0.5, lo=("#3A2412", 0.4), hi=("#F0BE72", 0.35), gamma=0.94)
_("neo_city", "Neo City", "Teal shadows and coral skin, crisp and modern", "korean drama urban city", con=0.24, teal=0.35, lo=("#1C5870", 0.4), hi=("#F2C4B0", 0.28), sat=1.02, shoulder=0.6, hue={"yellow": (-14, -25, 4), "green": (30, -30, -6)})
_("pastel_story", "Pastel Story", "Symmetric, sweet, candy-coloured", "whimsical wes pastel pink yellow", ev=0.12, temp=10, tint=4, con=-0.06, toe=0.5, shoulder=0.7, sat=0.98, hue={"yellow": (-18, 5, 8), "blue": (-35, -20, 14), "red": (18, -12, 8), "green": (25, -25, 8)}, hi=("#F7D9C0", 0.4), lo=("#7A5A6A", 0.25))
_("silver_war", "Silver War", "Bleached colour and hard contrast", "bleach bypass gritty battle", con=0.5, sat=0.45, temp=-5, lo=("#3A4650", 0.25), dens=0.2, shoulder=0.3)
_("documentary", "Documentary", "Honest colour, a little denser than video", "natural real neutral", con=0.14, dens=0.3, shoulder=0.5, sat=0.96, temp=3)

_ = _cat("film_stock")
_("gold_200", "Gold 200", "Sunny consumer film: warm, golden, friendly", "analog negative warm vacation", temp=14, con=0.14, toe=0.3, shoulder=0.6, sat=1.06, dens=0.3, hue={"yellow": (-12, 12, 4), "green": (-18, -10, 0), "blue": (-14, -12, 0)}, hi=("#F6D48A", 0.35), lo=("#5A4030", 0.2), black=0.02)
_("portrait_160", "Portrait 160", "Fine, soft portrait negative with pastel skin", "analog negative wedding skin", temp=5, tint=2, con=-0.02, toe=0.35, shoulder=0.8, sat=0.9, hue={"orange": (4, -6, 8), "green": (18, -25, 4), "blue": (-12, -18, 6)}, hi=("#F6E2C8", 0.3), lo=("#4A5A62", 0.15), black=0.018)
_("portrait_400", "Portrait 400", "The wedding favourite: peach skin, soft greens, open shadows", "analog negative wedding skin airy", temp=9, tint=2, con=0.04, toe=0.4, shoulder=0.75, sat=0.96, hue={"orange": (3, 0, 7), "green": (24, -28, 2), "yellow": (-10, -10, 4), "blue": (-18, -12, 4)}, hi=("#F8DDB4", 0.35), lo=("#3F5E5E", 0.22), black=0.022)
_("portrait_800", "Portrait 800", "Faster portrait film: richer, warmer, more bite", "analog negative evening", temp=12, con=0.16, toe=0.3, shoulder=0.65, sat=1.04, dens=0.3, hue={"green": (18, -20, -4)}, hi=("#F6CE9A", 0.35), lo=("#4A3E4E", 0.25), black=0.024)
_("vivid_100", "Vivid 100", "Ultra-fine negative with clean, saturated colour", "analog negative landscape ekta", con=0.22, sat=1.16, dens=0.35, shoulder=0.5, hue={"blue": (-6, 12, -10), "red": (4, 8, 0)}, lo=("#28486A", 0.18))
_("ultra_400", "Ultra 400", "Punchy high-street film with strong reds", "analog negative party max", temp=6, con=0.26, sat=1.12, dens=0.35, shoulder=0.5, hue={"red": (0, 14, -4), "green": (12, -8, -8)}, hi=("#F4D29A", 0.25), lo=("#3A4A5C", 0.25), black=0.015)
_("chrome_slide", "Chrome Slide", "Classic slide film: deep reds, dense blues, crisp blacks", "reversal 1950s vintage magazine", con=0.36, sat=1.06, dens=0.6, temp=4, hue={"red": (4, 16, -10), "yellow": (-8, 8, 0), "blue": (-10, 6, -18), "green": (14, -14, -12)}, lo=("#2A2A3C", 0.2), shoulder=0.35)
_("velvet_50", "Velvet 50", "Landscape slide film: intense greens, magenta-leaning skies", "reversal landscape saturated", con=0.38, sat=1.28, dens=0.55, tint=3, hue={"green": (8, 16, -10), "blue": (10, 14, -18), "orange": (0, -14, 4)}, shoulder=0.3)
_("astra_100", "Astra 100", "Neutral slide film with cool, clean shadows", "reversal neutral product", con=0.26, sat=1.06, temp=-3, dens=0.35, lo=("#2A4A70", 0.25), shoulder=0.45)
_("provincial_100", "Provincial 100", "Balanced slide film, crisp and natural", "reversal neutral travel", con=0.24, sat=1.1, dens=0.3, temp=-1, hue={"blue": (-4, 8, -8), "green": (4, 4, -4)}, shoulder=0.45)
_("tungsten_800", "Tungsten 800", "Night film: cool base, glowing warm lamps", "cinema negative night neon halation", temp=-22, con=0.18, toe=0.4, shoulder=0.65, sat=1.02, lo=("#1C5468", 0.45), hi=("#F6B89A", 0.3), black="#04090C")
_("daylight_50", "Daylight 50", "Cinema negative for sun: smooth and fine", "cinema negative day clean", temp=5, con=0.12, toe=0.2, shoulder=0.8, sat=0.98, dens=0.4, lo=("#2F5060", 0.2), hi=("#F6E0B8", 0.2))
_("eterna_soft", "Eterna Soft", "Low-contrast cinema colour with calm hues", "cinema soft muted movie", con=-0.12, toe=0.25, shoulder=0.6, sat=0.76, dens=0.3, lo=("#2C5458", 0.25), hue={"green": (14, -15, -4)}, black=0.012)
_("reportage_chrome", "Classic Reportage", "Muted reportage colour with cyan skies", "documentary magazine street muted", con=0.24, sat=0.78, dens=0.45, hue={"blue": (-26, -14, -14), "red": (6, -10, -8), "green": (-14, -22, -8)}, lo=("#2E4654", 0.25), shoulder=0.45)
_("street_negative", "Classic Negative", "Green-leaning shadows and warm lights, everyday snapshot", "superia snapshot street 1990s", temp=4, con=0.26, sat=0.94, dens=0.35, lo=("#1F5A4A", 0.4), hi=("#F4D6B0", 0.32), hue={"red": (8, 0, -8), "green": (28, -18, -8), "blue": (-24, -10, -6)}, shoulder=0.4)
_("superior_400", "Superior 400", "Cool greens and honest skin, supermarket film", "analog negative 1990s consumer", temp=-3, tint=-5, con=0.18, sat=1.04, toe=0.3, shoulder=0.55, hue={"green": (26, 6, -6)}, lo=("#2A5C48", 0.3), hi=("#F4E2C4", 0.2), black=0.02)
_("cinema_print", "Cinema Print", "Theatrical print film: dense, warm lights, blue-green blacks", "print emulation theatre projection", con=0.42, sat=1.04, dens=0.6, lo=("#17505A", 0.42), hi=("#F4CC8C", 0.32), shoulder=0.55, temp=3)
_("print_soft", "Soft Print", "A gentler theatrical print", "print emulation low contrast", con=0.22, sat=0.96, dens=0.45, lo=("#1F5058", 0.3), hi=("#F4D4A0", 0.25), shoulder=0.65)
_("expired_film", "Expired Film", "Colour drift and weak blacks of an old roll", "analog expired lomo faded", temp=8, tint=12, con=-0.08, sat=0.84, black="#1C1822", white="#F6EEDC", lo=("#6A3A62", 0.35), hi=("#E6E0A0", 0.35))
_("studio_160", "Soft Negative 160", "Pale, even studio negative", "studio skin fashion", con=-0.06, toe=0.3, shoulder=0.7, sat=0.86, temp=2, hi=("#F4E6DA", 0.25), hue={"red": (6, -12, 6), "orange": (4, -8, 8)}, black=0.015)

_ = _cat("black_white")
_("bw_classic", "Classic B&W", "Balanced black and white", "monochrome mono neutral", bw=(45, 65, 42, 58, 20, 75), con=0.2)
_("bw_noir", "Noir", "Hard light, deep blacks", "film noir detective contrast", bw=(38, 55, 25, 35, 5, 50), con=0.72, pivot=0.45)
_("bw_soft", "Soft B&W", "Gentle greys for portraits", "portrait skin mono", bw=(78, 80, 45, 55, 25, 80), con=-0.05, toe=0.4, shoulder=0.5)
_("press_400", "Press 400", "Gritty reportage film with rich midtones", "street photography tri-x push", bw=(52, 66, 38, 45, 18, 70), con=0.42, toe=0.15)
_("harbour_400", "Harbour 400", "Open shadows, long grey scale", "ilford mono flexible", bw=(48, 64, 44, 52, 24, 68), con=0.22, toe=0.5, shoulder=0.45)
_("fine_100", "Fine 100", "Smooth tones and clean whites", "t-max studio architecture", bw=(42, 60, 48, 56, 26, 64), con=0.26, shoulder=0.3)
_("bw_red_filter", "Red Filter", "Black skies and luminous skin", "landscape dramatic sky ansel", bw=(115, 105, 25, -15, -35, 95), con=0.32)
_("bw_infrared", "Infrared B&W", "Glowing leaves, dark skies", "infrared foliage dreamy", bw=(80, 150, 175, 10, -45, 60), con=0.4)
_("bw_silver", "Silver Gelatin", "Neutral print with a touch of warmth", "darkroom print fine art", bw=(46, 64, 42, 54, 20, 70), con=0.34, shoulder=0.5, lo=("#5A4A3A", 0.12), hi=("#F0E6D2", 0.18))
_("bw_selenium", "Selenium", "Cool plum shadows, archival depth", "toned print fine art", bw=(46, 62, 42, 54, 20, 70), con=0.42, lo=("#5C4870", 0.35), mid=("#6E5A78", 0.12))
_("bw_sepia", "Sepia", "Warm brown antique print", "vintage old brown", bw=(50, 66, 44, 50, 18, 70), con=0.12, lo=("#6B4423", 0.65), mid=("#A97B45", 0.6), hi=("#EAD2A4", 0.55), black=0.02)
_("bw_cyanotype", "Cyanotype", "Prussian blue print", "blueprint blue antique", bw=(20, 45, 55, 75, 70, 45), con=0.22, lo=("#123F78", 0.95), mid=("#3A78B4", 0.7), hi=("#D4E6F2", 0.3))
_("bw_platinum", "Platinum", "Soft, matte, endless greys", "palladium fine art matte", bw=(50, 66, 46, 54, 24, 70), con=-0.12, toe=0.5, shoulder=0.4, mid=("#9A8C78", 0.25), black=0.03, white=0.97)
_("bw_matte", "Matte B&W", "Faded blacks, modern editorial", "instagram fashion fade", bw=(56, 68, 42, 50, 22, 72), con=0.14, black=0.085, white=0.96)
_("bw_high_key", "High Key", "Bright, airy, almost white", "beauty bright fashion", bw=(85, 85, 60, 65, 40, 85), ev=0.55, con=0.05, toe=0.4, shoulder=0.7)

_ = _cat("vintage")
_("seventies", "Seventies", "Amber, brown and faded", "1970s retro warm polaroid", temp=20, tint=3, con=-0.02, sat=0.88, black="#1E150F", hi=("#F2CE86", 0.45), lo=("#6A3F22", 0.4), hue={"blue": (-30, -35, 4), "green": (-35, -15, 0)})
_("eighties", "Eighties", "Magenta-pink lights, blue shadows", "1980s retro pop music video", tint=10, con=0.18, sat=1.1, lo=("#3A3A8A", 0.4), hi=("#F6B8C8", 0.38), black=0.02)
_("nineties", "Nineties Snapshot", "Point-and-shoot flash film, green blacks", "1990s disposable camera party", con=0.26, sat=1.04, temp=3, tint=-4, lo=("#20503A", 0.4), hi=("#F6E8CC", 0.28), black=0.03)
_("y2k_digicam", "Y2K Digicam", "Early digital: cool, crunchy, over-bright", "2000s ccd compact camera flash", ev=0.14, temp=-8, con=0.34, sat=1.12, hi=("#DCE8F6", 0.3), hue={"red": (-6, 10, 0)})
_("slide_box", "Slide Box", "A slide left in the attic: red shift, soft blacks", "faded reversal 1960s old", temp=8, tint=14, con=0.06, sat=0.86, black="#1C1014", lo=("#6A2A38", 0.35), hi=("#F2DCC0", 0.3))
_("sixties_postcard", "Postcard", "Printed-ink colour: turquoise skies, warm paper", "1960s travel print offset", con=0.16, sat=0.96, white="#F7EFDC", black="#1A1A20", hue={"blue": (-42, -6, 10), "green": (-22, -10, 4), "red": (10, 4, 0)}, hi=("#F2DFA8", 0.25))
_("dye_transfer", "Dye Transfer", "Glorious saturated musical colour", "technicolor 1940s hollywood classic", con=0.32, sat=1.26, dens=0.65, hue={"red": (2, 14, -4), "green": (12, 0, -14), "blue": (4, 12, -14), "yellow": (-8, 8, 2), "orange": (-2, -16, 4)})
_("two_strip", "Two Strip", "Salmon and sea-green, late 1920s", "technicolor 1920s antique", mix=((0.95, 0.05, 0.0), (0.12, 0.6, 0.28), (0.1, 0.5, 0.4)), con=0.22, sat=1.1, dens=0.3, hi=("#F2DCC0", 0.2))
_("autochrome", "Autochrome", "Pointillist pastel from the first colour plates", "1910s antique soft painting", con=-0.1, sat=0.72, temp=8, tint=-3, black="#1A1612", white="#F4EBD6", lo=("#4A3A3A", 0.3), hi=("#EAD8A8", 0.3))
_("faded_memory", "Faded Memory", "Washed, low contrast, warm grey", "washed out nostalgia matte", con=-0.14, sat=0.66, black="#2A2624", white="#F2EADF", hi=("#EFDCC0", 0.25))
_("attic_print", "Attic Print", "Yellowed paper and brown ink", "aged paper old photo", temp=18, con=0.02, sat=0.6, black="#241A12", white="#F3E4C2", hi=("#EBD094", 0.4), lo=("#5E4022", 0.4))
_("toy_camera", "Toy Camera", "Toy-camera contrast and saturated drift", "lomo lomography plastic lens cross", con=0.5, sat=1.2, dens=0.3, lo=("#1E3A78", 0.35), hi=("#F2E08A", 0.4), skin=0.88)
_("cross_c41", "Cross Process", "Slide film in the wrong bath: yellow lights, blue shadows", "xpro e6 c41 fashion", r=[(0, 0), (0.3, 0.22), (0.7, 0.8), (1, 1)], g=[(0, 0.02), (0.3, 0.27), (0.7, 0.78), (1, 1)], b=[(0, 0.13), (0.5, 0.48), (1, 0.84)], sat=0.95, skin=0.88)
_("super_eight", "Home Movie", "Warm, contrasty small-gauge film", "super 8 1960s family kodachrome", temp=18, con=0.32, sat=1.06, dens=0.35, hi=("#F6CC82", 0.35), lo=("#4E2A2A", 0.3), black=0.02, white=0.96)

_ = _cat("social")
_("crisp_clean", "Crisp Clean", "Bright, neutral and fresh", "influencer bright clear hd", ev=0.16, con=0.16, sat=1.04, vib=0.15, temp=-2, shoulder=0.5, hue={"yellow": (0, -15, 6)})
_("bright_airy", "Bright & Airy", "Lifted light, creamy whites, soft colour", "light airy blogger lifestyle", ev=0.32, con=-0.12, toe=0.6, shoulder=0.7, sat=0.9, temp=5, hue={"green": (20, -35, 14), "yellow": (-8, -20, 8), "blue": (-20, -20, 10)}, hi=("#FAEDE0", 0.25))
_("moody_feed", "Moody Feed", "Dark greens, brown skin tones, matte blacks", "dark moody influencer preset", ev=-0.18, con=0.18, sat=0.84, black=0.045, temp=8, hue={"green": (-34, -45, -22), "yellow": (-22, -30, -10), "blue": (-25, -35, -12), "orange": (0, 4, 0)}, lo=("#3E3024", 0.3))
_("peachy", "Peachy", "Peach skin and milky pinks", "peach fuzz pink cute soft", ev=0.12, temp=9, tint=8, con=-0.04, toe=0.4, shoulder=0.6, sat=0.98, hi=("#FBD0BC", 0.45), lo=("#8A5A66", 0.2))
_("vanilla", "Vanilla", "Creamy, warm, low contrast", "cream beige aesthetic neutral", ev=0.14, temp=13, con=-0.1, toe=0.4, shoulder=0.65, sat=0.78, hi=("#F8E6C6", 0.45), lo=("#6E5A46", 0.25), black=0.02)
_("coffee_tone", "Coffee", "Brown, cosy and slightly faded", "brown aesthetic latte autumn cafe", temp=16, con=0.1, sat=0.72, black="#1C1512", lo=("#5E3E28", 0.5), mid=("#A07850", 0.25), hi=("#EFD8B8", 0.35), hue={"blue": (-30, -50, 0), "green": (-40, -45, -6)})
_("sage", "Sage", "Soft green-grey calm", "green minimal aesthetic muted", con=0.0, toe=0.35, shoulder=0.5, sat=0.76, tint=-6, lo=("#4A6652", 0.4), hi=("#EAEEDC", 0.35), hue={"green": (12, -20, 6)}, black=0.02)
_("blush_pink", "Blush", "Pink-tinted highlights and clean skin", "pink aesthetic girly soft", ev=0.1, tint=10, con=0.02, toe=0.3, shoulder=0.6, sat=0.95, hi=("#FBC6D6", 0.42), lo=("#6A5A80", 0.2))
_("lavender_haze", "Lavender Haze", "Violet shadows, rosy light", "purple aesthetic dreamy", tint=8, temp=-6, con=0.0, toe=0.4, shoulder=0.5, sat=0.92, lo=("#6A5AA8", 0.5), hi=("#F4D6E6", 0.35), black=0.02)
_("cyan_summer", "Cyan Summer", "Turquoise water and golden skin", "beach pool tropical blue", ev=0.08, con=0.14, sat=1.08, temp=3, hue={"blue": (-48, 6, 12), "aqua": (-8, 12, 10), "green": (18, -12, 4), "orange": (2, 4, 4)}, shoulder=0.4)
_("pop_punch", "Pop Punch", "Loud, contrasty, thumb-stopping colour", "vivid bold viral saturated", con=0.32, sat=1.2, vib=0.25, dens=0.2, shoulder=0.35)
_("soft_diary", "Soft Diary", "Flat, warm and personal", "vlog diary film casual", temp=8, con=-0.08, toe=0.35, shoulder=0.55, sat=0.88, black=0.035, hi=("#F6E0C4", 0.3), hue={"green": (18, -22, 0)})
_("cool_ccd", "Cool CCD", "Blue-white flash camera", "ccd digicam cool flash", ev=0.1, temp=-14, con=0.22, sat=0.96, hi=("#DCEBFA", 0.4), lo=("#33507A", 0.25))
_("sunkissed", "Sun-Kissed", "Golden skin with rich but soft contrast", "tan glow selfie warm", ev=0.08, temp=15, con=0.1, toe=0.25, shoulder=0.6, sat=1.04, hue={"orange": (2, 8, 5), "red": (8, 0, 4)}, hi=("#FBD69A", 0.35))

_ = _cat("portrait")
_("natural_skin", "Natural Skin", "Quiet correction that flatters faces", "beauty headshot neutral", con=0.06, toe=0.2, shoulder=0.55, sat=0.98, hue={"orange": (3, -4, 7), "red": (10, -12, 4), "yellow": (-6, -10, 2)}, skin=1.0)
_("warm_portrait", "Warm Portrait", "Late-sun warmth, open eyes", "golden headshot family", temp=12, con=0.08, toe=0.25, shoulder=0.6, sat=1.0, hue={"orange": (2, 0, 6), "green": (-20, -25, -4)}, hi=("#F8D8A8", 0.3))
_("studio_clean", "Studio Clean", "Neutral backdrop, crisp skin", "corporate headshot commercial", con=0.14, shoulder=0.4, sat=0.96, temp=-1, hue={"orange": (4, -8, 6), "red": (12, -14, 2)}, skin=1.0)
_("porcelain", "Porcelain", "Pale, smooth and cool", "beauty fair skin fashion", ev=0.16, con=0.0, toe=0.25, shoulder=0.6, sat=0.82, temp=-5, hue={"orange": (0, -18, 12), "red": (4, -10, 6)}, hi=("#F2EEF6", 0.2))
_("bronze", "Bronze", "Rich, deep, glowing skin", "tan dark skin fitness", temp=10, con=0.24, dens=0.4, sat=1.04, hue={"orange": (0, 10, -4), "red": (8, 0, -2)}, hi=("#F4C480", 0.3), lo=("#3A2A2E", 0.25))
_("editorial", "Editorial", "Magazine contrast with cool shadows", "fashion vogue magazine", con=0.3, sat=0.86, lo=("#2E4260", 0.3), hi=("#F4E6D6", 0.2), shoulder=0.5, hue={"orange": (2, -6, 4)})
_("painterly", "Painterly", "Old-master light: umber shadows, honey skin", "rembrandt classic fine art", temp=10, con=0.26, gamma=0.92, sat=0.88, dens=0.45, lo=("#3A2A18", 0.45), hi=("#F0CC90", 0.35), hue={"blue": (-15, -30, -10), "green": (-30, -35, -12)})
_("rose_beauty", "Rose Beauty", "Rosy cheeks and soft whites", "makeup beauty pink", tint=6, con=0.02, toe=0.3, shoulder=0.6, sat=0.98, hue={"red": (-4, 6, 4), "orange": (-6, 0, 8)}, hi=("#FBE0DC", 0.3))

_ = _cat("food")
_("fresh_food", "Fresh", "Bright greens and clean whites", "vegetable salad healthy bright", ev=0.14, con=0.16, sat=1.12, vib=0.15, temp=3, hue={"green": (4, 12, 6), "yellow": (-4, 6, 4), "blue": (0, -40, 0)}, shoulder=0.4)
_("warm_table", "Warm Table", "Cosy, golden and appetising", "restaurant dinner bakery", temp=14, con=0.18, sat=1.08, dens=0.25, hue={"red": (6, 8, 0), "orange": (0, 10, 2), "green": (-10, -10, -4), "blue": (0, -45, -5)}, hi=("#F8D8A0", 0.28))
_("dark_kitchen", "Dark Kitchen", "Low-key plates with glowing colour", "moody food chef dark", ev=-0.22, con=0.34, sat=1.02, dens=0.35, temp=6, lo=("#2A2420", 0.3), hue={"blue": (0, -45, -12), "orange": (0, 10, 4), "red": (4, 10, 2)})
_("cafe", "Café", "Latte browns, matte shadows", "coffee brunch cosy", temp=11, con=0.08, sat=0.9, black=0.03, lo=("#5A4030", 0.35), hi=("#F4DEBE", 0.3), hue={"green": (-12, -25, 0), "blue": (-10, -40, 0)})
_("candy", "Candy", "Sweet, bright pinks and mints", "dessert ice cream sweet pastel", ev=0.14, con=0.02, sat=1.14, hue={"red": (-14, 6, 10), "magenta": (0, 10, 10), "green": (36, 0, 14), "blue": (-20, 0, 12)}, hi=("#FBE2EA", 0.25), shoulder=0.5)

_ = _cat("travel")
_("tropical", "Tropical", "Turquoise sea, lush green, sunny skin", "beach island summer ocean", con=0.2, sat=1.16, temp=5, dens=0.2, hue={"blue": (-30, 10, 2), "aqua": (0, 16, 4), "green": (10, 6, 0)}, shoulder=0.4)
_("mediterranean", "Mediterranean", "White walls, cobalt sea, warm stone", "greece italy summer coast", ev=0.08, con=0.2, sat=1.06, temp=6, hue={"blue": (-6, 16, -8), "aqua": (14, 4, 0), "yellow": (-10, -8, 6)}, hi=("#FBEBD0", 0.3), shoulder=0.45)
_("desert_gold", "Desert Gold", "Dunes, amber light and pale sky", "sahara dubai morocco sand", temp=20, con=0.18, sat=1.0, hue={"yellow": (-22, 8, 4), "blue": (-28, -25, 8), "green": (-40, -30, 0)}, hi=("#F8CE88", 0.35), lo=("#6A4030", 0.25))
_("alpine", "Alpine", "Crisp cold air, deep blue sky", "mountain snow hiking fresh", temp=-8, con=0.26, sat=1.06, hue={"blue": (-4, 14, -16), "green": (16, -14, -8)}, lo=("#2E5078", 0.25), shoulder=0.35)
_("rainforest", "Rainforest", "Wet, saturated deep greens", "jungle bali nature green", con=0.24, temp=-3, tint=-5, sat=1.02, dens=0.45, hue={"green": (16, 10, -12), "yellow": (22, -4, -4)}, lo=("#1A4A38", 0.35))
_("old_town", "Old Town", "Terracotta roofs and warm stone", "europe city street italy", temp=10, con=0.18, sat=0.98, dens=0.3, hue={"orange": (-4, 12, 0), "red": (10, 8, 0), "blue": (-22, -14, 0), "green": (-20, -28, -6)}, hi=("#F6DCB0", 0.28))
_("metropolis_blue", "Metropolis Blue", "Cool city with a cyan cast and clean reds", "japan city street clean", ev=0.08, temp=-12, con=0.08, toe=0.35, shoulder=0.5, sat=0.94, lo=("#2C6A88", 0.35), hue={"green": (34, -22, 4), "blue": (-24, -4, 6), "red": (0, 10, 0)})
_("drone_vista", "Drone Vista", "Clear distance, rich land and water", "aerial landscape 4k", con=0.28, sat=1.1, vib=0.2, dens=0.25, temp=2, hue={"blue": (-10, 8, -10), "green": (6, 0, -6)}, shoulder=0.45)

_ = _cat("night")
_("neon_night", "Neon Night", "Magenta and cyan glow over deep blacks", "cyberpunk city club neon", temp=-12, tint=10, con=0.34, sat=1.18, lo=("#22307A", 0.45), hi=("#F6B8E0", 0.3), hue={"yellow": (-30, -20, 0), "green": (40, 0, 0)}, skin=0.88)
_("moonlight", "Moonlight", "Blue, quiet, low saturation", "day for night blue dark", ev=-0.75, temp=-46, con=0.26, sat=0.55, lo=("#1E3A7A", 0.75), mid=("#3E66A8", 0.5), hi=("#C4D8F4", 0.45), skin=0.7)
_("city_lights", "City Lights", "Warm windows in a teal night", "urban night street sodium", ev=-0.08, con=0.28, teal=0.55, sat=1.04, lo=("#123F58", 0.5), hi=("#F8C070", 0.4), shoulder=0.4)
_("sodium_street", "Sodium Street", "Orange street lamps and black sky", "night street lamp amber gritty", ev=-0.12, temp=28, con=0.36, sat=0.86, lo=("#2A2018", 0.35), hi=("#F6B050", 0.45), hue={"blue": (0, -50, -10)})
_("deep_blue_hour", "Blue Hour", "Dusk blue with soft lamps", "twilight dusk evening", ev=-0.12, temp=-20, con=0.12, toe=0.35, sat=0.98, lo=("#28509A", 0.45), hi=("#F6D4B4", 0.32), shoulder=0.4)
_("club_red", "Red Room", "Red-soaked darkness", "club red light party", ev=-0.1, con=0.35, sat=0.9, lo=("#5A0A18", 0.9), mid=("#B02838", 0.6), hi=("#F6A090", 0.4), skin=0.82)

_ = _cat("moody")
_("dark_forest", "Dark Forest", "Desaturated deep greens and fog-grey light", "nature gloomy woods", ev=-0.2, con=0.2, sat=0.72, temp=-6, hue={"green": (18, -30, -26), "yellow": (14, -35, -14)}, lo=("#23403A", 0.4), black=0.02)
_("rainy_day", "Rainy Day", "Grey-blue and wet", "rain gloomy cool", temp=-14, con=0.08, sat=0.66, toe=0.3, lo=("#3A5268", 0.4), hi=("#DCE4EA", 0.25))
_("stormy", "Stormy", "Heavy contrast, slate sky", "storm dramatic thunder", ev=-0.15, temp=-10, con=0.42, sat=0.68, lo=("#2A3E50", 0.35), hue={"blue": (-10, -10, -26)})
_("melancholy", "Melancholy", "Muted teal shadows and tired warmth", "sad emotional lonely", con=0.04, sat=0.7, black=0.035, lo=("#2C5560", 0.42), hi=("#E8D8BE", 0.25), hue={"green": (24, -35, -10)})
_("horror_green", "Sickly Green", "Fluorescent, wrong, uneasy", "horror hospital creepy", tint=-22, temp=-4, con=0.28, sat=0.6, lo=("#24442C", 0.5), hi=("#DCE8BE", 0.3), skin=0.82)
_("gothic", "Gothic", "Near-black purples and cold skin", "vampire dark fantasy", ev=-0.28, con=0.34, sat=0.64, temp=-8, tint=5, lo=("#3A2A58", 0.45), hi=("#DAD6EA", 0.25))
_("underworld", "Underworld", "Brown-black shadows, sparse amber light", "mafia crime dark amber", ev=-0.3, temp=16, con=0.36, sat=0.76, dens=0.4, lo=("#2E2010", 0.45), hi=("#F0C070", 0.35))
_("quiet_grey", "Quiet Grey", "Almost colourless, soft and serious", "minimal desaturated muted", con=0.1, sat=0.42, shoulder=0.4, lo=("#46505A", 0.2))

_ = _cat("season")
_("spring_bloom", "Spring Bloom", "Fresh green, pink blossom, light air", "cherry blossom flowers fresh", ev=0.12, con=0.04, toe=0.3, sat=1.06, tint=4, hue={"green": (6, -4, 12), "magenta": (0, 14, 8), "red": (-12, 6, 8), "blue": (-16, 0, 10)}, hi=("#FBE6EC", 0.25), shoulder=0.5)
_("high_summer", "High Summer", "Sun, blue sky, warm skin", "sunny beach vacation july", ev=0.08, temp=9, con=0.2, sat=1.12, hue={"blue": (-14, 10, -6), "yellow": (-6, 8, 4)}, hi=("#FBE4AC", 0.28), shoulder=0.45)
_("autumn_leaves", "Autumn Leaves", "Greens turn to rust and gold", "fall foliage orange october", temp=12, con=0.18, sat=1.02, dens=0.25, hue={"green": (-95, 6, 0), "yellow": (-52, 12, 0), "orange": (-4, 8, 0), "blue": (-15, -25, -5)}, lo=("#4A3026", 0.25))
_("winter_chill", "Winter Chill", "Icy blue and clean white", "snow cold christmas ice", ev=0.1, temp=-20, con=0.12, sat=0.84, hi=("#E6F0FA", 0.35), lo=("#345E8C", 0.35), shoulder=0.4)
_("cozy_christmas", "Cosy Christmas", "Red and gold by candlelight", "xmas holiday warm festive", temp=17, con=0.22, sat=1.08, dens=0.35, hue={"red": (2, 14, -4), "green": (16, 4, -14), "blue": (0, -30, -5)}, hi=("#F8CC82", 0.35), lo=("#3E2420", 0.3))
_("low_sun", "Low Sun", "Long amber light through haze", "golden hour sunset october", temp=22, con=0.04, toe=0.4, shoulder=0.6, sat=1.0, hi=("#FBC878", 0.45), lo=("#6A4A48", 0.3), hue={"green": (-40, -12, 2)})

_ = _cat("wedding")
_("fine_art_wedding", "Fine Art", "Pastel, luminous, film-soft", "light airy pastel bride film", ev=0.26, con=-0.1, toe=0.5, shoulder=0.8, sat=0.88, temp=5, hue={"green": (28, -40, 14), "yellow": (-6, -25, 8), "orange": (2, -4, 8), "blue": (-18, -25, 10)}, hi=("#FBF0E2", 0.25))
_("classic_wedding", "Classic Wedding", "True whites, gentle warmth", "timeless bride ceremony", ev=0.06, con=0.12, shoulder=0.75, toe=0.15, sat=0.98, temp=4, hue={"orange": (2, -3, 5), "yellow": (0, -22, 6), "green": (14, -22, -2)}, skin=1.0)
_("romantic_evening", "Romantic Evening", "Candle warmth and plum shadows", "reception night dance", temp=12, tint=4, con=0.12, toe=0.25, shoulder=0.6, sat=1.0, lo=("#4E3A5A", 0.35), hi=("#FAD2A2", 0.35))
_("rustic_barn", "Rustic", "Wood browns, olive greens, matte finish", "barn boho country earthy", temp=11, con=0.12, sat=0.88, black=0.035, hue={"green": (-24, -38, -8), "yellow": (-14, -15, 0), "blue": (-14, -28, 0)}, lo=("#4E3C2C", 0.3), hi=("#F6E0BC", 0.28))
_("garden_party", "Garden Party", "Soft greens, blush skin, open light", "spring garden outdoor bride", ev=0.16, con=0.0, toe=0.35, shoulder=0.65, sat=0.98, tint=3, hue={"green": (18, -20, 10), "yellow": (4, -18, 8), "red": (-4, 0, 6)}, hi=("#FBEAE2", 0.25))

_ = _cat("product")
_("product_neutral", "Catalogue Neutral", "Exact colour, crisp whites", "ecommerce shop packshot white", ev=0.06, con=0.14, sat=1.02, shoulder=0.2, skin=1.0)
_("tech_cool", "Tech Cool", "Clean, cool and precise", "gadget phone technology blue", temp=-9, con=0.26, sat=0.94, lo=("#24466E", 0.32), hi=("#EAF2FA", 0.2))
_("luxury_gold", "Luxury Gold", "Black, gold and restraint", "jewellery watch premium perfume", temp=9, con=0.4, sat=0.86, dens=0.35, hi=("#F2CC86", 0.35), lo=("#1E1A18", 0.3), hue={"blue": (0, -40, -10), "green": (-20, -45, -8)})
_("cosmetic_soft", "Cosmetic Soft", "Milky, pink-white and smooth", "beauty skincare cream", ev=0.2, con=-0.04, toe=0.35, shoulder=0.6, sat=0.92, tint=3, hi=("#FBEEF0", 0.3), hue={"orange": (0, -8, 8), "yellow": (0, -20, 6)})
_("sport_energy", "Sport Energy", "Hard contrast with vivid accents", "fitness sneaker action", con=0.44, sat=1.08, vib=0.15, dens=0.3, temp=-4, lo=("#24384E", 0.3), hue={"orange": (0, -4, 0)})

_ = _cat("creative")
_("vaporwave", "Vaporwave", "Pink, violet and mint", "80s aesthetic retro synth", tint=20, temp=-12, con=0.04, sat=1.15, lo=("#4A2AA8", 0.8), hi=("#FFB0E0", 0.6), hue={"green": (70, 0, 10), "yellow": (-60, 0, 0), "blue": (30, 15, 5)}, black="#120A26")
_("cyberpunk", "Cyberpunk", "Magenta light against electric cyan", "neon future city blade", con=0.4, sat=1.25, lo=("#0A4AA8", 0.75), hi=("#FF90D8", 0.5), hue={"green": (80, 10, -5), "yellow": (-70, 10, 0), "orange": (-30, 10, 0)})
_("acid", "Acid", "Rotated, toxic colour", "psychedelic trippy hue", con=0.3, sat=1.35, hue={"red": (90, 20, 0), "orange": (80, 20, 5), "yellow": (60, 20, 0), "green": (70, 20, 0), "aqua": (60, 20, 0), "blue": (80, 20, 0), "purple": (60, 20, 0), "magenta": (60, 20, 0)})
_("infrared_pink", "Infrared Pink", "Foliage turns crimson pink, skin stays", "aerochrome infrared false color pink trees", con=0.18, sat=1.12, dens=0.2, hue={"yellow": (-270, 25, 0), "green": (-370, 35, 4), "aqua": (20, -20, -8), "blue": (12, 0, -12)})
_("duo_midnight_coral", "Midnight Coral", "Two-colour print in navy and coral", "duotone blue orange poster", duo=("#121A3E", "#FF8A73"), con=0.25)
_("duo_violet_lime", "Violet Lime", "Two-colour print in violet and lime", "duotone purple green spotify", duo=("#2C0F66", "#7A6FB0", "#D8FF5E"), con=0.25)
_("duo_teal_peach", "Teal Peach", "Three-tone teal, dusty rose and peach", "tritone soft poster", duo=("#0B2E38", "#A8706E", "#FFE3C2"), con=0.2)
_("thermal", "Thermal", "Heat-camera palette", "infrared heat predator scan", duo=("#05021C", "#3B0F8C", "#C8246E", "#FF8A1E", "#FFF6C8"), con=0.15)
_("gold_leaf", "Gold Leaf", "Everything in metal gold", "gold monochrome luxury", duo=("#120A02", "#6E4210", "#D19A34", "#FFF1C4"), con=0.3)
_("negative", "Negative", "Inverted like a film negative", "invert orange mask xray", curve=[(0, 1), (1, 0)], mix=((1, 0, 0), (0, 1, 0), (0, 0, 1)), white="#FFC890", black="#1A0A04")
_("blue_monday", "Blue Wash", "Everything under blue light", "blue monochrome cold tint", sat=0.35, con=0.2, lo=("#0A2A78", 0.9), mid=("#2A62C8", 0.75), hi=("#BFDCFF", 0.5))
_("red_alert", "Red Wash", "Everything under red light", "red monochrome danger tint", sat=0.3, con=0.3, lo=("#5A0410", 0.9), mid=("#C81E2A", 0.85), hi=("#FFC0B0", 0.45))
_("toxic", "Toxic", "Poison green over black", "green slime horror acid", sat=0.4, con=0.35, lo=("#0A3A12", 0.9), mid=("#3E9A2A", 0.7), hi=("#E6FF9A", 0.55))
_("bubblegum", "Bubblegum", "Hot pink and baby blue", "pink pop kawaii barbie", ev=0.12, tint=18, con=0.05, sat=1.2, hi=("#FFC2E2", 0.6), lo=("#6A5AE0", 0.45), hue={"green": (60, -20, 15), "yellow": (-50, -10, 10)})
_("solar_flip", "Solar Flip", "Half-reversed tones", "solarize sabattier man ray", curve=[(0, 0.02), (0.45, 0.78), (0.7, 0.62), (1, 0.12)], sat=0.8)

# fmt: on
del _

# ---------------------------------------------------------------- files


def _resample(t: A, lo: A, hi: A, size: int) -> A:
    """Rebuild a table on a regular 0..1 grid (trilinear)."""
    from scipy.interpolate import RegularGridInterpolator

    n = t.shape[0]
    g = np.linspace(0, 1, n)
    x = np.linspace(0, 1, size)
    ax = [np.clip((x - lo[i]) / max(float(hi[i] - lo[i]), 1e-6), 0, 1) for i in range(3)]
    b, gr, r = np.meshgrid(ax[2], ax[1], ax[0], indexing="ij")
    return RegularGridInterpolator((g, g, g), t)(np.stack([b, gr, r], -1)).astype(np.float32)


def read_cube(path: str | Path) -> A:
    """A .cube file, 1D, 3D or 1D shaper plus 3D, any size, any domain."""
    p = Path(path)
    n1 = n3 = 0
    lo, hi = np.zeros(3), np.ones(3)
    rows: list[list[float]] = []
    for raw in p.read_text(errors="replace").splitlines():
        ln = raw.split("#", 1)[0].strip()
        if not ln:
            continue
        w = ln.replace(",", " ").split()
        key = w[0].upper()
        try:
            if key == "LUT_1D_SIZE":
                n1 = int(w[1])
            elif key == "LUT_3D_SIZE":
                n3 = int(w[1])
            elif key == "DOMAIN_MIN":
                lo = np.array([float(q) for q in w[1:4]])
            elif key == "DOMAIN_MAX":
                hi = np.array([float(q) for q in w[1:4]])
            elif key in ("LUT_1D_INPUT_RANGE", "LUT_3D_INPUT_RANGE"):
                lo, hi = np.full(3, float(w[1])), np.full(3, float(w[2]))
            elif key[0] in "+-.0123456789" and len(w) >= 3:
                rows.append([float(q) for q in w[:3]])
        except (ValueError, IndexError):
            raise UserError(f"{p.name}: cannot read the line {raw.strip()[:60]!r}", "The file is not a valid .cube LUT") from None
    data = np.array(rows, np.float32).reshape(-1, 3)
    if not (n1 or n3) or len(data) != n1 + n3**3 or (n3 == 1 or n1 == 1):
        raise UserError(
            f"{p.name}: expected {n1 + n3**3 or 'a LUT size and'} rows, found {len(data)}",
            "The .cube file is damaged or incomplete",
        )
    if n3 and not n1:
        t = data.reshape(n3, n3, n3, 3)
        if n3 > MAX_SIZE or lo.any() or (hi != 1).any():
            t = _resample(t, lo, hi, min(max(n3, SIZE), MAX_SIZE))
        return t
    size = 65
    x = np.linspace(0, 1, size)
    ch = [np.interp((x - lo[i]) / max(float(hi[i] - lo[i]), 1e-6), np.linspace(0, 1, n1), data[:n1, i]) for i in range(3)]
    b, g, r = np.meshgrid(ch[2], ch[1], ch[0], indexing="ij")
    out = np.stack([r, g, b], -1)
    if n3:
        from scipy.interpolate import RegularGridInterpolator

        ax = np.linspace(0, 1, n3)
        out = RegularGridInterpolator((ax, ax, ax), data[n1:].reshape(n3, n3, n3, 3))(np.clip(out[..., ::-1], 0, 1))
    return out.astype(np.float32)


def read_3dl(path: str | Path) -> A:
    """A .3dl file (Lustre, Flame, Nuke): integer rows, blue changes fastest."""
    p = Path(path)
    rows: list[list[float]] = []
    mesh: list[float] = []
    for raw in p.read_text(errors="replace").splitlines():
        w = raw.split("#", 1)[0].split()
        try:
            v = [float(q) for q in w]
        except ValueError:
            continue  # "3DMESH", "Mesh 4 12", "gamma 1.0", "LUT8"
        if len(v) == 3:
            rows.append(v)
        elif len(v) > 3 and not mesh:
            mesh = v
    n = round(len(rows) ** (1 / 3))
    if n < 2 or n**3 != len(rows):
        raise UserError(f"{p.name}: {len(rows)} rows do not form a cube", "The .3dl file is damaged or incomplete")
    data = np.array(rows, np.float32)
    top = float(data.max())
    full = next((m for m in (1.0, 255.0, 1023.0, 4095.0, 16383.0, 65535.0) if top <= m * 1.001), top)
    t = (data / full).reshape(n, n, n, 3).transpose(2, 1, 0, 3)
    if len(mesh) == n and mesh[-1] > mesh[0]:
        m = (np.array(mesh) - mesh[0]) / (mesh[-1] - mesh[0])
        even = np.linspace(0, 1, n)
        if np.abs(m - even).max() > 2 / 1023:
            from scipy.interpolate import RegularGridInterpolator

            b, g, r = np.meshgrid(even, even, even, indexing="ij")
            t = RegularGridInterpolator((m, m, m), t)(np.stack([b, g, r], -1))
    t = np.ascontiguousarray(t, np.float32)
    return t if n <= MAX_SIZE else _resample(t, np.zeros(3), np.ones(3), MAX_SIZE)


# ---------------------------------------------------------------- lookup

_cache: dict[Hashable, A] = {}
_lock = threading.Lock()


def _cached(key: Hashable, make: Callable[[], A]) -> A:
    with _lock:
        t = _cache.get(key)
    if t is None:
        t = make()
        t.setflags(write=False)
        with _lock:
            if len(_cache) > 256:
                _cache.clear()
            _cache[key] = t
    return t


def _look_id(name: str) -> str | None:
    k = name.strip().lower().replace("-", "_").replace(" ", "_")
    if k in LOOKS:
        return k
    low = name.strip().lower()
    return next((i for i, v in LOOKS.items() if v["name"].lower() == low), None)


def lut_table(name: str, doc: Project | None = None) -> tuple[A, Hashable]:
    """Table and cache key for a look id, an imported LUT asset (id or name) or a file path."""
    ref = str(name)
    asset = None
    if doc is not None:
        asset = doc.assets.get(ref) or next((a for a in doc.assets.values() if a.name == ref and a.kind == "lut"), None)
    if asset is None and (lid := _look_id(ref)):
        v = LOOKS[lid]
        return _cached(("look", lid), lambda: bake(v["recipe"], creative=v["category"] == "creative")), ("look", lid)
    p = Path(asset.path if asset else ref).expanduser()
    if p.suffix.lower() in (".cube", ".3dl"):
        if not p.is_file():
            raise UserError(f"LUT file not found: {p}", "Import the .cube again, or pick a look from catalog(kind='luts')")
        key = ("file", str(p), p.stat().st_mtime_ns)
        return _cached(key, lambda: read_cube(p) if p.suffix.lower() == ".cube" else read_3dl(p)), key
    if asset is not None:
        raise UserError(
            f"Asset {asset.name or asset.id!r} is a {asset.kind}, not a LUT",
            "Use a .cube or .3dl file, or a look id from catalog(kind='luts')",
        )
    k = ref.lower().replace(" ", "_")
    words = [w for w in k.split("_") if len(w) > 2]
    near = difflib.get_close_matches(k, LOOKS, 5, 0.5)
    near += [i for i, v in LOOKS.items() if i not in near and any(w in f"{i} {v['name']} {v['tags']}".lower() for w in words)]
    raise UserError(
        f"Unknown LUT {ref!r}",
        f"Close matches: {', '.join(near[:10]) or 'none'}. catalog(kind='luts') lists all {len(LOOKS)} looks; a .cube or .3dl path works too.",
    )


def listing() -> list[dict[str, str]]:
    return [{"id": i, **{k: v[k] for k in ("name", "category", "desc", "tags")}} for i, v in LOOKS.items()]


def write_cube(name: str, path: str | Path, doc: Project | None = None, size: int = SIZE) -> Path:
    """Save a look or an imported LUT as a .cube for other programs."""
    if not 2 <= size <= 256:
        raise UserError(f"LUT size {size} is out of range", "Use 17, 33 or 65")
    lid = None if doc is not None and str(name) in doc.assets else _look_id(str(name))
    if lid:
        t = bake(LOOKS[lid]["recipe"], size, LOOKS[lid]["category"] == "creative")
        title = LOOKS[lid]["name"]
    else:
        t, _key = lut_table(name, doc)
        title = Path(str(name)).stem
        if t.shape[0] != size:
            t = _resample(t, np.zeros(3), np.ones(3), size)
    return _write(t, path, title)


def _write(t: A, path: str | Path, title: str, notes: tuple[str, ...] = ()) -> Path:
    p = Path(path).expanduser()
    if p.suffix.lower() != ".cube":
        p = p.with_name(p.name + ".cube")
    p.parent.mkdir(parents=True, exist_ok=True)
    plain = lambda x: " ".join(str(x).replace('"', "'").split())
    body = "\n".join(f"{r:.6f} {g:.6f} {b:.6f}" for r, g, b in t.reshape(-1, 3))
    p.write_text("".join(f"# {plain(n)}\n" for n in notes) + f'TITLE "{plain(title)}"\nLUT_3D_SIZE {t.shape[0]}\nDOMAIN_MIN 0.0 0.0 0.0\nDOMAIN_MAX 1.0 1.0 1.0\n{body}\n')
    return p


# ---------------------------------------------------------------- the grade of a clip as a LUT

# Colour effects that also look at the brightness around a pixel; on an even area that is the pixel itself, and so it is baked.
EVEN = {"basic_correction": ("highlights", "shadows"), "shadows_highlights": (), "dehaze": ()}
WIDTH = 256


def _through(r: Renderer, e: Effect, t: A, shuffle: bool = False, late: bool = False) -> A:
    """Colours [n, 3] through one effect. shuffle: somewhere else in the picture, among other neighbours. late: at another time."""
    from ..core.anim import EvalCtx, num
    from ..photo.base import download, upload
    from ..render.registry import build, resolve_params

    n = len(t)
    order = np.random.default_rng(5).permutation(n) if shuffle else np.arange(n)
    rows = -(-n // WIDTH)
    pad = 24 if shuffle else 0
    a = np.full((rows + pad, WIDTH + pad, 4), 0.35, np.float32)
    a[..., 3] = 1
    cells = np.full((rows * WIDTH, 3), 0.35, np.float32)
    cells[: n] = t[order]
    a[:rows, :WIDTH, :3] = cells.reshape(rows, WIDTH, 3)
    if e.type == "glsl":
        spec = build("effect", {"id": "glsl", "params": e.params.get("uniforms", {})}, str(e.params.get("code", "")))
        given = {k: v for k, v in e.params.items() if k not in ("code", "uniforms")}
    else:
        spec, given = r.reg.get("effect", e.type), e.params
    ctx = EvalCtx(t=1.37 if late else 0.0, dur=4.0, T=2.91 if late else 0.0, w=a.shape[1], h=a.shape[0])
    src = upload(r, a)
    if spec.id in EVEN:
        un, tx = r.uniforms(spec, resolve_params(spec, given), ctx, 1.0)
        un["content"] = (0.0, 0.0, 1.0, 1.0)
        out = r.gpu.draw(r.gpu.target(src.w, src.h), r.gpu.full_source(spec.source, spec.entry), un, {**tx, **dict.fromkeys(spec.inputs, r.gpu.blank), "tex": src, "tex0": src})
    else:
        out = r.effect(spec, given, src, ctx, 1.0)
    got = download(r, out)[:rows, :WIDTH, :3].reshape(-1, 3)[:n]
    back = np.empty_like(got)
    back[order] = got
    return t + (back - t) * float(np.clip(num(e.mix, ctx), 0, 1))


def _moves(v: Any) -> bool:
    return isinstance(v, dict) and ("kf" in v or "expr" in v) or isinstance(v, (list, tuple)) and any(_moves(x) for x in v)


def bake_grade(r: Renderer, clip: Clip, size: int = SIZE, space: str | None = None) -> tuple[A, dict[str, Any]]:
    """All colour effects of a clip as one table, and what stayed out. space: also bake the conversion footage of that colour space gets on import."""
    g = np.linspace(0, 1, size, dtype=np.float32)
    b, gr, rd = np.meshgrid(g, g, g, indexing="ij")
    t = np.stack([rd, gr, b], -1).reshape(-1, 3)
    if space:
        from ..photo.base import download, upload
        from ..render.compositor import SPACES

        a = upload(r, np.dstack([t.reshape(size, -1, 3), np.ones((size, size * size, 1), np.float32)]))
        seen = r.gpu.draw(r.gpu.target(a.w, a.h), r.yuv_source, {"kind": 2, "hasA": 1, "rotation": 0, "space": SPACES[space], "depthMul": 1.0, "hdrOut": 0}, {"P0": a})  # the very conversion the footage gets
        t = download(r, seen)[..., :3].reshape(-1, 3)
    done, near, out = [], [], []
    for e in clip.effects:
        if not e.enabled:
            continue
        name = e.type if e.type == "glsl" else r.reg.get("effect", e.type).name
        why = (
            "it has a mask, so it depends on the position" if e.masks
            else "it is on for only a part of the clip" if e.start is not None or e.end is not None
            else "it has keyframes, so it changes over time" if _moves(e.mix) or any(_moves(v) for v in e.params.values())
            else "it works on time, not on colour" if e.type != "glsl" and r.reg.get("effect", e.type).raw.get("time")
            else None
        )  # fmt: skip
        new = None
        if why is None:
            new = _through(r, e, t)
            if np.abs(_through(r, e, t, late=True) - new).max() > 0.004:
                why = "it changes over time"
            elif np.abs(_through(r, e, t, shuffle=True) - new).max() > 0.006:
                why = "it depends on the position in the picture or on what is around a pixel"
        if why or new is None:
            out.append({"effect": e.type, "name": name, "why": why})
            continue
        r.gpu.end_frame()
        if np.abs(new - t).max() < 0.002:
            continue
        t = new
        done.append(name)
        if e.type in EVEN and (not EVEN[e.type] or any(e.params.get(k) for k in EVEN[e.type])):
            near.append(name)
    return t.reshape(size, size, size, 3), {"baked": done, **({"approximate": f"{', '.join(near)}: light and shade are judged pixel by pixel in a LUT, not by the area around, so local contrast differs a little"} if near else {}), "not_baked": out}


def write_grade(r: Renderer, doc: Project, clip: Clip, path: str | Path, size: int = SIZE, space: str | None = None) -> dict[str, Any]:
    if not 2 <= size <= 129:
        raise UserError(f"LUT size {size} is out of range", "Use 17, 33 or 65")
    r.set_doc(doc)
    t, info = bake_grade(r, clip, size, space)
    if not info["baked"] and not space:
        left = "; ".join(f"{x['name']}: {x['why']}" for x in info["not_baked"])
        raise UserError(f"Clip {clip.id} has no colour effect that a LUT can hold", left or "It has no effects that change colour")
    if len(t) and not np.isfinite(t).all():
        raise UserError("The grade gives values that are not numbers", "Remove its effects one by one to find the reason")
    title = f"{clip.name or clip.id} grade"
    p = _write(t, path, title, (f"Input: {space or 'Rec.709'}. Output: Rec.709", f"Baked: {', '.join(info['baked'])}"))
    return {"path": str(p), "size": size, "input": space or "rec709", **info}
