"""Chart colours that can be told apart, also by colour-blind viewers and on a phone in the sun. Measured, not judged by eye."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from ..core.color import parse_color, to_hex

APART, BLIND, EDGE = 15.0, 8.0, 3.0  # least OKLab distance x100 between neighbours, the same as red-green blind people see them, least contrast to the ground


@dataclass(frozen=True)
class Look:
    """Everything in a chart that is not data."""

    surface: str
    ink: str
    soft: str  # second text colour
    grid: str
    axis: str
    mute: str  # data that is only context
    up: str
    down: str
    series: tuple[str, ...]


# the order is what keeps neighbours apart for colour-blind viewers
LOOKS = {
    "dark": Look("#191919", "#F4F4F5", "#B9BBC1", "#FFFFFF26", "#FFFFFF66", "#6F737C", "#53C556", "#FF6B6B", ("#338CED", "#E76624", "#00A888", "#D28E05", "#E24D8B", "#0AAC23", "#9887EF", "#EB6263")),
    "light": Look("#FFFFFF", "#191919", "#595C63", "#0000001C", "#00000059", "#A5A9B1", "#006C10", "#C22526", ("#257DE0", "#F47230", "#00B894", "#F2A600", "#EE7FAC", "#008A17", "#6A4CE2", "#EC4647")),
}  # fmt: skip

_BLIND = [
    np.array([[0.152286, 1.052583, -0.204868], [0.114503, 0.786281, 0.099216], [-0.003882, -0.048116, 1.051998]]),
    np.array([[0.367322, 0.860646, -0.227968], [0.280085, 0.672501, 0.047413], [-0.011820, 0.042940, 0.968881]]),
]  # protanopia and deuteranopia after Machado, Oliveira and Fernandes 2009, on linear RGB
_LMS = np.array([[0.4122214708, 0.5363325363, 0.0514459929], [0.2119034982, 0.6806995451, 0.1073969566], [0.0883024619, 0.2817188376, 0.6299787005]])
_LAB = np.array([[0.2104542553, 0.7936177850, -0.0040720468], [1.9779984951, -2.4285922050, 0.4505937099], [0.0259040371, 0.7827717662, -0.8086757660]])


def _linear(c: str) -> np.ndarray:
    v = np.array(parse_color(c)[:3])
    return np.where(v <= 0.04045, v / 12.92, ((v + 0.055) / 1.055) ** 2.4)


def _lab(lin: np.ndarray) -> np.ndarray:
    return _LAB @ np.cbrt(_LMS @ np.clip(lin, 0, 1))


@lru_cache(4096)
def distance(a: str, b: str) -> tuple[float, float]:
    """How far two colours are apart: for everyone, and for the red-green blind (the worse of two kinds)."""
    x, y = _linear(a), _linear(b)
    return float(np.linalg.norm(_lab(x) - _lab(y))) * 100, min(float(np.linalg.norm(_lab(m @ x) - _lab(m @ y))) * 100 for m in _BLIND)


def luminance(c: str) -> float:
    return float(_linear(c) @ np.array([0.2126, 0.7152, 0.0722]))


def contrast(a: str, b: str) -> float:
    hi, lo = sorted((luminance(a), luminance(b)), reverse=True)
    return (hi + 0.05) / (lo + 0.05)


def on(c: str) -> str:
    """Text inside a filled mark."""
    return "#0B0B0B" if contrast("#0B0B0B", c) > contrast("#FFFFFF", c) * 1.35 else "#FFFFFF"


def seen(c: str, surface: str, least: float = EDGE) -> str:
    """The same colour, moved towards white or black until it stands out from the ground."""
    if contrast(c, surface) >= least:
        return c
    to = np.array([1.0, 1.0, 1.0]) if luminance(surface) < 0.2 else np.zeros(3)
    v = np.array(parse_color(c)[:3])
    for k in np.linspace(0.05, 1, 20):
        q = v + (to - v) * k
        h = to_hex((float(q[0]), float(q[1]), float(q[2]), 1.0))
        if contrast(h, surface) >= least:
            return h
    return c


def series(n: int, given: list[str], look: Look) -> list[str]:
    """n colours: the given ones first, then from the palette whatever stays apart from those already taken."""
    out = [to_hex(parse_color(c)) for c in given[:n]]
    pool = [c for c in look.series if c not in out]
    while len(out) < n and pool:
        far = lambda c: all(distance(c, q)[0] >= APART for q in out)  # noqa: E731
        near = lambda c: not out or min(distance(c, out[-1])[0] / APART, distance(c, out[-1])[1] / BLIND) >= 1  # noqa: E731
        pick = next((c for c in pool if far(c) and near(c)), None) or next((c for c in pool if near(c)), None) or pool[0]
        out.append(pick)
        pool.remove(pick)
    return out + [look.mute] * (n - len(out))


def clash(colors: list[str]) -> tuple[int, int] | None:
    """The first two neighbours that some viewers cannot tell apart."""
    for i, (a, b) in enumerate(zip(colors, colors[1:])):
        d, blind = distance(a, b)
        if d < APART or blind < BLIND * 0.75:
            return i, i + 1
    return None
