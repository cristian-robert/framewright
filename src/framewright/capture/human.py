"""Pacing that looks like a person. Every step draws from its own seeded numbers, so a take can be repeated exactly."""

from __future__ import annotations

import math
import random

PAUSES = {  # seconds: what a viewer needs to follow
    "open": (0.9, 1.5),  # a new page
    "look": (0.35, 0.8),  # before a tap
    "tap": (0.7, 1.3),  # after a tap, to see what it did
    "type": (0.35, 0.8),
    "scroll": (0.55, 1.1),
    "hover": (0.5, 0.9),
    "end": (1.1, 1.4),
}
PACES = {"calm": 1.4, "normal": 1.0, "quick": 0.6}


class Human:
    def __init__(self, seed: int, pace: str = "normal"):
        self.seed, self.k = seed, PACES[pace]

    def rng(self, step: int, what: str) -> random.Random:
        return random.Random(f"{self.seed}/{step}/{what}")

    def pause(self, step: int, kind: str) -> float:
        """The same for a step in every take, whatever was asked for before."""
        mood = [self.rng(i, f"pause {kind}").betavariate(1.6, 2.4) for i in range(step - 3, step + 1)]
        u = mood[-1]
        if max(mood) - min(mood) < 0.2:  # four alike in a row look like a machine
            u = 1.0 if u < 0.5 else 0.0
        lo, hi = PAUSES[kind]
        return (lo + (hi - lo) * u) * self.k

    def keys(self, step: int, text: str) -> list[float]:
        """Seconds to wait before each letter."""
        r, out = self.rng(step, "keys"), []
        for i, ch in enumerate(text):
            prev = text[i - 1] if i else ""
            d = 0.095 * math.exp(r.gauss(0, 0.32))
            if prev == ch:
                d *= 0.75  # the finger is already there
            if prev in " ":
                d *= 1.25
            if prev and prev in ".,!?@;:":
                d += r.uniform(0.08, 0.22)
            if i > 6 and r.random() < 0.035:
                d += r.uniform(0.2, 0.42)  # a thought
            out.append(min(0.7, max(0.035, d)) * (0.75 + 0.25 * self.k))
        return out

    def spot(self, step: int, box: tuple[float, float, float, float]) -> tuple[float, float]:
        """Where in a box (x, y, w, h) a person hits it: near the middle, never dead centre."""
        r, (x, y, w, h) = self.rng(step, "spot"), box
        near = lambda size: min(0.22 * size, 40.0) * max(-1.0, min(1.0, r.gauss(0, 0.45)))
        return x + w / 2 + near(w), y + h / 2 + near(h)

    def path(self, step: int, a: tuple[float, float], b: tuple[float, float], size: float) -> list[tuple[float, float, float]]:
        """The pointer's way from a to b: [(seconds from start, x, y), ...] at 120 points per second, slightly bent, slowing into the target."""
        r = self.rng(step, "path")
        dist = math.dist(a, b)
        if dist < 1:
            return [(0.0, *b)]
        dur = (0.22 + 0.13 * math.log2(1 + dist / max(12.0, size))) * r.uniform(0.92, 1.12) * self.k  # Fitts's law
        nx, ny = -(b[1] - a[1]) / dist, (b[0] - a[0]) / dist
        bend = dist * r.uniform(0.04, 0.13) * r.choice((-1, 1))
        c1 = (a[0] + (b[0] - a[0]) * 0.3 + nx * bend, a[1] + (b[1] - a[1]) * 0.3 + ny * bend)
        c2 = (a[0] + (b[0] - a[0]) * 0.75 + nx * bend * 0.6, a[1] + (b[1] - a[1]) * 0.75 + ny * bend * 0.6)
        n, out = max(2, round(dur * 120)), []
        for i in range(n + 1):
            u = (i / n) ** 0.85
            s = u * u * u * (10 - 15 * u + 6 * u * u)  # minimum jerk
            q = 1 - s
            out.append((dur * i / n, *(q**3 * a[k] + 3 * q * q * s * c1[k] + 3 * q * s * s * c2[k] + s**3 * b[k] for k in (0, 1))))
        return out

    def glides(self, step: int, dist: float, view: float, ms: float | None = None) -> list[dict[str, float]]:
        """A scroll as one glide or several flicks: [{px, ms, rest}]."""
        r = self.rng(step, "scroll")
        far = abs(dist)
        if far < 1:
            return []
        if ms:
            return [{"px": dist, "ms": float(ms), "rest": 0.0}]
        n = min(7, max(1, round(far / (view * 0.95))))  # a very long page gets longer flicks, not more
        parts = [r.uniform(0.8, 1.2) for _ in range(n)]
        out = []
        for i, p in enumerate(parts):
            px = far * p / sum(parts)
            out.append({"px": math.copysign(px, dist), "ms": (520 + 560 * min(2.2, px / view)) * r.uniform(0.92, 1.1) * self.k, "rest": 0.0 if i == n - 1 else r.uniform(60, 260) * self.k})
        return out
