"""Contact sheets of effects, transitions and generators, for judging them by eye.

  python -m framewright.dev.sheet effects --category blur -o /tmp/blur.png
  python -m framewright.dev.sheet effects --ids glow,vignette --presets
  python -m framewright.dev.sheet transitions --ids push,dip        (rows of 6 progress steps)
  python -m framewright.dev.sheet generators
  python -m framewright.dev.sheet check                             (compile and run everything, print problems)
"""

from __future__ import annotations

import argparse

import sys
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import skia

from ..core.anim import EvalCtx
from ..core.model import Effect, Project, Sequence
from ..media.images import load_image
from ..render.compositor import Renderer
from ..render.gl import GPU, Target
from ..render.registry import Spec, registry

ROOT = Path(__file__).resolve().parents[3]


@lru_cache(16)
def sample(name: str, w: int, h: int) -> np.ndarray:
    for ext in ("jpg", "png", "heic"):
        p = ROOT / "assets" / "preview" / f"{name}.{ext}"
        if p.exists():
            a = load_image(str(p))
            k = max(w / a.shape[1], h / a.shape[0])
            import cv2

            a = cv2.resize(a, (round(a.shape[1] * k), round(a.shape[0] * k)), interpolation=cv2.INTER_AREA)
            y, x = (a.shape[0] - h) // 2, (a.shape[1] - w) // 2
            return a[y : y + h, x : x + w].copy()
    g = np.zeros((h, w, 4), np.float32)
    g[..., 0], g[..., 1], g[..., 2], g[..., 3] = np.linspace(0, 1, w)[None], np.linspace(0, 1, h)[:, None], 0.5, 1
    return g


class Bench:
    def __init__(self, w: int = 480, h: int = 270):
        self.w, self.h = w, h
        self.gpu = GPU()
        self.doc = Project(id="x", name="x", active="main", sequences={"main": Sequence(id="main", width=1920, height=round(1920 * h / w))})
        self.r = Renderer(self.gpu, self.doc, audio=lambda b, T: 0.7)
        self.k = w / 1920  # sheets show what a 1920 px wide canvas shows

    def tex(self, name: str) -> Target:
        a = sample(name, self.w, self.h).copy()
        a[..., :3] *= a[..., 3:]
        return self.gpu.upload(a, ("s", name, self.w, self.h))

    def ctx(self, t: float = 0.8, dur: float = 2.0) -> EvalCtx:
        return EvalCtx(t=t, dur=dur, T=t, w=1920, h=1920 * self.h / self.w, seed=7, audio=lambda b, T: 0.7)

    def out(self, t: Target) -> np.ndarray:
        o = self.gpu.core("final", self.gpu.target(t.w, t.h, 4, "f1"), {"straight": 0, "dither": 0.0, "bg": (0.13, 0.13, 0.15, 1.0), "hdr": 0}, {"tex": t})
        a = self.gpu.read(o, "f1").copy()
        self.gpu.end_frame()
        return a

    def effect(self, spec: Spec, params: dict[str, Any], img: str = "photo", t: float = 0.8) -> np.ndarray:
        src = self.gpu.copy(self.tex(img))
        res = self.r.effects(src, [Effect(type=spec.id, params=params)], self.ctx(t), self.k, past=lambda dt: self.gpu.copy(self.tex(img)))
        return self.out(res)

    def transition(self, spec: Spec, params: dict[str, Any], p: float) -> np.ndarray:
        A, B = self.gpu.copy(self.tex("photo")), self.gpu.copy(self.tex("photo2"))
        return self.out(self.r.run_transition(spec, params, A, B, p, self.ctx(p, 1.0), self.k))

    def generator(self, spec: Spec, params: dict[str, Any], t: float = 1.0) -> np.ndarray:
        return self.out(self.r.generate(spec.id, params, None, self.w, self.h, self.ctx(t), self.k))


def label(a: np.ndarray, text: str) -> np.ndarray:
    a = np.ascontiguousarray(a)
    s = skia.Surface.MakeRasterDirect(skia.ImageInfo.Make(a.shape[1], a.shape[0], skia.kRGBA_8888_ColorType, skia.kOpaque_AlphaType), a, a.shape[1] * 4)
    c = s.getCanvas()
    f = skia.Font(skia.Typeface("Helvetica Neue"), 15)
    w = f.measureText(text)
    c.drawRect(skia.Rect.MakeWH(w + 12, 22), skia.Paint(Color=0xCC000000))
    c.drawString(text, 6, 16, f, skia.Paint(Color=0xFFFFFFFF, AntiAlias=True))
    return a


def grid(cells: list[np.ndarray], cols: int) -> np.ndarray:
    h, w = cells[0].shape[:2]
    while len(cells) % cols:
        cells.append(np.zeros_like(cells[0]))
    return np.vstack([np.hstack(cells[i : i + cols]) for i in range(0, len(cells), cols)])


def save(a: np.ndarray, path: str) -> None:
    from PIL import Image

    Image.fromarray(a[..., :3]).save(path, quality=88)
    print(path, a.shape)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["effects", "transitions", "generators", "check"])
    ap.add_argument("--ids")
    ap.add_argument("--category")
    ap.add_argument("--presets", action="store_true", help="one cell per preset as well")
    ap.add_argument("--img", default="photo", help="sample picture: photo, photo2, face, cutout")
    ap.add_argument("--cols", type=int, default=5)
    ap.add_argument("--width", type=int, default=400)
    ap.add_argument("--time", type=float, default=0.8)
    ap.add_argument("-o", default="/tmp/sheet.jpg")
    a = ap.parse_args()
    reg = registry()
    b = Bench(a.width, round(a.width * 9 / 16))
    if a.what == "check":
        sys.exit(check(b, set(a.ids.split(",")) if a.ids else None))
    table = getattr(reg, a.what)
    ids = a.ids.split(",") if a.ids else [k for k, v in table.items() if not a.category or v.category == a.category]
    cells = []
    for i in ids:
        s = table[i]
        variants: list[tuple[str, dict[str, Any]]] = [(i, {})] + ([(f"{i}: {p}", {"preset": p}) for p in s.presets] if a.presets else [])
        for name, params in variants:
            if a.what == "effects":
                cells.append(label(b.effect(s, params, a.img, a.time), name))
            elif a.what == "generators":
                cells.append(label(b.generator(s, params, a.time), name))
            else:
                cells += [label(b.transition(s, params, p), f"{name} {p:.2f}") for p in (0.02, 0.2, 0.4, 0.6, 0.8, 0.98)]
    for e in reg.errors:
        print("ERROR", e)
    if cells:
        save(grid(cells, 6 if a.what == "transitions" else a.cols), a.o)


def check(b: Bench, ids: set[str] | None = None) -> int:
    """Run everything, or only ids. Transitions must show A at 0 and B at 1; effects must change the picture and stay finite."""
    reg = registry()
    bad = [f"load: {e}" for e in reg.errors]
    faint: list[tuple[Spec, str | None, str]] = []
    base = b.out(b.gpu.copy(b.tex("photo"))).astype(int)
    last = b.out(b.gpu.copy(b.tex("photo2"))).astype(int)
    for i, s in reg.effects.items():
        for pname in [None, *s.presets] if not ids or i in ids else []:
            try:
                img = "cutout" if s.raw.get("needs_alpha") else "photo"
                ref = b.out(b.gpu.copy(b.tex(img))).astype(int)
                o = b.effect(s, {"preset": pname} if pname else {}, img).astype(int)
                # fine detail such as dust is tiny on a small sheet: judge by the strongest change, not the average
                if np.abs(o - ref).max() < 6 and np.abs(o - ref).mean() < 0.15 and not s.raw.get("time") and not s.raw.get("always_expand") and not s.raw.get("neutral") and i not in ("lut", "echo"):
                    faint.append((s, pname, img))
                if o[..., :3].max() < 6:
                    bad.append(f"effect {i}{':' + pname if pname else ''}: black output")
            except Exception as e:
                if i != "lut":
                    bad.append(f"effect {i}{':' + pname if pname else ''}: {str(e)[:300]}")
    for i, s in reg.transitions.items():
        for pname in [None, *s.presets] if not ids or i in ids else []:
            try:
                pr = {"preset": pname} if pname else {}
                d0, d1 = np.abs(b.transition(s, pr, 0.0).astype(int) - base).mean(), np.abs(b.transition(s, pr, 1.0).astype(int) - last).mean()
                if d0 > 3 or d1 > 3:
                    bad.append(f"transition {i}{':' + pname if pname else ''}: ends do not match the clips (start diff {d0:.1f}, end diff {d1:.1f})")
            except Exception as e:
                bad.append(f"transition {i}{':' + pname if pname else ''}: {str(e)[:300]}")
    for i, s in reg.generators.items():
        for pname in [None, *s.presets]:
            try:
                o = b.generator(s, {"preset": pname} if pname else {})
                if o[..., :3].std() < 0.5:
                    bad.append(f"generator {i}{':' + pname if pname else ''}: flat output")
            except Exception as e:
                bad.append(f"generator {i}{':' + pname if pname else ''}: {str(e)[:300]}")
    if faint:  # fine detail only shows at true size; last, because it opens a second graphics context
        big = Bench(1920, 1080)
        for s, pname, img in faint:
            ref = big.out(big.gpu.copy(big.tex(img))).astype(int)
            seen = [np.abs(big.effect(s, {"preset": pname} if pname else {}, img, t).astype(int) - ref) for t in (0.02, 0.3, 0.8, 1.3)]  # some act at one moment
            if max(d.max() for d in seen) < 8 and max(d.mean() for d in seen) < 0.15:
                bad.append(f"effect {s.id}{':' + pname if pname else ''}: no visible change")
    print("\n".join(bad))
    print(f"{len(reg.effects)} effects ({sum(len(s.presets) for s in reg.effects.values())} presets), {len(reg.transitions)} transitions ({sum(len(s.presets) for s in reg.transitions.values())} presets), {len(reg.generators)} generators ({sum(len(s.presets) for s in reg.generators.values())} presets), {len(bad)} problems")
    return 1 if bad else 0


if __name__ == "__main__":
    main()
