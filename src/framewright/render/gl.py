"""Thin GPU layer: programs, pooled float render targets, uploads. One instance per thread."""

from __future__ import annotations

import json
import re
from collections import OrderedDict
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

import moderngl
import numpy as np

SHADERS = Path(__file__).parent / "shaders"
VERT = "#version 410\nin vec2 p;out vec2 uv;void main(){uv=p*.5+.5;gl_Position=vec4(p,0.,1.);}"


@lru_cache(64)
def read_shader(rel: str) -> str:
    return (SHADERS / rel).read_text()


def split_blocks(src: str) -> list[tuple[dict[str, Any], str]]:
    """Files hold many shaders, each introduced by a /*! {json} */ header."""
    out = []
    parts = re.split(r"/\*!\s*(\{.*?\})\s*\*/", src, flags=re.S)
    for head, body in zip(parts[1::2], parts[2::2]):
        out.append((json.loads(head), body.strip()))
    return out


@lru_cache(4)
def core_blocks(rel: str) -> dict[str, str]:
    return {m["id"]: body for m, body in split_blocks(read_shader(rel))}


class Target:
    """A texture you can draw into. ``w``/``h`` are its pixels."""

    __slots__ = ("cached", "fbo", "h", "key", "mips", "tex", "w")

    def __init__(self, tex: moderngl.Texture, fbo: moderngl.Framebuffer | None, key: tuple[int, int, int, str]):
        self.tex, self.fbo, self.key = tex, fbo, key
        self.w, self.h = tex.size
        self.mips = False
        self.cached = False


class ShaderError(Exception):
    pass


class GPU:
    def __init__(self, pool_mb: int = 1500):
        self.ctx = moderngl.create_standalone_context(require=410)
        self.ctx.gc_mode = "context_gc"
        self.quad = self.ctx.buffer(np.array([-1, -1, 1, -1, -1, 1, 1, 1], "f4").tobytes())
        self.progs: dict[str, tuple[moderngl.Program, moderngl.VertexArray]] = {}
        self.free: dict[tuple[int, int, int, str], list[Target]] = {}
        self.spare: dict[tuple[int, int, int, str], list[Target]] = {}  # uploaded textures: no framebuffer, so never handed out as targets
        self.live: set[Target] = set()
        self.uploads: OrderedDict[Any, Target] = OrderedDict()
        self.uploads_mb = 0.0
        self.pool_mb = pool_mb
        self.max_size = min(16384, self.ctx.info["GL_MAX_TEXTURE_SIZE"])
        self.renderer = self.ctx.info["GL_RENDERER"]
        self.blank = self.solid((0.0, 0.0, 0.0, 0.0), 4, 4)
        self.blank.cached = True

    # ---- programs

    def program(self, source: str) -> tuple[moderngl.Program, moderngl.VertexArray]:
        hit = self.progs.get(source)
        if hit is None:
            try:
                prog = self.ctx.program(vertex_shader=VERT, fragment_shader=source)
            except moderngl.Error as e:
                raise ShaderError(str(e)) from None
            hit = (prog, self.ctx.vertex_array(prog, [(self.quad, "2f", "p")]))
            self.progs[source] = hit
        return hit

    def full_source(self, body: str, entry: str = "effect") -> str:
        common = read_shader("core/common.glsl")
        if "void main" in body:
            return common + "\n" + body
        return f"{common}\n{body}\nvoid main(){{fragColor={entry}(uv);}}"

    # ---- targets

    def target(self, w: int, h: int, comp: int = 4, dtype: str = "f2") -> Target:
        w, h = max(1, min(self.max_size, int(w))), max(1, min(self.max_size, int(h)))
        key = (w, h, comp, dtype)
        pool = self.free.get(key)
        if pool:
            t = pool.pop()
            t.mips = False
        else:
            tex = self.ctx.texture((w, h), comp, dtype=dtype)
            tex.repeat_x = tex.repeat_y = False
            tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
            t = Target(tex, self.ctx.framebuffer([tex]), key)
        self.live.add(t)
        return t

    def release(self, *ts: Target | None) -> None:
        for t in ts:
            if t is not None and t in self.live and not t.cached:
                self.live.discard(t)
                if t.mips:
                    t.tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
                    t.mips = False
                (self.free if t.fbo is not None else self.spare).setdefault(t.key, []).append(t)

    def end_frame(self) -> None:
        for t in list(self.live):
            self.release(t)
        total = sum(k[0] * k[1] * k[2] * (1 if k[3] == "f1" else 2) * len(v) for d in (self.free, self.spare) for k, v in d.items()) / 1e6
        if total > self.pool_mb:
            for v in [*self.free.values(), *self.spare.values()]:
                while len(v) > 1:
                    t = v.pop()
                    if t.fbo:
                        t.fbo.release()
                    t.tex.release()
            if total > self.pool_mb * 2:
                self.drop_pool()

    def drop_pool(self) -> None:
        for v in [*self.free.values(), *self.spare.values()]:
            for t in v:
                if t.fbo:
                    t.fbo.release()
                t.tex.release()
        self.free.clear()
        self.spare.clear()

    # ---- drawing

    def draw(self, dst: Target, source: str, uniforms: dict[str, Any], textures: dict[str, Target | moderngl.Texture], clear: bool = False, blend: bool | Literal["erase", "add"] = False) -> Target:
        """blend: over what is there. "erase" takes away as much as the alpha drawn, "add" puts it on top: the two together replace, also where the new picture is see-through."""
        prog, vao = self.program(source)
        assert dst.fbo is not None
        dst.fbo.use()
        if clear:
            self.ctx.clear(0, 0, 0, 0)
        unit = 0
        for name, t in textures.items():
            if name in prog:
                tex = t.tex if isinstance(t, Target) else t
                tex.use(unit)
                prog[name] = unit
                unit += 1
        if "res" in prog and "res" not in uniforms:
            prog["res"] = (float(dst.w), float(dst.h))
        for name, v in uniforms.items():
            if name in prog:
                self._set(prog[name], v)
        if blend:
            self.ctx.enable(moderngl.BLEND)
            self.ctx.blend_func = {"erase": (moderngl.ZERO, moderngl.ONE_MINUS_SRC_ALPHA), "add": (moderngl.ONE, moderngl.ONE)}.get(str(blend), (moderngl.ONE, moderngl.ONE_MINUS_SRC_ALPHA))
        else:
            self.ctx.disable(moderngl.BLEND)
        vao.render(moderngl.TRIANGLE_STRIP)
        dst.mips = False
        return dst

    @staticmethod
    def _set(u: Any, v: Any) -> None:
        if isinstance(v, np.ndarray):
            data = v.astype("i4" if v.dtype.kind in "iu" else "f4").tobytes()
            size = u.array_length * u.dimension * 4
            if len(data) < size:
                data = data + b"\0" * (size - len(data))
            u.write(data[:size])
        elif isinstance(v, bool):
            u.value = int(v)
        else:
            try:
                u.value = v
            except Exception as e:
                raise ShaderError(f"uniform {u.name}: cannot set {v!r} ({e})") from None

    def core(self, block: str, dst: Target, uniforms: dict[str, Any], textures: dict[str, Any]) -> Target:
        return self.draw(dst, self.full_source(core_blocks("core/misc.glsl")[block]), uniforms, textures)

    def copy(self, src: Target, w: int | None = None, h: int | None = None) -> Target:
        return self.core("copy", self.target(w or src.w, h or src.h), {}, {"tex": src})

    def solid(self, c: tuple[float, float, float, float], w: int, h: int) -> Target:
        t = self.target(w, h)
        assert t.fbo is not None
        t.fbo.use()
        self.ctx.disable(moderngl.BLEND)
        t.fbo.clear(c[0] * c[3], c[1] * c[3], c[2] * c[3], c[3])
        return t

    def mipmaps(self, t: Target) -> None:
        if not t.mips:
            t.tex.build_mipmaps()
            t.tex.filter = (moderngl.LINEAR_MIPMAP_LINEAR, moderngl.LINEAR)
            t.tex.anisotropy = 8.0
            t.mips = True

    def blur(self, src: Target, sigma: float, sigma_y: float | None = None) -> Target:
        """Gaussian of any size: large radii run on a downsampled copy."""
        sy = sigma if sigma_y is None else sigma_y
        if sigma < 0.3 and sy < 0.3:
            return self.copy(src)
        big = max(sigma, sy)
        step = 1
        while big / step > 9 and step < 64:
            step *= 2
        cur = src
        tmp: list[Target] = []
        s = 1
        while s < step:
            s *= 2
            nxt = self.copy(cur, max(2, (cur.w + 1) // 2), max(2, (cur.h + 1) // 2))
            tmp.append(nxt)
            cur = nxt
        kx, ky = cur.w / src.w, cur.h / src.h
        for axis, sig in (((1.0, 0.0), sigma * kx), ((0.0, 1.0), sy * ky)):
            if sig >= 0.3:
                nxt = self.core("blur1d", self.target(cur.w, cur.h), {"dir": axis, "sigma": sig}, {"tex": cur})
                tmp.append(nxt)
                cur = nxt
        if step > 1:
            out = self.core("upcubic", self.target(src.w, src.h), {}, {"tex": cur})
        else:
            out = cur if cur is not src else self.copy(src)
            if out in tmp:
                tmp.remove(out)
        self.release(*tmp)
        return out

    # ---- uploads

    def upload(self, a: np.ndarray, key: Any = None) -> Target:
        """Array -> texture. uint8 and uint16 stay normalised integers, float becomes half float."""
        if key is not None and key in self.uploads:
            self.uploads.move_to_end(key)
            return self.uploads[key]
        if a.ndim == 2:
            a = a[..., None]
        h, w, comp = a.shape
        dtype = {"uint8": "f1", "uint16": "nu2", "float16": "f2", "float32": "f2"}[a.dtype.name]
        if a.dtype == np.float32:
            a = a.astype(np.float16)
        tkey = (w, h, comp, dtype)
        pool = self.spare.get(tkey) if key is None else None
        if pool:
            t = pool.pop()
            t.tex.write(np.ascontiguousarray(a).tobytes(), alignment=1)
            t.mips = False
        else:
            tex = self.ctx.texture((w, h), comp, np.ascontiguousarray(a).tobytes(), alignment=1, dtype=dtype)
            tex.repeat_x = tex.repeat_y = False
            tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
            t = Target(tex, None, tkey)
        if key is None:
            self.live.add(t)
            return t
        t.cached = True
        self.uploads[key] = t
        self.uploads_mb += a.nbytes / 1e6
        while self.uploads_mb > self.pool_mb and len(self.uploads) > 4:
            _, old = self.uploads.popitem(last=False)
            self.uploads_mb -= old.w * old.h * old.key[2] * (1 if old.key[3] == "f1" else 2) / 1e6
            old.tex.release()
        return t

    def keep(self, t: Target, key: Any) -> Target:
        """Move a rendered target into the upload cache."""
        self.live.discard(t)
        t.cached = True
        self.uploads[key] = t
        self.uploads_mb += t.w * t.h * t.key[2] * (1 if t.key[3] == "f1" else 2) / 1e6
        return t

    def lut3d(self, table: np.ndarray, key: Any) -> moderngl.Texture:
        k = ("lut3d", key)
        if k not in self.uploads:
            n = table.shape[0]
            tex = self.ctx.texture3d((n, n, n), 4, np.column_stack([table.reshape(-1, 3), np.ones(n**3)]).astype("f2").tobytes(), dtype="f2")
            tex.repeat_x = tex.repeat_y = tex.repeat_z = False
            t = Target.__new__(Target)
            t.tex, t.fbo, t.key, t.w, t.h, t.mips, t.cached = tex, None, (n, n * n, 4, "f2"), n, n * n, False, True
            self.uploads[k] = t
        self.uploads.move_to_end(k)
        return self.uploads[k].tex

    def read(self, t: Target, dtype: str = "f4") -> np.ndarray:
        assert t.fbo is not None
        raw = t.fbo.read(components=t.key[2], dtype=dtype, alignment=1)
        return np.frombuffer(raw, {"f4": np.float32, "f2": np.float16, "f1": np.uint8, "u2": np.uint16}[dtype]).reshape(t.h, t.w, t.key[2])
