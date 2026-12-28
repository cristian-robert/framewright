"""Effects, transitions and generators: GLSL files with a JSON header, plus Python-backed ones.

Header (first thing before each shader):
/*! {"id":"glow","name":"Glow","category":"light","desc":"...","tags":"dreamy soft",
     "params":{"radius":{"type":"float","default":40,"min":0,"max":400,"unit":"px","desc":"..."}},
     "passes":1, "expand":"radius*2", "inputs":{"blurred":{"op":"blur","radius":"radius","pre":true}},
     "presets":{"soft":{"radius":80}}} */

Param types: float, int, bool, color, vec2, enum (options), asset, angle, curve ([[x,y],...] sampled as texture(p_name, vec2(x,.5)).r, 0..1). "unit":"px" values are canvas px and are scaled for you.
Each param arrives as uniform p_<name>. Shaders define one of:
  vec4 effect(vec2 uv)        premultiplied in and out
  vec3 grade(vec3 c, vec2 uv) colour-only, straight alpha
  vec4 transition(vec2 uv)    uses getFrom(uv), getTo(uv), progress
  vec4 generate(vec2 uv)      makes a picture from nothing; with "sound" in the header it sees the mix, see sound.py
"""

from __future__ import annotations

import json
import re
import threading
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

from ..core.errors import UserError
from ..core.paths import sub
from .gl import SHADERS, read_shader, split_blocks


@dataclass
class Spec:
    id: str
    kind: str  # effect | transition | generator
    name: str
    category: str = "other"
    desc: str = ""
    tags: str = ""
    params: dict[str, dict[str, Any]] = field(default_factory=dict)
    passes: Any = 1
    expand: str | float = 0
    inputs: dict[str, dict[str, Any]] = field(default_factory=dict)
    presets: dict[str, dict[str, Any]] = field(default_factory=dict)
    source: str = ""
    entry: str = "effect"
    fn: Callable[..., Any] | None = None
    dur: float = 0.6
    raw: dict[str, Any] = field(default_factory=dict)

    def defaults(self) -> dict[str, Any]:
        return {k: v.get("default") for k, v in self.params.items()}

    def summary(self) -> dict[str, Any]:
        return {"id": self.id, "name": self.name, "category": self.category, "desc": self.desc, **({"presets": list(self.presets)} if self.presets else {})}

    def detail(self) -> dict[str, Any]:
        return {**self.summary(), "tags": self.tags, "params": self.params, "presets": self.presets}


GLSL_TYPES = {"float": "float", "angle": "float", "int": "int", "bool": "int", "enum": "int", "color": "vec4", "vec2": "vec2", "asset": "sampler2D", "curve": "sampler2D"}


def _uniforms(params: dict[str, dict[str, Any]], body: str) -> str:
    out = []
    for k, p in params.items():
        t = GLSL_TYPES[p["type"]]
        if not re.search(rf"uniform\s+\w+\s+p_{k}\b", body):
            out.append(f"uniform {t} p_{k};")
        if p["type"] in ("asset", "curve"):
            out.append(f"uniform int has_{k};")
    return "\n".join(out)


GRADE_MAIN = "\nvec4 effect(vec2 uv){vec4 c=unpre(texture(tex,uv));c.rgb=grade(c.rgb,uv);return pre(c);}"
TRANS_HEAD = """uniform sampler2D from_; uniform sampler2D to_; uniform float ratio;
vec4 getFrom(vec2 p){return texture(from_,p);} vec4 getTo(vec2 p){return texture(to_,p);}
vec4 getFromZ(vec2 p){vec2 i=step(vec2(0),p)*step(p,vec2(1));return texture(from_,p)*i.x*i.y;}
vec4 getToZ(vec2 p){vec2 i=step(vec2(0),p)*step(p,vec2(1));return texture(to_,p)*i.x*i.y;}
vec4 getFromM(vec2 p){return texture(from_,abs(mod(p+1.,2.)-1.));} vec4 getToM(vec2 p){return texture(to_,abs(mod(p+1.,2.)-1.));}
"""


def build(kind: str, meta: dict[str, Any], body: str) -> Spec:
    params = meta.get("params", {})
    for k, p in params.items():
        if p.get("type") not in GLSL_TYPES:
            raise ValueError(f"{meta['id']}.{k}: bad param type {p.get('type')!r}")
    head = _uniforms(params, body)
    for name in meta.get("inputs", {}):
        head += f"\nuniform sampler2D {name};"
    if meta.get("sound"):
        from .sound import header

        params, listen = header(meta, params)
        head = _uniforms(params, body) + "\n" + listen
    entry = {"effect": "effect", "transition": "transition", "generator": "generate"}[kind]
    if kind == "transition":
        head = TRANS_HEAD + head
    src = head + "\n" + body
    if kind == "effect" and re.search(r"vec3\s+grade\s*\(", body) and not re.search(r"vec4\s+effect\s*\(", body):
        src += GRADE_MAIN
    keys = ("name", "category", "desc", "tags", "passes", "expand", "inputs", "presets", "dur")
    return Spec(id=meta["id"], kind=kind, params=params, source=src, entry=entry, raw=meta, **{k: meta[k] for k in keys if k in meta} | {"name": meta.get("name", meta["id"].replace("_", " ").title())})


# Words GLSL 410 reserves that the GLSL ES 1.00 dialect of gl-transitions may use as names
_GL_RESERVED = "sample patch smooth flat active common partition filter input output noise1 noise2 noise3 noise4 buffer shared resource half fixed unsigned using external interface packed"
_GL_UNIFORM = re.compile(r"^[ \t]*uniform\s+(?:(?:lowp|mediump|highp)\s+)?(\w+)\s+(\w+)\s*(?:/\*\s*=\s*(.*?)\*/)?\s*;[ \t]*(?://[ \t]*=[ \t]*([^\n]*))?[^\n]*$", re.MULTILINE)
# Used when a gl-transitions shader wants a map and none is given: soft noise, 0..1
_GL_MAP = "vec4 gt_map(sampler2D s,int has,vec2 p){if(has==1)return texture(s,vec2(p.x,1.-p.y));float n=smoothstep(.2,.8,fbm(p*3.+11.));return vec4(n,smoothstep(.2,.8,fbm(p*3.+47.)),n,1);}\n"


@lru_cache(1)
def _gl_clashes() -> re.Pattern[str]:
    """Every name the shared header owns, as one pattern: the wrapped shader's own version is renamed."""
    common = re.sub(r"//[^\n]*", "", read_shader("core/common.glsl")) + TRANS_HEAD
    names = set(re.findall(r"^#define\s+(\w+)", common, re.MULTILINE)) | set(re.findall(r"^(?:in|out|uniform)\s+\w+\s+(\w+)", common, re.MULTILINE))
    names |= set(re.findall(r"(?:^|[;}])\s*(?:float|vec[234]|mat[234])\s+(\w+)\(", common, re.MULTILINE)) | set(_GL_RESERVED.split()) | {"transition", "effect", "main"}
    names -= {"progress", "ratio", "getFromColor", "getToColor"}
    return re.compile(rf"(?<![\w.])({'|'.join(sorted(names, key=len, reverse=True))})\b")


def _gl_params(src: str) -> tuple[dict[str, dict[str, Any]], str]:
    """Params of a gl-transitions shader (type, default, and the @range / @param notes above each) and the globals that carry them."""
    params: dict[str, dict[str, Any]] = {}
    decl = []
    for m in _GL_UNIFORM.finditer(src):
        t, name = m.group(1), m.group(2)
        if name in ("progress", "ratio"):
            continue
        if t == "sampler2D":
            params[name] = {"type": "asset", "default": None, "desc": "Picture that drives the look; soft noise when empty"}
            continue
        dv = re.split(r";|//|,\s*(?=[a-z])", (m.group(3) or m.group(4) or "").strip())[0]
        nums = [float(x) for x in re.findall(r"-?(?:\d+\.?\d*|\.\d+)(?:[eE]-?\d+)?", re.sub(r"[iub]?vec\d", "", dv))] or [0.0]
        p: dict[str, Any]
        if t in ("vec3", "vec4"):
            n = int(t[3])
            p = {"type": "color", "default": (nums * n)[:n] if len(nums) == 1 else nums[:n]}
            val = f"p_{name}.rgb" if n == 3 else f"p_{name}"
        elif t in ("vec2", "ivec2"):
            p, val = {"type": "vec2", "default": (nums * 2)[:2]}, f"{t}(p_{name})"
        elif t == "bool":
            p, val = {"type": "bool", "default": dv.startswith("true")}, f"(p_{name}==1)"
        elif t == "int":
            p, val = {"type": "int", "default": int(nums[0])}, f"p_{name}"
        else:
            p, val = {"type": "float", "default": nums[0]}, f"p_{name}"
        note = re.search(r"//\s*@(\w+)(?:\(([^)]*)\))?\s*([^\n]*)\n\s*$", src[: m.start()])
        if note:
            lim = [float(x) for x in re.findall(r"-?\d*\.?\d+", note.group(2) or "")]
            if note.group(1) == "range" and len(lim) >= 2 and p["type"] in ("int", "float"):
                p["min"], p["max"] = (int(lim[0]), int(lim[1])) if p["type"] == "int" else lim[:2]
            if note.group(3):
                p["desc"] = note.group(3).strip()
        params[name] = p
        decl.append(f"uniform {GLSL_TYPES[p['type']]} p_{name}; {t} {_gl_clashes().sub(r'gt_\1', name)}={val};")
    return params, "\n".join(decl)


def gl_transition(tid: str, src: str, meta: dict[str, Any]) -> Spec:
    """Wrap a gl-transitions.com shader (y up, bare uniforms, notes in comments) without editing it."""
    params, decl = _gl_params(src)
    info = {k.lower(): v.strip() for k, v in re.findall(r"^\s*//\s*(Description|Tags|Author)\s*:\s*([^\n]*)", src, re.MULTILINE | re.IGNORECASE)}
    body = _GL_UNIFORM.sub("", src)
    for name, p in params.items():
        if p["type"] == "asset":
            body = re.sub(rf"\btexture(?:2D)?\s*\(\s*{name}\s*,", f"gt_map(p_{name},has_{name},", body)
            decl = f"uniform sampler2D p_{name}; uniform int has_{name};\n" + decl
    body = re.sub(r"\btexture2D\b", "texture", re.sub(r"^\s*precision\s[^\n]*$", "", body, flags=re.MULTILINE))
    body = _gl_clashes().sub(r"gt_\1", body)
    # The collection's rule is straight alpha in and out. Shaders that never touch alpha blend better in our premultiplied colours.
    i, o = ("unpre", "pre") if re.search(r"\bpm\s*\(|/\s*(?:max\s*\(\s*)?\w+\.a\b", src) else ("", "")
    source = (
        TRANS_HEAD
        + _GL_MAP
        + f"vec4 getFromColor(vec2 p){{return {i}(texture(from_,vec2(p.x,1.-p.y)));}}\nvec4 getToColor(vec2 p){{return {i}(texture(to_,vec2(p.x,1.-p.y)));}}\n"
        + decl + "\n" + body
        + f"\nvec4 transition(vec2 uv){{return {o}(gt_transition(vec2(uv.x,1.-uv.y)));}}"
    )  # fmt: skip
    tags = f"{info.get('tags', '')} gl-transitions".replace(",", "").strip()
    return Spec(
        id=tid, kind="transition", name=meta.get("name", tid), category=meta.get("category", "stylised"), desc=meta.get("desc") or info.get("description", ""),
        tags=tags, params=params, source=source, entry="transition", dur=float(meta.get("dur", 1.0)), raw={**meta, "author": info.get("author", "")},
    )  # fmt: skip


def _gl_folder(folder: Path, errors: list[str]) -> Iterator[Spec]:
    """The gl-transitions collection. map.json beside the shaders gives category, length, and any id change or skip."""
    index = json.loads((folder / "map.json").read_text()) if (folder / "map.json").exists() else {}
    cat = {n: c for c, names in index.get("categories", {}).items() for n in names.split()}
    dur = {n: float(d) for d, names in index.get("dur", {}).items() for n in names.split()}
    for p in sorted(folder.glob("*.glsl")):
        stem = p.stem
        if stem in index.get("skip", {}):
            continue
        words = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", " ", stem).replace("_", " ").replace("-", " ")
        tid = index.get("ids", {}).get(stem) or words.lower().replace(" ", "_")
        c = cat.get(stem, "stylised")
        name = words[:1].upper() + words[1:]
        meta = {"name": f"{name} (GL)" if stem in index.get("ids", {}) else name, "category": c, "dur": dur.get(stem, dur.get(c, 1.0)), "desc": index.get("desc", {}).get(stem)}
        try:
            yield gl_transition(tid, p.read_text(), meta)
        except (ValueError, IndexError, OSError) as e:
            errors.append(f"gl/{p.name}: {e}")


class Registry:
    def __init__(self) -> None:
        self.lock = threading.RLock()
        self.effects: dict[str, Spec] = {}
        self.transitions: dict[str, Spec] = {}
        self.generators: dict[str, Spec] = {}
        self.errors: list[str] = []
        self.stamp: tuple[Any, ...] = ()
        self.load()

    def _dirs(self, folder: str) -> list[Path]:
        return [SHADERS / folder, sub("custom", folder)]

    def load(self) -> None:
        with self.lock:
            files = {f: sorted(p for d in self._dirs(f) if d.exists() for p in d.rglob("*.glsl")) for f in ("effects", "transitions", "generators")}
            stamp = tuple((str(p), p.stat().st_mtime) for ps in [*files.values(), sorted((SHADERS / "transitions" / "gl").glob("*.json"))] for p in ps)
            if stamp == self.stamp:
                return
            self.stamp = stamp
            self.errors = []
            for folder, table, kind in (("effects", self.effects, "effect"), ("transitions", self.transitions, "transition"), ("generators", self.generators, "generator")):
                table.clear()
                for gl in sorted({p.parent for p in files[folder] if p.parent.name == "gl"}):
                    try:
                        table.update({g.id: g for g in _gl_folder(gl, self.errors)})
                    except ValueError as e:
                        self.errors.append(f"{gl}/map.json: {e}")
                for p in files[folder]:
                    if p.parent.name == "gl":
                        continue
                    try:
                        for meta, body in split_blocks(p.read_text()):
                            meta.setdefault("category", p.stem)
                            table[meta["id"]] = build(kind, meta, body)
                    except Exception as e:
                        self.errors.append(f"{p.name}: {e}")
            from . import builtin, particles

            for s in [*builtin.SPECS, particles.SPEC]:
                getattr(self, s.kind + "s")[s.id] = s

    def get(self, kind: str, eid: str) -> Spec:
        table: dict[str, Spec] = getattr(self, kind + "s")
        s = table.get(eid)
        if s is None:
            self.load()
            s = table.get(eid)
        if s is None:
            words = [w for w in re.split(r"[_\s]+", eid.lower()) if len(w) > 2]
            near = [k for k, v in table.items() if any(w in k or w in v.name.lower() or w in v.tags for w in words)][:12]
            raise UserError(f"Unknown {kind} {eid!r}", f"Close matches: {', '.join(near) or 'none'}. catalog(kind='{kind}s', query=...) searches all {len(table)}.")
        return s


_reg: Registry | None = None
_lock = threading.Lock()


def registry() -> Registry:
    global _reg
    with _lock:
        if _reg is None:
            _reg = Registry()
        return _reg


def resolve_params(spec: Spec, given: dict[str, Any]) -> dict[str, Any]:
    """Defaults, then the named preset, then explicit values. Unknown names are an error, not silence."""
    out = spec.defaults()
    g = dict(given)
    pre = g.pop("preset", None)
    if pre:
        if pre not in spec.presets:
            raise UserError(f"{spec.id} has no preset {pre!r}", f"Presets: {', '.join(spec.presets) or 'none'}")
        out.update(spec.presets[pre])
    bad = [k for k in g if k not in spec.params]
    if bad:
        raise UserError(f"{spec.id} has no parameter {', '.join(map(repr, bad))}", f"Parameters: {', '.join(spec.params) or 'none'}")
    out.update(g)
    return out
