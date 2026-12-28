"""Lottie animations (Bodymovin .json, .lottie, Telegram .tgs): read, edited and played by lottie-web during an HTML capture.

The capture covers the animation once, at its own length. Speed, looping, reverse and trims are ordinary clip timing on top of it, so they
never need a new capture. Slowed clips are captured with more frames, one for every frame that will be shown.
"""

from __future__ import annotations

import base64
import gzip
import json
import math
import mimetypes
import re
import zipfile
from functools import lru_cache
from pathlib import Path
from typing import Any

from ..core import anim
from ..core.color import parse_color, to_hex
from ..core.errors import UserError
from ..core.model import Clip, Sequence
from ..core.paths import REPO

HOME = REPO / "assets" / "lottie"
HOST = "http://lottie.local"
FIELDS = {"path", "text", "colors", "animation"}
WEIGHTS = {"thin": 100, "hairline": 100, "extralight": 200, "ultralight": 200, "light": 300, "medium": 500, "semibold": 600, "demibold": 600, "extrabold": 800, "ultrabold": 800, "bold": 700, "black": 900, "heavy": 900}


def _is(d: Any) -> bool:
    return isinstance(d, dict) and isinstance(d.get("layers"), list) and all(isinstance(d.get(k), (int, float)) for k in ("ip", "op", "fr"))


@lru_cache(16)
def _load(path: str, mtime: float, name: str | None) -> tuple[str, tuple[str, ...]]:
    """The animation as JSON with its pictures inside, and the names of all animations in the file."""
    f = Path(path)
    raw = f.read_bytes()
    if raw[:2] == b"\x1f\x8b":
        raw = gzip.decompress(raw)
    names: tuple[str, ...] = ()
    if raw[:2] == b"PK":
        with zipfile.ZipFile(f) as z:
            files = {n for n in z.namelist() if not n.endswith("/")}
            found = {Path(n).stem: n for n in sorted(files) if re.fullmatch(r"(animations|a)/[^/]+\.json", n)}
            listed = [str(a.get("id")) for a in json.loads(z.read("manifest.json")).get("animations", [])] if "manifest.json" in files else []
            names = tuple([n for n in listed if n in found] or found)
            if not names:
                raise UserError(f"{f.name} holds no animation")
            pick = name or names[0]
            if pick not in found:
                raise UserError(f"{f.name} has no animation {name!r}", f"Animations: {', '.join(names)}")
            d = json.loads(z.read(found[pick]))
            for a in d.get("assets") or []:
                if a.get("p") and not str(a["p"]).startswith("data:") and "layers" not in a:
                    got = next((n for n in files if Path(n).name == Path(str(a["p"])).name and n.split("/")[0] in ("images", "i")), None)
                    if got:
                        _inline(a, z.read(got), got)
    else:
        try:
            d = json.loads(raw)
        except ValueError:
            raise UserError(f"{f.name} is not a Lottie file") from None
        for a in d.get("assets") or [] if isinstance(d, dict) else []:
            if a.get("p") and not str(a["p"]).startswith("data:") and "layers" not in a:
                q = (f.parent / str(a.get("u", "")).lstrip("/") / str(a["p"])).resolve()
                if q.is_relative_to(f.parent.resolve()) and q.is_file():
                    _inline(a, q.read_bytes(), q.name)
    if name and not names:
        raise UserError(f"{f.name} holds a single animation", "Leave animation out; only .lottie packages can hold several")
    if not _is(d):
        raise UserError(f"{f.name} is not a Lottie animation", "A Lottie file is JSON exported by Bodymovin, or a .lottie package")
    return json.dumps(d), names


def _inline(a: dict[str, Any], data: bytes, name: str) -> None:
    a["p"], a["u"], a["e"] = f"data:{mimetypes.guess_type(name)[0] or 'image/png'};base64,{base64.b64encode(data).decode()}", "", 1


def load(path: str, name: str | None = None) -> dict[str, Any]:
    p = Path(path).expanduser()
    if not p.is_file():
        raise UserError(f"File not found: {p}")
    return json.loads(_load(str(p), p.stat().st_mtime, name)[0])


def is_lottie(p: Path) -> bool:
    if p.suffix.lower() in (".lottie", ".tgs"):
        return True
    if p.suffix.lower() != ".json" or p.stat().st_size > 80e6:
        return False
    head = p.read_text(errors="ignore")
    try:
        return '"layers"' in head and _is(json.loads(head))
    except ValueError:
        return False


# --------------------------------------------------------------------------- what is inside


def _layers(d: dict[str, Any]) -> list[dict[str, Any]]:
    return [q for part in [d, *(d.get("assets") or [])] for q in part.get("layers") or []]


def _texts(d: dict[str, Any]) -> list[tuple[str, list[dict[str, Any]]]]:
    """(layer name, its text documents)"""
    out = []
    for q in _layers(d):
        k = ((q.get("t") or {}).get("d") or {}).get("k")
        if q.get("ty") == 5 and isinstance(k, list):
            out.append((str(q.get("nm", "")), [f["s"] for f in k if isinstance(f.get("s"), dict)]))
    return out


def _paints(o: Any, out: list[list[float]]) -> None:
    """Every colour value (a mutable [r, g, b, ...] list) of fills, strokes and gradients inside ``o``."""
    if isinstance(o, list):
        for q in o:
            _paints(q, out)
        return
    if not isinstance(o, dict):
        return
    if o.get("ty") in ("fl", "st") and isinstance(o.get("c"), dict):
        out += _values(o["c"].get("k"))
    elif o.get("ty") in ("gf", "gs") and isinstance(o.get("g"), dict):
        for v in _values((o["g"].get("k") or {}).get("k")):
            out.append(_Stops(v, int(o["g"].get("p", 0))))  # type: ignore[arg-type]
    for k in ("shapes", "it"):
        _paints(o.get(k), out)


class _Stops:
    """The colours of one gradient, kept as [place, r, g, b, place, r, g, b, ...]."""

    def __init__(self, v: list[float], n: int):
        self.v, self.n = v, n


def _values(k: Any) -> list[list[float]]:
    if isinstance(k, list) and k and isinstance(k[0], dict):
        return [f[q] for f in k for q in ("s", "e") if isinstance(f.get(q), list)]
    return [k] if isinstance(k, list) and len(k) >= 3 else []


def _swatches(o: Any) -> list[tuple[list[float], int]]:
    """(list, offset) of every rgb triple in a layer's shapes."""
    found: list[Any] = []
    _paints(o, found)
    return [(q.v, i * 4 + 1) for q in found if isinstance(q, _Stops) for i in range(q.n) if len(q.v) >= i * 4 + 4] + [(q, 0) for q in found if not isinstance(q, _Stops)]


def _hex(v: list[float], i: int) -> str:
    r, g, b = v[i : i + 3]
    k = 255 if max(r, g, b) > 1.001 else 1  # files from before Bodymovin 4.1.9 count to 255
    return to_hex((r / k, g / k, b / k, 1.0))


def _docs_colours(docs: list[dict[str, Any]]) -> list[list[float]]:
    return [s[k] for s in docs for k in ("fc", "sc") if isinstance(s.get(k), list) and len(s[k]) >= 3]


def facts(path: str) -> dict[str, Any]:
    """Size, length and everything that can be replaced."""
    p = Path(path)
    d = load(path)
    names = _load(str(p), p.stat().st_mtime, None)[1]
    seen: dict[str, int] = {}
    for q in _layers(d):
        cols = [_hex(v, i) for v, i in _swatches(q)] + ([str(q["sc"]).upper()] if q.get("ty") == 1 and q.get("sc") else [])
        for c in cols:
            seen[c] = seen.get(c, 0) + 1
    texts = _texts(d)
    for _, docs in texts:
        for v in _docs_colours(docs):
            seen[_hex(v, 0)] = seen.get(_hex(v, 0), 0) + 1
    info: dict[str, Any] = {"lottie": str(d.get("v", "")), "layers": len(d["layers"]), "colors": sorted(seen, key=lambda c: -seen[c])[:24]}
    if texts:
        info["texts"] = {n or f"text {i}": str(docs[0].get("t", "")).replace("\r", "\n") for i, (n, docs) in enumerate(texts) if docs}
    if len(names) > 1:
        info["animations"] = list(names)
    if d.get("markers"):
        info["markers"] = [{"name": str(m.get("cm", "")), "t": round((m.get("tm", 0) - d["ip"]) / d["fr"], 3)} for m in d["markers"][:40]]
    fr = float(d["fr"]) or 30.0
    return {"width": max(1, round(d.get("w") or 512)), "height": max(1, round(d.get("h") or 512)), "fps": round(fr, 4), "duration": max(1 / fr, (d["op"] - d["ip"]) / fr), "info": info}


def edited(spec: dict[str, Any]) -> dict[str, Any]:
    """The animation with the clip's texts and colours put in."""
    bad = [k for k in spec if k not in FIELDS]
    if bad:
        raise UserError(f"html.lottie has no field {', '.join(map(repr, bad))}", f"Fields: {', '.join(sorted(FIELDS))}. Speed and looping: retime.speed, retime.loop")
    d = load(str(spec.get("path", "")), spec.get("animation"))
    texts = _texts(d)
    for key, new in (spec.get("text") or {}).items():
        hits = [docs for n, docs in texts if n == key] or [docs for _, docs in texts if any(str(s.get("t", "")).replace("\r", "\n") == key for s in docs)]
        if not hits:
            raise UserError(f"This animation has no text {key!r}", f"Texts: {', '.join(f'{n} ({str(docs[0].get("t", ""))!r})' for n, docs in texts if docs) or 'none; its words are drawn as shapes'}")
        for docs in hits:
            for s in docs:
                s["t"] = str(new).replace("\n", "\r")
        d.pop("chars", None)  # the file only carries outlines of the letters it had
    layers = _layers(d)
    for key, new in (spec.get("colors") or {}).items():
        r, g, b, _ = parse_color(new)
        named = [q for q in layers if q.get("nm") == key]
        n = 0
        if named:
            pool = named
            match = lambda h: True  # noqa: E731
        else:
            want = parse_color(key) if key.startswith("#") else None
            if want is None:
                raise UserError(f"This animation has no layer {key!r}", f"Colours can be replaced by value or by layer. Layers: {', '.join(sorted({str(q.get('nm')) for q in layers if q.get('nm')})[:40])}")
            pool = layers
            match = lambda h, want=want: all(abs(x - y) < 0.012 for x, y in zip(parse_color(h)[:3], want))  # noqa: E731
        for q in pool:
            spots = _swatches(q) + [(v, 0) for v in _docs_colours([f["s"] for f in ((q.get("t") or {}).get("d") or {}).get("k") or [] if isinstance(f.get("s"), dict)] if q.get("ty") == 5 else [])]
            for v, i in spots:
                if match(_hex(v, i)):
                    k = 255 if max(v[i : i + 3]) > 1.001 else 1
                    v[i : i + 3] = [r * k, g * k, b * k]
                    n += 1
            if q.get("ty") == 1 and q.get("sc") and match(str(q["sc"])):
                q["sc"] = to_hex((r, g, b, 1.0))
                n += 1
        if not n:
            raise UserError(f"Nothing in this animation has the colour {key}", f"Colours: {', '.join(facts(str(spec['path']))['info']['colors'])}")
    return d


@lru_cache(64)
def _head(spec: str, mtime: float) -> tuple[int, int, float, float]:
    d = edited(json.loads(spec))
    return max(1, round(d.get("w") or 512)), max(1, round(d.get("h") or 512)), float(d["fr"]) or 30.0, max(1.0, d["op"] - d["ip"])


def head(spec: dict[str, Any]) -> tuple[int, int, float, float, float]:
    """Width, height, frame rate, number of frames and file time. Checks the clip's texts and colours on the way."""
    p = Path(str(spec.get("path", ""))).expanduser()
    if not p.is_file():
        raise UserError(f"Lottie file not found: {p}")
    return *_head(json.dumps(spec, sort_keys=True), p.stat().st_mtime), p.stat().st_mtime


# --------------------------------------------------------------------------- capture


def _fonts(d: dict[str, Any], use: list[Path]) -> list[dict[str, Any]]:
    """Fonts of text that is not outlined in the file, found by name; close relatives stand in for missing ones."""
    from .fonts import get_font

    out = []
    for f in ((d.get("fonts") or {}).get("list") or []) if not d.get("chars") else []:
        style = str(f.get("fStyle", "")).lower().replace(" ", "")
        weight = int(f["fWeight"]) if str(f.get("fWeight", "")).isdigit() else next((w for k, w in WEIGHTS.items() if k in style), 400)
        italic = "italic" in style or "oblique" in style
        f["fPath"], f["origin"] = "", 0  # nothing is fetched from the net
        for fam in (str(f.get("fFamily", "")), "Inter"):
            try:
                p = Path(get_font(fam, weight, italic).info.path)
            except UserError:
                continue
            if p not in use:
                use.append(p)
            out.append({"family": f.get("fFamily") or f.get("fName"), "url": f"asset/{use.index(p)}/{p.suffix}", "weight": "100 900", "style": "italic" if italic else "normal"})
            break
    return out


def bake(spec: dict[str, Any]) -> tuple[dict[str, Any], bytes, list[Path]]:
    """What the page is told, the animation file it fetches, and the font files it may read."""
    d = edited(spec)
    use: list[Path] = []
    fonts = _fonts(d, use)
    return {"rate": d["fr"], "fonts": fonts}, json.dumps(d).encode(), use


def serve(url: str, data: bytes, use: list[Path]) -> tuple[bytes, str] | None:
    parts = url.removeprefix(HOST + "/").split("?")[0].split("/")
    if parts == ["animation.json"]:
        return data, "application/json"
    if parts[0] == "asset" and len(parts) > 1 and parts[1].isdigit() and int(parts[1]) < len(use):
        return use[int(parts[1])].read_bytes(), "font/ttf"
    if len(parts) == 1 and parts[0] in ("player.html", "lottie_svg.min.js"):
        return (HOME / parts[0]).read_bytes(), "text/html" if parts[0].endswith("html") else "text/javascript"
    return None


def capture_size(c: Clip, seq: Sequence, w: int, h: int) -> tuple[int, int]:
    """Pixels to draw at: sharp at the size the clip has on the canvas, in steps so that small changes reuse the capture."""
    k = min(seq.width / w, seq.height / h) if c.fit == "contain" else 1.0 if c.fit == "none" else max(seq.width / w, seq.height / h)
    if c.size is not None:
        k = max((anim.max_abs(c.size[0]) / w if isinstance(c.size, list) and c.size[0] is not None else 0), (anim.max_abs(c.size[1]) / h if isinstance(c.size, list) and len(c.size) > 1 and c.size[1] is not None else 0)) or k
    z = anim.max_abs(c.transform.scale, 1.0) if c.transform.scale != 1.0 else 1.0
    k *= 2.0 ** math.ceil(math.log2(max(0.125, min(4.0, z))) - 0.01)
    k = min(k, 3840 / max(w, h))
    return max(2, round(w * k / 2) * 2), max(2, round(h * k / 2) * 2)


def capture_rate(c: Clip, fps: float) -> float:
    """Frames a second to capture so that every shown frame has one of its own, whatever the speed."""
    r = c.retime
    if r.remap is not None or r.ramp:
        return min(240.0, fps * 2)
    v = max(0.01, r.speed)
    return min(240.0, fps / v * math.ceil(v - 1e-9))
