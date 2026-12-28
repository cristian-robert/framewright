"""3D scenes: models, extruded text, shapes, lights and a camera, described as data and drawn by three.js during an HTML capture.

Every number may be animated like any other field. The values are worked out here, once per frame, by the editor's own keyframe engine and
handed to the page as plain lists, so eases and expressions mean the same thing in 2D and 3D.
"""

from __future__ import annotations

import json
import mimetypes
from pathlib import Path
from typing import Any
from urllib.parse import quote, unquote, urlparse

import skia

from ..core.anim import EvalCtx, evaluate, is_animated
from ..core.errors import UserError
from ..core.paths import REPO

THREE = REPO / "assets" / "three"
HOST = "http://scene.local"
SHAPES = ("box", "sphere", "cylinder", "cone", "torus", "ring", "plane", "knot", "crystal", "capsule")
LIGHTS = ("studio", "soft", "daylight", "sunset", "night", "dramatic", "neon", "flat")
FLOORS = ("none", "shadow", "matte", "glossy", "grid")
OBJECT = {
    "id", "model", "shape", "text", "font", "weight", "italic", "height", "depth", "bevel", "size", "radius", "thickness", "aspect", "position", "rotation", "scale", "opacity", "color", "side_color", "metalness",
    "roughness", "clearcoat", "glass", "emissive", "emissive_intensity", "wireframe", "image", "spin", "float", "repeat", "parent", "shadow", "animation", "speed", "normalise",
}  # fmt: skip
CAMERA = {"position", "look_at", "fov", "orbit", "tilt", "zoom", "roll"}
SCENE = {"objects", "camera", "light", "lights", "floor", "background", "environment", "show_environment", "environment_blur", "environment_intensity", "exposure", "tone", "fog"}
LAMP = {"type", "color", "intensity", "position", "look_at", "angle", "softness", "shadow"}


def _only(d: dict[str, Any], known: set[str], what: str) -> None:
    bad = [k for k in d if k not in known]
    if bad:
        raise UserError(f"{what} has no field {', '.join(map(repr, bad))}", f"Fields: {', '.join(sorted(known))}")


def check(s: dict[str, Any]) -> None:
    """Refuse what the page could not draw, with the reason."""
    _only(s, SCENE, "3D scene")
    if not s.get("objects"):
        raise UserError("A 3D scene needs objects", '[{"text":"HELLO"}] or [{"shape":"sphere"}] or [{"model":"/path/to/file.glb"}]')
    if s.get("light", "studio") not in LIGHTS:
        raise UserError(f"Unknown light {s['light']!r}", f"Lights: {', '.join(LIGHTS)}")
    if s.get("floor") and s["floor"].get("type", "shadow") not in FLOORS:
        raise UserError(f"Unknown floor {s['floor'].get('type')!r}", f"Floors: {', '.join(FLOORS)}")
    _only(s.get("camera") or {}, CAMERA, "3D camera")
    for q in s.get("lights") or []:
        _only(q, LAMP, "3D light")
    ids = {o.get("id") for o in s["objects"]}
    for i, o in enumerate(s["objects"]):
        _only(o, OBJECT, f"3D object {i}")
        kinds = [k for k in ("model", "shape", "text") if o.get(k)]
        if len(kinds) != 1:
            raise UserError(f"3D object {i} needs exactly one of model, shape or text", f"Shapes: {', '.join(SHAPES)}")
        if o.get("shape") and o["shape"] not in SHAPES:
            raise UserError(f"Unknown 3D shape {o['shape']!r}", f"Shapes: {', '.join(SHAPES)}")
        if o.get("model") and Path(o["model"]).suffix.lower() not in (".glb", ".gltf"):
            raise UserError(f"3D models must be .glb or .gltf, not {Path(o['model']).suffix or 'a file without extension'}", "Blender and most 3D tools export glTF binary (.glb)")
        for k in ("model", "image"):
            if o.get(k) and not Path(o[k]).expanduser().exists():
                raise UserError(f"File not found: {o[k]}")
        if o.get("parent") and (o["parent"] not in ids or o["parent"] == o.get("id")):
            raise UserError(f"3D object {i} has no parent {o['parent']!r}", f"Ids: {', '.join(str(q) for q in ids if q) or 'give objects an id first'}")
        if o.get("repeat") and len(o["repeat"].get("count", [])) != 3:
            raise UserError("repeat needs count=[x, y, z]", 'e.g. {"count":[5,1,5],"gap":1.5}')


def files(s: dict[str, Any]) -> list[Path]:
    return [Path(p).expanduser().resolve() for p in [s.get("environment"), *(o.get(k) for o in s["objects"] for k in ("model", "image"))] if p]


def svg_path(p: skia.Path) -> str:
    """Path data of an outline, with conics turned into quads."""
    out: list[str] = []
    it = skia.Path.Iter(p, False)
    f = lambda *q: " ".join(f"{a.x():.4f} {a.y():.4f}" for a in q)  # noqa: E731
    while True:
        verb, pts = it.next()
        if verb == skia.Path.kDone_Verb:
            break
        if verb == skia.Path.kMove_Verb:
            out.append("M" + f(pts[0]))
        elif verb == skia.Path.kLine_Verb:
            out.append("L" + f(pts[1]))
        elif verb == skia.Path.kQuad_Verb:
            out.append("Q" + f(pts[1], pts[2]))
        elif verb == skia.Path.kConic_Verb:
            q = skia.Path.ConvertConicToQuads(pts[0], pts[1], pts[2], it.conicWeight(), 2)
            out += ["Q" + f(q[i], q[i + 1]) for i in range(1, len(q) - 1, 2)]
        elif verb == skia.Path.kCubic_Verb:
            out.append("C" + f(pts[1], pts[2], pts[3]))
        elif verb == skia.Path.kClose_Verb:
            out.append("Z")
    return "".join(out)


def text_outline(o: dict[str, Any]) -> tuple[str, float]:
    """Outline of a 3D text, one unit per line height; letters come from the same shaping as 2D text."""
    from ..core.model import TextSpec
    from .text import layout_text

    spec = TextSpec(text=str(o["text"]), size=100, font=o.get("font", "Montserrat"), weight=o.get("weight", 900), italic=o.get("italic", False), align="center", max_width=None)
    lay = layout_text(spec, EvalCtx(t=0, dur=1))
    k = float(o.get("height", 1.0)) / 100
    whole = skia.Path()
    for c in lay.clusters:
        whole.addPath(c.path())
    whole = skia.Simplify(whole) or whole if hasattr(skia, "Simplify") else whole
    whole.transform(skia.Matrix.Scale(k, k))
    if whole.isEmpty():
        raise UserError(f"The font has no outlines for {o['text']!r}", "Emoji and bitmap fonts cannot be extruded")
    return svg_path(whole), k


def bake(s: dict[str, Any], fps: float, n: int, w: int, h: int) -> tuple[dict[str, Any], list[Path]]:
    """The scene as the page wants it: values per frame, outlines instead of text, addresses instead of paths."""
    check(s)
    use: list[Path] = []

    def url(p: str) -> str:
        f = Path(p).expanduser().resolve()
        if f not in use:
            use.append(f)
        return f"{HOST}/asset/{use.index(f)}/{quote(f.name)}"

    def walk(v: Any) -> Any:
        if is_animated(v):
            vals = [evaluate(v, EvalCtx(t=i / fps, dur=n / fps, T=i / fps, fps=fps, w=w, h=h)) for i in range(n)]
            return {"f": [[round(float(q), 5) for q in x] if isinstance(x, (list, tuple)) else round(float(x), 5) if isinstance(x, (int, float)) else x for x in vals]}
        if isinstance(v, dict):
            return {k: walk(q) for k, q in v.items()}
        return [walk(q) for q in v] if isinstance(v, list) else v

    out = json.loads(json.dumps(s))
    if out.get("environment"):
        out["environment"] = url(out["environment"])
    for o in out["objects"]:
        for k in ("model", "image"):
            if o.get(k):
                o[k] = url(o[k])
        if o.get("text"):
            o["text_path"], _ = text_outline(o)
        if o.get("shape") == "plane" and o.get("image") and "size" not in o and "aspect" not in o:
            from ..media.images import load_image

            a = load_image(str(use[int(o["image"].split("/")[4])]), 64)
            o["aspect"] = round(a.shape[1] / a.shape[0], 4)
    return walk(out), use


def serve(url: str, use: list[Path]) -> tuple[bytes, str] | None:
    """What the page may read: three.js, and the scene's own files with their neighbours (a .gltf keeps its textures beside it)."""
    parts = [unquote(q) for q in urlparse(url).path.strip("/").split("/")]
    if parts[0] == "asset" and len(parts) > 2 and parts[1].isdigit() and int(parts[1]) < len(use):
        root = use[int(parts[1])].parent
        f = root.joinpath(*parts[2:]).resolve()
    else:
        root = THREE
        f = root.joinpath(*parts).resolve()
    if not f.is_relative_to(root.resolve()) or not f.is_file():
        return None
    kind = {".js": "text/javascript", ".glb": "model/gltf-binary", ".gltf": "model/gltf+json", ".html": "text/html"}.get(f.suffix.lower()) or mimetypes.guess_type(f.name)[0] or "application/octet-stream"
    return f.read_bytes(), kind
