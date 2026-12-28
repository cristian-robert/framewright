"""3D scenes on the timeline."""

from __future__ import annotations

from typing import Any

from ..core.errors import UserError
from ..core.spoken import is_word
from ..render import scene3d as s3
from .fields import tidy
from .registry import Ed, op


@op("looks")
def scene3d(
    ed: Ed, objects: list[dict[str, Any]], at: Any = None, duration: Any = 5, camera: dict[str, Any] | None = None, light: str = "studio", floor: str | dict[str, Any] | None = None, background: str | None = None,
    lights: list[dict[str, Any]] | None = None, environment: str | None = None, options: dict[str, Any] | None = None, track: str | None = None, name: str = "3D",
) -> dict[str, Any]:  # fmt: skip
    """Add a real 3D scene as a clip (transparent unless background is a colour). One unit is about the height of a 3D text line; x right, y up,
    z towards the viewer. objects, each with exactly one of: text "HELLO" (font, weight, height, depth, bevel, side_color); shape
    box|sphere|cylinder|cone|torus|ring|plane|knot|crystal|capsule (size, radius); model asset id or path of a .glb/.gltf (scaled to one unit;
    animation, speed). All take: id, position [x,y,z], rotation [deg], scale, color, metalness, roughness, clearcoat, glass 0-1, emissive,
    image (asset on the surface: a plane with an image is a floating screen), opacity, spin [deg/s], float, parent, repeat {count,gap}.
    camera: leave position out and everything is framed for you; fov, orbit (deg around the target), tilt, zoom, roll, position, look_at. light: studio, soft, daylight, sunset, night, dramatic,
    neon, flat. floor: shadow, matte, glossy, grid or {type, color, y}. Numbers animate as everywhere:
    camera={"orbit":{"from":-25,"to":25,"ease":"in_out_sine"}}. Change it later with set(clip, "html.scene.camera.fov"=50)."""
    from .clips import add

    def file(v: str, kinds: tuple[str, ...]) -> str:
        a = ed.doc.assets.get(v) or next((q for q in ed.doc.assets.values() if q.name == v), None)
        if a is None:
            return v
        if a.kind not in kinds:
            raise UserError(f"{a.id} is {a.kind}, and a 3D object needs {' or '.join(kinds)}")
        return a.id if a.kind == "image" else a.path  # by its id, so that covers put on it later show here too

    if isinstance(floor, str):
        floor = {"type": floor}
    dur = ed.length(duration, ed.time(at) if at is not None else ed.seq.end())
    obs = [{**o, **{k: file(str(o[k]), kinds) for k, kinds in (("model", ("data",)), ("image", ("image",))) if o.get(k)}} for o in objects]
    scene = {"objects": obs, "camera": camera or {}, "light": light, "floor": floor, "background": background, "lights": lights, "environment": file(environment, ("image",)) if environment else None, **(options or {})}
    scene = tidy({k: v for k, v in scene.items() if v not in (None, {})}, ed.fps, dur)
    on_disk = lambda v: ed.doc.assets[v].path if v in ed.doc.assets else v
    s3.check({**scene, "objects": [{k: on_disk(v) if k == "image" else v for k, v in o.items()} for o in scene["objects"]]})
    r = add(ed, html={"scene": scene}, at=at if at is not None else ed.seq.end(), duration=duration if is_word(duration) else dur, track=track, name=name)
    return {**r, "objects": [o.get("id") or o.get("text") or o.get("shape") or "model" for o in obs]}
