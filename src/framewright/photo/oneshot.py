"""One call, finished photo: the engine behind the ``photo`` tool."""

from __future__ import annotations

import time
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

import cv2
import numpy as np

from ..core.errors import UserError
from ..core.written import ours, remember
from . import compose, cull, geometry, merge, metadata, output, private, recipes, retouch, see, sky, tone
from .base import Pic, luma
from .files import FORMATS, expand, gps, read, rewrite, save, seen, shrink_for
from .presets import PRESETS, known, listing, recipe
from .schema import STEPS, Step, check, describe

if TYPE_CHECKING:
    from ..server.engine import Engine, JobState
    from ..server.tools import Out

__all__ = ["PRESETS", "listing", "run"]

_ = (compose, cull, geometry, merge, output, private, recipes, retouch, sky, tone)  # importing them registers the steps
WRITABLE = set(FORMATS.values()) | {".jpeg", ".tiff", ".heif"}
Plan = list[tuple[Step, dict[str, Any]]]


def plan(edits: list[Any], preset: str | None, w: int, h: int) -> Plan:
    """Preset first, then the edits. {"do": "preset", "name": ...} puts one anywhere, also inside a saved recipe."""

    def spread(e: Any, at: str, depth: int = 0) -> list[tuple[str, Any]]:
        name = str(e.get("name")) if isinstance(e, dict) and e.get("do") == "preset" else e if isinstance(e, str) and e not in STEPS and known(e) else None
        if name is None:
            return [(at, e)]
        if depth > 8:
            raise UserError(f"The preset {name} contains itself")
        return [q for x in recipe(name, w, h) for q in spread(x, f"preset {name}", depth + 1)]

    todo = spread({"do": "preset", "name": preset}, "preset") if preset else []
    for i, e in enumerate(edits):
        todo += spread(e, f"edits[{i}]")
    return [check(e, at) for at, e in todo]


def work(p: Pic, steps: Plan) -> list[dict[str, Any]]:
    said = []
    for s, o in steps:
        t = time.time()
        try:
            msg = s.fn(p, dict(o))
        except UserError as e:
            raise UserError(f"{s.id}: {e.message}" if not e.message.startswith(s.id) else e.message, e.hint) from None
        except (cv2.error, MemoryError) as e:
            raise UserError(f"{s.id} failed on this {p.w}x{p.h} picture: {str(e).splitlines()[0][:200]}") from None
        said.append({"do": s.id, "did": msg, **({"sec": round(time.time() - t, 1)} if time.time() - t > 2 else {})})
    _ = p.a  # run what is still waiting for the GPU
    return said


def wanted(steps: Plan) -> str | None:
    """The colour space the files are read for: that of the last convert, or the photo's own when a step asks what fits."""
    out = None
    for s, o in steps:
        if s.id == "convert" and (o["color_space"] or o["profile"]):
            out = o["color_space"] or "cmyk"
        elif s.id == "soft_proof":
            return "source"
    return None if out == "srgb" else out


def run(eng: Engine, input: str | list[str], output: str | None = None, edits: list[dict[str, Any]] | None = None, preset: str | None = None, view_only: bool = False) -> Out:
    from ..server.tools import Out

    edits = edits or []
    if not isinstance(edits, list):
        raise UserError('edits is a list: [{"do": "auto"}, {"do": "crop", "aspect": "4:5"}]')
    edits, kept = recipes.split(edits, preset)
    if kept and (not input or not (edits or preset)):
        return Out(kept[0] if len(kept) == 1 else {"recipes": kept}, [])
    out = _run(eng, input, output, edits, preset, view_only)
    if kept:
        out.data["recipes"] = kept
    return out


def _run(eng: Engine, input: str | list[str], output: str | None, edits: list[Any], preset: str | None, view_only: bool) -> Out:
    from ..server.tools import Out

    trial = plan(edits, preset, 1000, 1500)  # complain about a wrong step before any work is done
    files, many = expand(input)
    want = wanted(trial)
    joins = [i for i, (s, _) in enumerate(trial) if s.joins]
    if len(joins) > 1:
        raise UserError("Only one step can join pictures (collage, hdr_merge, panorama, focus_stack)")
    if joins and len(files) < 2:
        raise UserError(f"{trial[joins[0]][0].id} needs several photos", 'Pass a list, folder or pattern as "input"')
    dest = Path(output).expanduser() if output else None
    if any(s.id == "cull" for s, _ in trial):
        if len(trial) > 1:
            raise UserError("cull is the only step of its call", "Cull first, then edit the picks in a second call")
        return cull.run(eng, files, None if view_only else dest, trial[0][1])
    if not trial and (view_only or dest is None):
        return _look(eng, files)
    if dest is not None and len(files) > 1 and not joins and dest.suffix.lower() in WRITABLE and not dest.is_dir():
        raise UserError(f"{len(files)} photos cannot go into one file", "Give a folder as output")
    if joins or (len(files) == 1 and not many):
        return _one(eng, files, dest, edits, preset, view_only, joins[0] if joins else None, want)
    if view_only:
        files = files[:12]
    shots: list[tuple[np.ndarray, str]] = []

    def go(j: JobState) -> dict[str, Any]:
        done, bad = [], []
        used: set[Path] = set()
        for i, f in enumerate(files):
            if j.cancel.is_set():
                raise UserError(f"Cancelled after {i} of {len(files)} photos")
            eng.update(j, i / len(files), f"{i + 1}/{len(files)} {f.name}")
            try:
                p = read(eng, f, want)
                said = work(p, plan(edits, preset, p.w, p.h))
                r = {} if view_only else _write(p, dest, used, said)
                done.append({"input": f.name, **r, "did": [f"{s['do']}: {s['did']}" for s in said] if len(files) <= 8 or i == 0 else None})
                if len(shots) < 24:
                    shots.append((seen(p, 700), f"{f.name} {p.w}x{p.h}"))
            except UserError as e:
                bad.append({"input": f.name, "error": str(e)})
        if not done:
            raise UserError(f"None of the {len(files)} photos worked. First: {bad[0]['input']}: {bad[0]['error']}")
        res: dict[str, Any] = {"photos": len(done), "files": [{k: v for k, v in d.items() if v is not None} for d in done]}
        if bad:
            res["failed"] = bad
        if view_only:
            res["note"] = "Preview only, nothing was written" + (" (first 12 photos)" if len(files) == 12 else "")
        return res

    d = eng.wait(eng.submit("photo", f"edit {len(files)} photos", go), 280)
    return Out(d, [_sheet(shots)] if shots else [])


def _one(eng: Engine, files: list[Path], dest: Path | None, edits: list[Any], preset: str | None, view_only: bool, join: int | None, want: str | None = None) -> Out:
    from ..server.tools import Out

    p = read(eng, files[0], want)
    steps = plan(edits, preset, p.w, p.h)
    first = seen(p, 1500).copy()
    before = f"{p.w}x{p.h}"
    said: list[dict[str, Any]] = []
    start = _light(p)
    shots: list[tuple[np.ndarray, str]] = []
    if join is not None:
        group = [p, *(read(eng, f, space=p.space) for f in files[1:])]
        for q in group:
            got = work(q, steps[:join])
            said = said or got
        p.group = group
        said += work(p, steps[join : join + 1])
        p.group = None
        steps = steps[join + 1 :]
        sheet = [(seen(q, 500), q.path.name) for q in group[1:]][:11]
        shots = [(first if p.covered is None else seen(replace(p, px=p.covered, todo=[], memo={}), 500), files[0].name), *sheet]
    said += work(p, steps)
    r: dict[str, Any] = {"note": "Preview only, nothing was written"} if view_only else _write(p, dest, set(), said)
    d: dict[str, Any] = {**r, "was": before if join is None else f"{len(files)} photos", "size": r.get("size", f"{p.w}x{p.h}"), "edits": [f"{s['do']}: {s['did']}" + (f" ({s['sec']} s)" if "sec" in s else "") for s in said]}
    if warn := _worry(p, start) if join is None and not PAPERY & {s["do"] for s in said} else []:
        d["warnings"] = warn
    if p.extra:
        pics = [_sheet([(p.shown(shrink_for(a, 700)), f"{n} {a.shape[1]}x{a.shape[0]}") for n, a, _ in p.extra])]
    elif join is not None:
        late = any(s.id == "hide_private" for s, _ in steps)  # covered after joining: the single pictures are not
        pics = [_sheet([(seen(p, 1500), f"Result {p.w}x{p.h}")], 1500), *([] if late else [_sheet(shots, 900)])]
    else:
        first, before = _same_view(eng, files[0], want, steps, p.covered) or (first, before)
        pics = [_pair(first, seen(p, 1500), before, f"{p.w}x{p.h}")] if steps else [_sheet([(seen(p, 1200), f"{p.w}x{p.h}")])]
    return Out(d, pics)


def _same_view(eng: Engine, f: Path, want: str | None, steps: list[Any], covered: np.ndarray | None = None) -> tuple[np.ndarray, str] | None:
    """The untouched photo cut and turned like the finished one, so before and after show the same part. covered: how it was when its private
    places had just been covered; nothing older is shown then."""
    if covered is not None:
        q = read(eng, f, want)
        q.a = covered.copy()
        after = steps[1 + max(i for i, (s, _) in enumerate(steps) if s.id == "hide_private") :]
        work(q, [s for s in after if s[0].id in ("crop", "rotate", "flip")])
        return seen(q, 1500).copy(), f"{q.w}x{q.h}"
    cut = [q for q in steps if (q[0].id if isinstance(q, tuple) else q.id if hasattr(q, "id") else "") in ("crop", "rotate", "flip")]
    if not cut or len(cut) == len(steps):
        return None
    q = read(eng, f, want)
    work(q, cut)
    return seen(q, 1500).copy(), f"{q.w}x{q.h}"


# --------------------------------------------------------------------------- where files go


def _target(p: Pic, dest: Path | None, used: set[Path], suffix: str = "") -> Path:
    fmt = p.out.get("format")
    src = p.path
    clear = p.a[..., 3].min() < 0.999
    ext = FORMATS[fmt] if fmt else src.suffix.lower()
    if not fmt:
        if ext not in WRITABLE or ext == ".gif":
            ext = ".jpg"
        if clear and ext in (".jpg", ".jpeg", ".bmp", ".jp2", ".pdf"):
            ext = ".png"
        if int(p.out.get("bits") or 8) == 16 and ext not in (".png", ".tif", ".tiff") or p.out.get("space") == "cmyk" and ext not in (".jpg", ".jpeg", ".tif", ".tiff"):
            ext = ".tif"
    if dest is not None and dest.suffix and not dest.is_dir() and not suffix:
        e = dest.suffix.lower()
        if e not in WRITABLE:
            raise UserError(f"Cannot write {e} files", f"Formats: {', '.join(sorted(WRITABLE))}")
        if fmt and FORMATS[fmt] != {".jpeg": ".jpg", ".tiff": ".tif", ".heif": ".heic"}.get(e, e):
            raise UserError(f"The output is named {dest.name}, but the convert step asks for {fmt}", "Drop one of the two")
        if dest.exists() and dest.resolve() == src.resolve():
            raise UserError("The output is the original file, which is never overwritten", "Choose another name, or leave output out")
        return dest
    folder = dest if dest is not None and not (suffix and dest.suffix) else dest.parent if dest is not None else src.parent
    stem = dest.stem if dest is not None and dest.suffix and suffix else src.stem
    name = f"{stem}-{suffix}" if suffix else stem if dest is not None else f"{stem}-edited"
    f = folder / f"{name}{ext}"
    if f.exists() and f.resolve() == src.resolve():
        f = folder / f"{name}-edited{ext}"
    n = 2
    base = f.stem
    while f in used or (f.exists() and not ours(f)):
        f = folder / f"{base}-{n}{ext}"
        n += 1
    used.add(f)
    return f


def _write(p: Pic, dest: Path | None, used: set[Path], said: list[dict[str, Any]]) -> dict[str, Any]:
    if p.extra:
        out = []
        for n, a, o in p.extra:
            if p.out.get("max_kb") and o.get("max_kb"):
                o = {**o, "max_kb": min(o["max_kb"], p.out["max_kb"])}
            q = Pic(p.eng, a, p.path, exif=p.exif, dpi=p.dpi, out={**p.out, **o}, space=p.space, source=p.source, own=p.own, meta=p.meta)
            f = _target(q, dest, used, n)
            out.append(save(q, a, f, q.out))
            remember(f)
        if p.out.get("only_extra"):
            return {"path": str(Path(out[0]["path"]).parent), "files": [{**x, "path": Path(x["path"]).name} for x in out], "size": f"{len(out)} files"}
    f = _target(p, dest, used)
    r = rewrite(p, f, p.out) if said and {s["do"] for s in said} <= {"metadata", "strip_metadata"} else None
    r = r or save(p, p.a, f, p.out)
    remember(f)
    if p.out.get("proof"):
        r["warning"] = "this file is a soft proof, for looking at; leave soft_proof out for the real one"
    if not p.out.get("strip") and not p.out.get("no_place") and gps(p):
        r["metadata"] = "kept, including the GPS position (strip_metadata removes it)"
    return r


# --------------------------------------------------------------------------- pictures for the agent


def _u8(a: np.ndarray) -> np.ndarray:
    return (np.clip(a, 0, 1) * 255 + 0.5).astype(np.uint8)


def _pair(a: np.ndarray, b: np.ndarray, la: str, lb: str) -> tuple[bytes, str]:
    """Before and after as large as the limits allow: wide pictures stacked, tall ones side by side."""
    from ..server import visual as vis
    from ..server.engine import jpeg

    ra, rb = a.shape[1] / a.shape[0], b.shape[1] / b.shape[0]
    lim, g = 1560, 6
    h = min(lim, (lim - g) / (ra + rb))
    w = min(lim, (lim - g) / (1 / ra + 1 / rb))
    side = h * h * rb >= w * w / rb
    if side:  # small pictures are enlarged a little, never much
        h = min(h, max(a.shape[0], b.shape[0]) * 1.5)
        sa, sb = (round(h * ra), round(h)), (round(h * rb), round(h))
    else:
        w = min(w, max(a.shape[1], b.shape[1]) * 1.5)
        sa, sb = (round(w), round(w / ra)), (round(w), round(w / rb))
    W, H = (sa[0] + g + sb[0], sa[1]) if side else (sa[0], sa[1] + g + sb[1])
    out = np.zeros((max(1, H), max(1, W), 4), np.uint8)
    out[..., 3] = 255
    x, y = (sa[0] + g, 0) if side else (0, sa[1] + g)
    for q, (w1, h1), x0, y0 in ((a, sa, 0, 0), (b, sb, x, y)):
        w1, h1 = max(1, w1), max(1, h1)
        t = cv2.resize(_u8(q), (w1, h1), interpolation=cv2.INTER_AREA if q.shape[1] > w1 else cv2.INTER_CUBIC)
        out[y0 : y0 + h1, x0 : x0 + w1] = vis.over_checker(t)[: out.shape[0] - y0, : out.shape[1] - x0]
    out = np.ascontiguousarray(out)
    cv = vis.canvas(out).getCanvas()
    vis.text(cv, f"before {la}", 6, 6, 14)
    vis.text(cv, f"after {lb}", x + 6, y + 6, 14)
    return jpeg(out, 90), "image/jpeg"


def _sheet(items: list[tuple[np.ndarray, str]], side: int = 1500) -> tuple[bytes, str]:
    from ..server import visual as vis
    from ..server.engine import jpeg

    if len(items) == 1:
        a = vis.over_checker(vis.fit(_u8(items[0][0]), side, side))
        a = np.ascontiguousarray(a)
        vis.text(vis.canvas(a).getCanvas(), items[0][1], 6, 6, 14)
        return jpeg(a, 88), "image/jpeg"
    r = float(np.median([a.shape[1] / a.shape[0] for a, _ in items]))
    r = float(np.clip(r, 0.6, 1.8))
    cw, ch = (600, round(600 / r)) if r >= 1 else (round(600 * r), 600)
    cells = []
    for a, _ in items:
        t = vis.over_checker(vis.fit(_u8(a), cw, ch))
        c = np.full((ch, cw, 4), (24, 24, 24, 255), np.uint8)
        y, x = (ch - t.shape[0]) // 2, (cw - t.shape[1]) // 2
        c[y : y + t.shape[0], x : x + t.shape[1]] = t
        cells.append(c)
    return jpeg(vis.sheet(cells, [n for _, n in items], side, side), 86), "image/jpeg"


def _light(p: Pic) -> dict[str, float]:
    s = p.small(600)
    y = luma(s)
    return {"black": float(np.percentile(y, 1)), "median": float(np.median(y)), "white": float(np.percentile(y, 99)), "blown": float((s.min(-1) > 0.995).mean()), "blocked": float((s.max(-1) < 0.012).mean())}


PAPERY = {"remove_background", "background", "background_fill", "canvas", "frame", "clean_paper", "passport", "overlay", "before_after", "shape", "effect"}  # white or black on purpose


def _worry(p: Pic, start: dict[str, float]) -> list[str]:
    now = _light(p)
    out = []
    if p.a[..., 3].min() < 0.9 or p.out.get("only_extra"):
        return out
    if now["blown"] > start["blown"] + 0.03:
        out.append(f"{now['blown'] * 100:.0f}% of the picture is now pure white (was {start['blown'] * 100:.0f}%)")
    if now["blocked"] > start["blocked"] + 0.04:
        out.append(f"{now['blocked'] * 100:.0f}% of the picture is now pure black (was {start['blocked'] * 100:.0f}%)")
    return out


def _look(eng: Engine, files: list[Path]) -> Out:
    """No edits: what these photos are."""
    from ..server.tools import Out

    rows, shots = [], []
    for f in files[:24]:
        p = read(eng, f)
        li = _light(p)
        d: dict[str, Any] = {"path": str(f), "size": f"{p.w}x{p.h}", "kb": round(f.stat().st_size / 1000), "light": {k: round(v, 3) for k, v in li.items()}}
        if p.exif is not None and len(p.exif):
            try:
                sub = p.exif.get_ifd(0x8769)
            except Exception:
                sub = {}
            cam = {n: str(v).strip("\x00 ") for n, v in (("camera", p.exif.get(272)), ("taken", sub.get(36867)), ("iso", sub.get(34855)), ("f", sub.get(33437)), ("exposure", sub.get(33434)), ("focal_mm", sub.get(37386))) if v}
            if cam:
                d["camera"] = cam
            if gps(p):
                d["gps"] = "present"
        if about := metadata.summary(p.meta):
            d["metadata"] = about
        if p.own != "srgb":
            d["color_space"] = p.source
        if len(files) == 1:
            c, sure = tone.neutral(p.small(500))
            n, mag = tone.cast_name(c)
            a, ok, what = geometry.tilt(p)
            d["cast"] = f"{n} {mag:.1f}" + ("" if sure > 0.4 else " (uncertain)")
            d["tilt"] = f"{a:+.1f}° from {what}" if ok > 0.12 else "unclear"
            d["noise"] = round(tone.grain_level(p) * 255, 1)
            try:
                fs, _how = see.faces(p)
                d["faces"] = [[round(v / s, 3) for v, s in zip(q.box, (p.w, p.h, p.w, p.h))] for q in fs[:12]]
            except UserError:
                pass
        rows.append(d)
        shots.append((shrink_for(p.a, 1200), f"{f.name} {p.w}x{p.h}"))
    d = rows[0] if len(rows) == 1 else {"photos": len(files), "files": rows}
    d["note"] = "No edits were given, so nothing was written. Boxes are fractions 0..1."
    return Out(d, [_sheet(shots)])


# --------------------------------------------------------------------------- help


def _help() -> str:
    groups: dict[str, list[str]] = {}
    for s in STEPS.values():
        groups.setdefault(s.group, []).append(describe(s))
    order = ["light", "colour", "detail", "mask", "retouch", "background", "geometry", "add", "effect", "join", "paper", "folder", "output", "recipes"]
    body = "\n".join(f"\n{g.upper()}\n" + "\n".join(f"- {x}" for x in groups[g]) for g in order if g in groups)
    pre: dict[str, list[str]] = {}
    for k, v in {**recipes.own(), **PRESETS}.items():
        pre.setdefault(v["group"], []).append(f"{k} ({v['desc']})" if v["desc"] else k)
    named = "\n".join(f"- {g}: " + "; ".join(x) for g, x in pre.items())
    return f"""# photo: finished pictures in one call

photo(input, output?, edits=[...], preset?, view_only?)
input: file, folder, glob or list. One list of edits runs on every file; output is then a folder. Without output the result is
"<name>-edited.<ext>" beside the source. Originals are never overwritten. view_only=true shows the result and writes nothing.
No edits and no preset: facts about the photo (size, light, cast, tilt, noise, faces). The preset runs first, then the edits.
{{"do": "preset", "name": "film_fade"}} places a preset anywhere in the list.

## Rules that hold for every step
- Steps run in order, on the full-size picture. One photo returns a before/after picture, a batch returns the finished photos on one sheet. Look at it and adjust: small numbers go a long way.
- Points and boxes: fractions 0..1 of the picture at that step (after an earlier crop, of the cropped picture), or its pixels when a value is above 1.
- "px" sizes (blur, text, strokes, shadows, corners) are for a picture whose short side is 1080 and scale with yours, so a recipe fits any photo.
- Good order: perspective/straighten, crop, denoise, auto or white_balance, adjust, retouch/local, look, resize, sharpen, text/watermark, convert.
- In the list below * marks a required parameter, = its default (otherwise 0 or empty), and the first of several options is the default.

## Masks (for local, inpaint, remove_background)
A name: subject, background, person, sky, face, skin, hair, eyes, lips. Or an object, or a list of them combined with "mode": add | subtract | intersect:
{{"type":"object","point":[x,y]}} or "box"; {{"type":"linear","from":[0.5,0],"to":[0.5,0.5]}} (full effect at from, none at to);
{{"type":"radial","center":[x,y],"size":[0.5,0.6],"feather":60}}; {{"type":"luminance","low":0,"high":0.3}}; {{"type":"color","pick":[x,y],"tolerance":0.12}};
{{"type":"depth","far":0,"near":0.4}}; {{"type":"brush","points":[[x,y],...],"size":0.06}}; {{"type":"box","box":[...]}}; {{"type":"path","points":[...]}}; {{"type":"image","path":"mask.png"}}.
All take "invert", "feather" (px), "expand" (px), "opacity". show_mask: true in local paints the selection red.

## Colour spaces
Files are written as sRGB unless convert says otherwise. {{"do":"convert","color_space":"source"}} keeps the P3 colours of an iPhone photo; p3, adobe_rgb and prophoto (16 bit .tif or .png) are written with
their profile. {{"do":"convert","format":"tiff","color_space":"cmyk","profile":"fogra39"}} makes a print file. Before printing look at {{"do":"soft_proof"}} with view_only=true: what does not fit is painted magenta and named; "mark": false
shows the print colours. Log footage and stills: {{"do":"effect","type":"color_space_transform","params":{{"from":"slog3","to":"rec709"}}}}.

## Your own recipes
{{"do":"save_preset","name":"warm_shop"}} at the end of the edits keeps the steps before it; with input "" and "edits": [...] inside it nothing is edited, only saved. Use it like any preset, in every project.
{{"do":"import_preset","path":"~/Downloads/look.xmp"}} (input "") takes over a Lightroom or Camera Raw preset, or a folder of them, and lists what was lost. delete_preset, list_presets.

## Choosing from many photos
photo("folder", edits=[{{"do":"cull"}}]) ranks them with reasons, groups what is similar, marks the best of each group and returns a labelled contact sheet. With an output folder the picks are copied there. Nothing is deleted.

## Steps
{body}

## Presets
{named}

## Examples
- Portrait: [{{"do":"auto"}},{{"do":"retouch","skin":0.3}},{{"do":"crop","aspect":"4:5","focus":"face"}}]
- Darker sky: [{{"do":"local","mask":"sky","exposure":-0.5,"dehaze":15}}]
- Shop picture: preset "ecommerce_square"; own backdrop: [{{"do":"remove_background","replace":["#F5F1EA","#DDD3C4"],"shadow":"contact","margin":0.2}}]
- Remove a person: [{{"do":"inpaint","points":[[0.82,0.55]]}}]; a sign: [{{"do":"inpaint","box":[0.1,0.2,0.2,0.3]}}]
- Title: [{{"do":"text","text":"SALE","position":"bottom","size":150,"font":"Anton","strokes":[{{"color":"#000","width":8}}]}}]
- Passport: preset "passport:us". Collage: input=[...], [{{"do":"collage","layout":"mosaic"}}]. Bracket: [{{"do":"hdr_merge"}}].
- New sky: [{{"do":"replace_sky","sky":"golden"}}] or "sky": "clouds.jpg". Look at the edges; "flip": true when its sun is on the wrong side.
- Rights and keywords for a whole folder, pictures untouched: [{{"do":"metadata","creator":"Ana Pop","copyright":"© 2026 Ana Pop","keywords":["harbour","boats"],"existing":"no_location"}}]
- Small web file: [{{"do":"resize","long_side":1600}},{{"do":"convert","format":"webp","max_kb":200}}]
For layers you want to keep editing (posters, thumbnails with several elements), create a photo project instead."""


def __getattr__(name: str) -> str:
    if name == "HELP":  # made when asked for, because it lists the user's own recipes
        return _help()
    raise AttributeError(name)
