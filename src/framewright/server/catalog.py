"""Search over everything that can be used in an edit, with rendered previews."""

from __future__ import annotations

import json
import re
from typing import Any

import numpy as np

from ..core.errors import UserError
from ..core.model import VIDEO_FONT
from ..core.timecode import parse_time
from . import visual as vis


# What a working editor reaches for first. Everything else is one query away.
PICKS = {
    "transitions": {
        "everyday": ["crossfade", "dip", "film_dissolve", "blur_dissolve", "luma_fade", "morph_cut"], "energy": ["whip_pan", "smooth_zoom_in", "smooth_zoom_out", "smooth_spin", "smooth_slide", "camera_shake", "crash_zoom"],
        "light": ["flash", "light_leak", "film_burn", "lens_flare", "glare"], "graphic": ["push", "color_sweep", "linear_wipe", "circle_iris", "stripe_wipe", "brush_wipe", "ink_bleed"], "glitch": ["digital_glitch", "rgb_split", "vhs_rewind", "tv_power"], "3d": ["cube", "page_curl", "flip", "door"],
    },
    "effects": {
        "correct": ["basic_correction", "color_wheels", "curves", "hsl_mixer", "white_balance", "denoise", "sharpen", "dehaze", "lens_correction"], "keying": ["chroma_key", "luma_key", "spill_suppressor"],
        "cinematic": ["film_grain", "halation", "bloom", "vignette", "letterbox", "teal_orange", "anamorphic_streaks", "gate_weave"], "focus": ["gaussian_blur", "tilt_shift", "bokeh_blur", "zoom_blur", "depth_blur"],
        "energy": ["shake", "zoom_pulse", "rgb_split", "strobe", "echo", "digital_glitch"], "retro": ["vhs", "crt", "super8", "old_film"], "design": ["drop_shadow", "outer_stroke", "outer_glow", "sticker", "long_shadow", "reflection", "duotone", "halftone"], "people": ["skin_smooth", "relight"],
    },
}  # fmt: skip


def _items(kind: str) -> list[dict[str, Any]]:
    if kind in ("effects", "transitions", "generators"):
        from ..render.registry import registry

        reg = registry()
        reg.load()
        return [{**s.summary(), "_tags": s.tags} for s in getattr(reg, kind).values()]
    if kind == "luts":
        from ..library.luts import listing

        return [{**x, "_tags": x.get("tags", "")} for x in listing()]
    if kind == "animations":
        from ..library.animations import listing as f

        return [{**x, "category": x["slot"], "_tags": x["tags"]} for x in f()]
    if kind == "caption_styles":
        from ..library.captions import listing as f

        return [{**x, "category": x["mode"]} for x in f()]
    if kind == "titles":
        from ..library.titles import listing as f

        return [{**x, "_tags": x.get("tags", "")} for x in f()]
    if kind == "video_styles":
        from ..library.video_styles import listing as f

        return [{**{k: v for k, v in x.items() if k != "tags"}, "_tags": x["tags"]} for x in f()]
    if kind == "fonts":
        from ..render.fonts import _norm, google_index
        from ..render.fonts import registry as fr

        from ..library.font_moods import moods

        mood = moods()
        r = fr()
        ix = {_norm(k): (k, v) for k, v in google_index().items()}
        out = []
        for k, faces in r.by_family.items():
            if r.names.get(k, ".").startswith("."):
                continue
            var = any(f.wmax for f in faces)
            g = ix.pop(k, None)
            out.append({"id": r.names[k], "category": g[1]["c"].lower() if g else "mac", "weights": f"{min(f.wmin for f in faces if f.wmax)}-{max(f.wmax for f in faces)}" if var else sorted({f.weight for f in faces}), "italic": any(f.italic for f in faces), "_p": g[1]["p"] if g else 5000, "_tags": (" ".join(g[1]["s"]) if g else "") + " " + mood.get(k, "")})
        out.sort(key=lambda x: x["_p"])
        rest = sorted(ix.values(), key=lambda q: q[1]["p"])
        return out + [{"id": n, "category": v["c"].lower(), "downloads_on_use": True, "_tags": " ".join(v["s"]) + " " + mood.get(_norm(n), "")} for n, v in rest]
    if kind == "audio_effects":
        from ..audio.registry import all_fx

        return [{**s.summary(), "_tags": s.tags} for s in all_fx().values()]
    if kind == "sfx":
        from ..audio.sfx import listing as f

        return [{**x, "_tags": x.get("tags", "")} for x in f()]
    if kind == "music_styles":
        from ..audio.music import listing as f

        return [{**{k: v for k, v in x.items() if k != "tags"}, "_tags": x["tags"]} for x in f()]
    if kind == "media_tools":
        from ..ai.registry import tools

        return [t.summary() for t in tools().values()]
    if kind == "export_presets":
        from ..render.export import PRESETS

        return [{"id": k, "category": v["codec"], "desc": v["desc"]} for k, v in PRESETS.items()]
    if kind == "places":
        from ..core.places import listing as f

        return f()
    if kind == "store_designs":
        from ..stills.designs import listing as f

        return f()
    if kind == "blend_modes":
        from ..render.compositor import BLEND

        return [{"id": k} for k in BLEND]
    if kind == "easings":
        from ..core.anim import EASES

        return [{"id": k} for k in [*EASES, "cubic-bezier(x1,y1,x2,y2)", "spring(stiffness,damping,mass)", "steps(n)"]]
    if kind == "speed_ramps":
        from ..ops.clips import RAMPS

        return [{"id": k, "points": v} for k, v in RAMPS.items()]
    if kind == "layouts":
        from ..ops.structure import LAYOUTS

        return [{"id": k, "cells": len(v)} for k, v in LAYOUTS.items()]
    if kind == "templates":
        from ..ops.templates import listing as f

        return f()
    if kind == "models":
        from ..ai.models import listing as f
        from ..ai.registry import tools

        every = tools()  # loading the tools fills the manifest
        by: dict[str, dict[str, Any]] = {}
        for x in f():  # one line per model, not per file
            m = by.setdefault(str(x["name"]).split("/")[0].split(":")[0], {"mb": 0, "licence": x["licence"], "installed": True, "used_by": []})
            m["mb"] += x["mb"]
            m["installed"] &= bool(x["installed"])
        for t in every.values():
            for n in t.models:
                k = n.split("/")[0].split(":")[0]
                if k in by and t.id not in by[k]["used_by"]:
                    by[k]["used_by"].append(t.id)
        return [{"id": k, **v, "mb": round(v["mb"])} for k, v in sorted(by.items())]
    if kind == "voices":
        from ..ai.registry import tools

        t = tools()["voices"]
        from pathlib import Path

        from ..ai.registry import Job

        return t.fn(Job(Path("/dev/null")), None, {k: v["default"] for k, v in t.params.items()}).data["voices"]
    raise UserError(f"Unknown catalogue {kind!r}")


def _detail(kind: str, eid: str) -> Any:
    if kind in ("effects", "transitions", "generators"):
        from ..render.registry import registry

        d = registry().get(kind[:-1], eid).detail()
        if kind == "generators":
            some = next(({"preset": q} for q in d.get("presets") or {}), {})
            d["use"] = json.dumps({"op": "add", "generator": {"type": eid, "params": some}, "at": 0, "duration": 4}, ensure_ascii=False)
        return d
    if kind == "audio_effects":
        from ..audio.registry import get

        return get(eid).detail()
    if kind == "media_tools":
        from ..ai.registry import get as g

        return g(eid).detail()
    if kind == "caption_styles":
        from ..library.captions import BASE, STYLES, UNITS

        if eid not in STYLES:
            raise UserError(f"No caption style {eid!r}", ", ".join(STYLES))
        plain = {"font": f"{VIDEO_FONT} in new videos, Inter in older ones and in photo projects"} if STYLES[eid]["font"] == "Inter" else {}
        return {"id": eid, **{k: v for k, v in STYLES[eid].items() if v != BASE.get(k)}, **plain, "other_fields_with_defaults": {k: v for k, v in BASE.items() if k not in ("name", "desc", "tags") and STYLES[eid].get(k) == v}, "units": UNITS, "use": '{"op":"captions","style":"' + eid + '","overrides":{"size":70,"y":0.8}}'}
    if kind == "animations":
        from ..library.animations import LOOPS, MOVES, TEXT

        for t in (MOVES, TEXT, LOOPS):
            if eid in t:
                return {"id": eid, **t[eid]}
    for x in _items(kind):
        if x["id"].lower() == eid.lower():
            return {k: v for k, v in x.items() if not k.startswith("_") or v} | {"tags": x.get("_tags", "")}
    raise UserError(f"Nothing called {eid!r} in {kind}")


KINDS = (
    "effects", "transitions", "generators", "luts", "animations", "caption_styles", "titles", "fonts", "audio_effects", "sfx", "music_styles", "media_tools", "export_presets", "blend_modes", "easings",
    "speed_ramps", "layouts", "models", "voices", "templates", "places", "store_designs", "video_styles",
)  # fmt: skip


def _everywhere(eng: Any, query: str | None, id: str | None, preview: bool, on: str | None, limit: int) -> Any:
    """Search without knowing in which part of the catalogue a thing is."""
    if id:
        homes = [k for k in KINDS if isinstance(_count(k), int) and any(str(x["id"]).lower() == id.lower() for x in _items(k))]
        if not homes:
            raise UserError(f"Nothing called {id!r}", "Search with query=<words>")
        if len(homes) > 1:
            raise UserError(f"{id!r} exists as {' and '.join(homes)}", f"Add kind, for example kind={homes[0]!r}")
        return run(eng, homes[0], None, id, None, preview, on, limit)
    if preview:
        raise UserError("Pictures need one kind", f"Kinds: {', '.join(KINDS)}")
    if not query:
        return {"kinds": {k: _count(k) for k in KINDS}, "next": "query=<words> searches all of them; kind=<one> lists it"}
    from .guide import find

    jobs = find(query)
    found: dict[str, Any] = {}
    for k in KINDS:
        try:
            r = run(eng, k, query, None, None, False, None, limit).data
        except UserError:
            continue
        full = [x for x in r["items"] if all(w in str(x).lower().replace("_", " ") for w in query.lower().replace("_", " ").split())] or ([] if jobs else r["items"])
        if not full:
            continue
        found[k] = [f"{x['id']}: {x['desc']}" if x.get("desc") else x["id"] for x in full[:6]] + ([f"and {len(full) - 6} more"] if len(full) > 6 else [])
    if jobs:
        found = {"recipes": [f'help("{n}")' for n in jobs[:3]], **found}
    if not found:
        raise UserError(f"Nothing matches {query!r}", "Try a broader word. Operations are listed by help('ops')")
    return {"found": found, "next": "kind=<kind>, id=<id> gives parameters"}


def _count(kind: str) -> int | str:
    try:
        return len(_items(kind))
    except UserError as e:  # the voices are known only with a key
        return e.message


def run(eng: Any, kind: str, query: str | None, id: str | None, category: str | None, preview: bool, on: str | None, limit: int) -> Any:
    from .tools import Out

    if kind == "all":
        return _everywhere(eng, query, id, preview, on, limit)
    if id:
        d = _detail(kind, id)
        r = Out(d)
        if preview:
            _preview(eng, kind, [id], on, r, presets=True)
        return r
    items = _items(kind)
    total = len(items)
    if category:
        cats = sorted({str(x.get("category", "")) for x in items})
        items = [x for x in items if str(x.get("category", "")) == category]
        if not items:
            raise UserError(f"No category {category!r} in {kind}", f"Categories: {', '.join(cats)}")
    if kind == "transitions":
        from ..render.registry import registry as reg

        items.sort(key=lambda x: "author" in reg().transitions[x["id"]].raw)  # own, tuned ones first
    if query:
        ws = [w for w in query.lower().replace("_", " ").split() if w]

        def score(x: dict[str, Any]) -> float:
            idn = f"{x['id']} {x.get('name', '')}".lower().replace("_", " ")
            rest = f"{x.get('desc', '')} {x.get('_tags', '')} {x.get('category', '')} {x.get('presets', '')} {x.get('language', '')}".lower()
            has = lambda w, where: w in where if len(w) > 4 else bool(re.search(rf"(?<![a-z0-9]){re.escape(w)}", where))  # noqa: E731 - "app" is not in "snapped"
            return sum(3.0 if has(w, idn) else 1.0 if has(w, rest) else 0.0 for w in ws) + (2 if all(has(w, idn) or has(w, rest) for w in ws) else 0)

        items = sorted((x for x in items if score(x) > 0), key=lambda x: -score(x))
        if not items:
            raise UserError(f"Nothing in {kind} matches {query!r}", "Try a broader word, or call without query to see the categories")
    if not query and not category and total > limit:
        by: dict[str, list[str]] = {}
        for x in items:
            by.setdefault(str(x.get("category", "all")), []).append(x["id"])
        out: dict[str, Any] = {"total": total}
        if kind in PICKS:
            have = {x["id"] for x in items}
            out["start_with"] = {g: [q for q in v if q in have] for g, v in PICKS[kind].items()}
        if kind == "fonts":
            ready = {x["id"] for x in items if not x.get("downloads_on_use")}
            out["by_category"] = {c: [i for i in v if i in ready] for c, v in by.items()}
            out["more"] = f"{total - len(ready)} further Google Fonts families download on first use; find them with query= or category= (sans serif, serif, display, handwriting, monospace)"
        elif kind == "transitions":
            from ..render.registry import registry

            own = {k for k, v in registry().transitions.items() if "author" not in v.raw}
            out["by_category"] = {c: [i for i in v if i in own] for c, v in by.items()}
            out["more"] = f"{total - len(own)} further ones from the gl-transitions collection: use category= or query="
        else:
            out["by_category"] = by
        r = Out(out | {"next": "id=<id> for parameters, query=<words> to search, preview=true to see them"})
        if preview:  # a first page is more use than an error
            first = [q for v in (out.get("start_with") or {}).values() for q in v] or [x["id"] for x in items]
            r.data["pictures_show"] = f"the first {min(24, len(first))}; use category= or query= to see others"
            _preview(eng, kind, first[:24], on, r, presets=False)
        return r
    items = items[:limit]
    r = Out({"total": total, "showing": len(items), "items": [{k: v for k, v in x.items() if not k.startswith("_")} for x in items]})
    if preview:
        if len(items) > 30:
            r.data["pictures_show"] = "the first 30 of these; narrow with query= or category= to see the others"
        _preview(eng, kind, [x["id"] for x in items[:30]], on, r, presets=False)
    return r


def _preview(eng: Any, kind: str, ids: list[str], on: str | None, r: Any, presets: bool) -> None:
    if kind == "store_designs":
        from ..stills.demo import preview as drawn
        from .engine import jpeg

        r.images.append((jpeg(vis.sheet([drawn(i) for i in ids], ids, 1560, 1900, 2 if len(ids) > 1 else 1), 86), "image/jpeg"))
        return
    if kind == "video_styles":
        from .engine import jpeg
        from .style_demo import pictures

        for i in ids:
            fr, at = pictures(eng, i)
            r.images.append((jpeg(vis.sheet(fr, [f"{i} {t}" for t in at], 1500, 1900, 4 if fr[0].shape[0] > fr[0].shape[1] else 2), 86), "image/jpeg"))
        return
    from ..core.model import AnimPreset, CaptionSpec, Clip, Effect, Project, Sequence, TextSpec, Track, Transition, Word
    from .engine import jpeg

    W, H = 480, 270
    base: np.ndarray | None = None
    if on:
        pid, _, t = on.partition(":")
        st = eng.store(pid)
        seq = st.doc.seq()
        base = eng.frames(st.doc, seq.id, [parse_time(t or 0, seq.fps, seq.end())], 960)[0]
        assert base is not None
        H = round(W * base.shape[0] / base.shape[1])

    frames: list[np.ndarray] = []
    labels: list[str] = []

    def shoot() -> None:
        from ..dev.sheet import sample
        from ..render.compositor import Renderer
        from ..render.gl import GPU

        if eng._gpu is None:
            eng._gpu = GPU()
        g = eng._gpu
        import cv2

        a = (base.astype(np.float32) / 255) if base is not None else sample("photo", W * 2, H * 2)
        b = sample("photo2", W * 2, H * 2) if base is None else a[:, ::-1] * np.array([0.8, 0.9, 1.1, 1], np.float32)
        a, b = (cv2.resize(np.ascontiguousarray(x), (W * 2, H * 2), interpolation=cv2.INTER_AREA) for x in (a, b))
        key = ("catalog", on or "", W, H)
        for n, x in ((0, a), (1, b)):
            if (*key, n) not in g.uploads:
                y = x.copy()
                y[..., :3] *= y[..., 3:]
                g.upload(y, (*key, n))

        class Still(Renderer):
            """Clips named A and B show the sample pictures."""

            def media(self, seq: Any, c: Any, ctx: Any, scale: float, zoom: float, lookback: bool) -> Any:
                from ..render.compositor import Layer

                return Layer(self.gpu.uploads[(*key, 0 if c.name == "A" else 1)], seq.width, seq.height, scale, 0.0, True)

        def shot(clips: list[list[Clip]], t: float) -> np.ndarray:
            s = Sequence(id="s", width=W * 2, height=H * 2, fps=30, tracks=[Track(id=f"v{i}", clips=q) for i, q in enumerate(clips)])
            rr = Still(g, Project(id="_c", name="c", active="s", sequences={"s": s}, font=VIDEO_FONT), audio=lambda band, T: 0.7)
            return rr.rgba(t, 0.5)

        A = lambda duration=2.0, **k: Clip(kind="video", name="A", asset="x", start=0, duration=duration, **k)  # noqa: E731
        reg_names = ids
        if kind == "effects":
            from ..render.registry import registry

            for i in reg_names:
                sp = registry().get("effect", i)
                for p in [None, *(sp.presets if presets else [])]:
                    if sp.raw.get("needs_alpha"):
                        c = [[A()], [Clip(kind="text", start=0, duration=2, text=TextSpec(text="Aa", size=H * 0.9, font="Anton"), effects=[Effect(type=i, params={"preset": p} if p else {})])]]
                    else:
                        c = [[A(effects=[Effect(type=i, params={"preset": p} if p else {})])]]
                    frames.append(shot(c, 0.8))
                    labels.append(f"{i}{': ' + p if p else ''}")
        elif kind == "luts":
            for i in reg_names:
                frames.append(shot([[A(effects=[Effect(type="lut", params={"lut": i})])]], 0.8))
                labels.append(i)
        elif kind == "transitions":
            from ..render.registry import registry

            for i in reg_names[:10]:
                sp = registry().get("transition", i)
                for p in [None, *(list(sp.presets)[:4] if presets else [])]:
                    for q in (0.2, 0.4, 0.6, 0.8):
                        c1, c2 = A(), Clip(kind="video", name="B", asset="x", start=2, duration=2, transition_in=Transition(type=i, duration=1, params={"preset": p} if p else {}))
                        frames.append(shot([[c1, c2]], 1.5 + q))
                        labels.append(f"{i}{':' + p if p else ''} {q:.0%}")
        elif kind == "generators":
            for i in reg_names:
                frames.append(shot([[A()], [Clip(kind="generator", start=0, duration=4, generator={"type": i})]], 1.2))  # type: ignore[arg-type]
                labels.append(i)
        elif kind == "caption_styles":
            ws = [Word(t0=k * 0.35, t1=k * 0.35 + 0.3, text=w, emph=w == "changes") for k, w in enumerate("This one trick changes everything".split())]
            for i in reg_names:
                frames.append(shot([[A()], [Clip(kind="captions", start=0, duration=2, captions=CaptionSpec(source="words", words=ws, style=i, overrides={"size_wide": 1.0}))]], 0.85))
                labels.append(i)
        elif kind == "animations":
            from ..library.animations import LOOPS

            for i in reg_names[:8]:
                for q in (0.12, 0.3, 0.55, 0.9):
                    an = AnimPreset(type=i, duration=1.0)
                    frames.append(shot([[A()], [Clip(kind="text", start=0, duration=3, text=TextSpec(text="Motion", size=H * 0.5), anim_loop=an if i in LOOPS else None, anim_in=None if i in LOOPS else an)]], q))
                    labels.append(f"{i} {q:.2f}s")
        elif kind == "fonts":
            for i in reg_names:
                frames.append(shot([[Clip(kind="solid", start=0, duration=2, color="#15171C")], [Clip(kind="text", start=0, duration=2, text=TextSpec(text=f"{i}\nAaBb 123 ȘșĂă", font=i, size=H * 0.24, max_width="94%"))]], 1))
                labels.append("")
        elif kind == "titles":
            from ..library.titles import build
            from ..ops.fields import tidy

            for i in reg_names[:16]:
                s = Sequence(id="s", width=W * 2, height=H * 2, fps=30)
                d = Project(id="_c", name="c", active="s", sequences={"s": s}, font=VIDEO_FONT)
                clips, info = build(i, d, s, None, None, None, None, 1.0, {})
                layers = []
                for k in clips:
                    k = dict(k)
                    k.pop("layer", 0)
                    layers.append([Clip.model_validate(tidy(k, 30, k["duration"]))])
                for q in (0.25, 0.6):
                    frames.append(shot([[A(duration=info["duration"] + 1)], *layers], info["duration"] * q))
                    labels.append(f"{i} {q:.0%}")
        else:
            raise UserError(f"{kind} has nothing to look at")

    eng.on_gpu(shoot)
    r.images.append((jpeg(vis.sheet(frames, labels, cols=4 if kind in ("transitions", "animations", "titles") else None)), "image/jpeg"))
