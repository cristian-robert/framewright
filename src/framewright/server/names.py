"""Every library name and every value an edit writes must be usable, whichever operation wrote it. Checked before saving, so a typo never breaks a project."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from ..core.errors import UserError
from ..core.model import Clip, Project


def _clip(c: Clip) -> None:
    from ..audio.registry import get as audio_fx
    from ..library.animations import preset
    from ..render.compositor import blend_id
    from ..render.registry import registry

    for slot, a in (("in", c.anim_in), ("out", c.anim_out), ("loop", c.anim_loop)):
        if a:
            preset(a.type, slot)
    for t in (c.transition_in, c.transition_out):
        if t:
            registry().get("transition", t.type)
    for e in c.effects:
        if e.type != "glsl":
            registry().get("effect", e.type)
    if c.generator and c.generator.type != "glsl":
        registry().get("generator", c.generator.type)
    blend_id(c.blend)
    for f in c.audio.fx:
        audio_fx(f.type)


def check(before: dict[str, Any], doc: Project, known: Callable[[], set[tuple[str, str]]] = lambda: set()) -> None:
    """Look only at what changed, so a project that already has a bad name can still be repaired."""
    from ..audio.registry import get as audio_fx
    from ..library.captions import resolve_style
    from ..ops import values
    from ..render.compositor import blend_id
    from ..render.registry import registry

    old = {c["id"]: c for s in before["sequences"].values() for t in s["tracks"] for c in t["clips"]}
    olds = {(s["id"], t["id"]): t for s in before["sequences"].values() for t in s["tracks"]}
    for s in doc.sequences.values():
        for t in s.tracks:
            was = olds.get((s.id, t.id), {})
            if [e.model_dump(mode="json") for e in t.effects] != was.get("effects", []) or t.blend != was.get("blend", "normal") or [f.model_dump(mode="json") for f in t.audio_fx] != was.get("audio_fx", []):
                blend_id(t.blend)
                for e in t.effects:
                    if e.type != "glsl":
                        registry().get("effect", e.type)
                for f in t.audio_fx:
                    audio_fx(f.type)
            for c in t.clips:
                if old.get(c.id) == c.model_dump(mode="json"):
                    continue
                try:
                    _clip(c)
                    if c.captions:
                        resolve_style(c.captions, doc)
                except UserError as e:
                    raise UserError(f"clip {c.id}: {e.message}", e.hint) from None
                for q in values.of_clip(doc, s, c):
                    if q.key not in known():
                        raise values.refuse(f"clip {values.called(c)}", q)
        if s.model_dump(mode="json", include={"effects"})["effects"] != before["sequences"].get(s.id, {}).get("effects", []):
            for e in s.effects:
                if e.type != "glsl":
                    registry().get("effect", e.type)
