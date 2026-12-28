"""Captions, titles and editing by transcript."""

from __future__ import annotations

import json
import math
from typing import Any, Literal

from ..core import timeline as tl
from ..core import transcript as tx
from ..core.anim import EvalCtx
from ..core.errors import UserError
from ..core.model import CaptionSpec, Clip, TextSpec, Word, new_id
from ..core.spoken import is_word
from ..core.timecode import fmt, snap
from ..library.titles import units
from .clips import main_tracks
from .fields import tidy
from .registry import Ed, op


@op("text")
def captions(
    ed: Ed, style: str = "hormozi", start: Any = None, end: Any = None, track: str | None = None, keywords: list[str] | None = None, max_words: int | None = None,
    overrides: dict[str, Any] | None = None, lang: str | None = None, srt: str | None = None, cues: list[Any] | None = None, tracks: list[str] | None = None,
    animate_words: bool = True, speaker_colors: dict[str, str] | None = None, keep: list[str] | None = None, breaks: list[Any] | None = None,
) -> dict[str, Any]:
    """Add captions over the timeline, or restyle the ones already there (start, end: only that part; the rest keeps its look). They follow the
    transcripts of the clips underneath, so they stay in sync after any later cut. Needs media_transcribe first, or srt=path / cues=[[t0, t1, "text"], ...].
    style: id from catalog(kind="caption_styles"). overrides: any style field (size, y, color, font, max_words, active={...}).
    A second language on screen: captions(lang="ro", track="Romanian") adds its own set above the first; without track the language is switched.
    keywords: words or phrases to emphasise. keep: phrases that stay on one page. breaks: sequence times where a new page starts."""
    from ..library.captions import phrase_hits, resolve_style

    s = ed.seq
    a = ed.time(start) if start is not None else 0.0
    b = ed.time(end) if end is not None else s.end()
    if b <= a:
        raise UserError("The sequence is empty: add clips before captions")
    d: dict[str, Any] = {"style": style, "overrides": overrides or {}, "keywords": keywords or [], "max_words": max_words, "lang": lang, "speaker_colors": speaker_colors or {}, "tracks": tracks, "keep": keep or [], "breaks": [ed.time(t) for t in breaks or []]}
    if srt or cues:
        from ..interchange.subtitles import read, words_from_cues

        cs = read(srt) if srt else [Word(t0=ed.time(c[0]), t1=ed.time(c[1]), text=c[2]) for c in cues or []]
        cs = [w.model_copy(update={"t0": w.t0 - a, "t1": w.t1 - a}) for w in cs]
        if animate_words:
            d |= {"source": "words", "words": words_from_cues(cs)}
        else:
            d |= {"source": "cues", "cues": cs}
    spec = CaptionSpec.model_validate(d)
    resolve_style(spec, ed.doc)
    if spec.source == "timeline":
        miss = tx.missing(ed.doc, s)
        words = tx.timeline_words(ed.doc, s, tracks, lang)
        if not words:
            raise UserError("No transcribed speech on the timeline", f"Run media_transcribe on: {', '.join(miss) or 'the clips with speech'}")
        if miss:
            ed.warn(f"No transcript yet for {', '.join(miss)}: their speech will have no captions")
        if keywords or keep:
            lost = [k for k in [*(keywords or []), *(keep or [])] if not phrase_hits(words, [k])]
            if lost:
                ed.warn(f"Not spoken here: {', '.join(lost)}")
    old = [(t, c) for t in s.tracks for c in t.clips if c.kind == "captions" and c.start < b and c.end > a and (c.captions and (c.captions.source == spec.source))]
    if track:  # a second set, for example another language, lives on a track of its own
        old = [(t, c) for t, c in old if track in (t.id, t.name)]
    others = [c for t in s.tracks for c in t.clips if c.kind == "captions" and c.start < b and c.end > a and all(c is not q for _, q in old)]

    def clear() -> dict[str, Any]:
        """A width that keeps lines out of the column of buttons of the app this will be posted in."""
        look = resolve_style(spec, ed.doc)
        room = round((680 - 2 * float((look["box"] or {}).get("pad_x", 0))) / 1080, 3)
        return {"width": room} if s.height > 1.6 * s.width and ed.doc.kind == "video" and look["width"] > room else {}

    def restyled(was: CaptionSpec) -> CaptionSpec:
        """Restyling keeps what was decided about the content, unless it is given again, and a new look stays where the old one was."""
        same = {k: getattr(spec, k) or getattr(was, k) for k in ("words", "cues", "keywords", "keep", "breaks", "speaker_colors", "censor", "lang", "tracks")}
        return spec.model_copy(update={**same, "hide": was.hide, "overrides": {**clear(), **({"y": was.overrides["y"]} if "y" in was.overrides else {}), **spec.overrides}})

    if old and start is None and end is None:
        for _, c in old:
            assert c.captions
            c.captions = restyled(c.captions)
            ed.touched.append(c.id)
        return {"restyled": [c.id for _, c in old], "style": style}
    if old:  # a part of them: never a second set on top of the first
        return _part(ed, old, a, b, restyled if spec.source == "timeline" else lambda _: spec, {"start": start, "end": end}, style)
    if s.height > 1.6 * s.width and ed.doc.kind == "video":
        look = resolve_style(spec, ed.doc)
        spec.overrides = {**clear(), **({"y": 0.7} if isinstance(look["y"], (int, float)) and 0.7 < look["y"] <= 1 and not others else {}), **spec.overrides}
    if others and "y" not in spec.overrides:  # two sets at the same height would cover each other
        from ..library.captions import style_y

        taken = min(style_y(q, s) for q in others)
        spec.overrides["y"] = round(max(0.08, taken - (0.1 if s.height > s.width else 0.13)), 3)
        ed.warn(f"Other captions are on screen, so these sit above them at y={spec.overrides['y']}")
    c = Clip(kind="captions", start=a, duration=round(b - a, 6), captions=spec, name="Captions")
    ed.tie(c, "start", start)
    ed.tie(c, "end", end)
    for i, t in enumerate(breaks or []):
        ed.tie(c, f"captions.breaks.{i}", t)
    if track:
        tr = next((t for t in s.tracks if track in (t.id, t.name)), None)
        if tr is None:
            from ..core.model import Track

            tr = Track(id=track if track.isidentifier() else f"cap{len(s.tracks)}", type="video", name=track, pinned=True)
            s.tracks.insert(max((i for i, t in enumerate(s.tracks) if t.type == "video"), default=-1) + 1, tr)
    else:
        vids = [t for t in s.tracks if t.type == "video"]
        tr = next((t for t in vids if t.name == "Captions" and not tl.overlaps(t, a, b)), None) or next((t for t in reversed(vids) if not t.clips and t is not vids[0]), None)
        if tr is None:
            tr = tl.free_track(s, a, b, "text", len(s.tracks))
        s.tracks.remove(tr)
        last = max((i for i, t in enumerate(s.tracks) if t.type == "video"), default=-1)
        s.tracks.insert(last + 1, tr)  # captions belong on top
        tr.name, tr.pinned = "Captions", True
    ed.put(tr, c, "error")
    ed.touched.append(c.id)
    return {"clip": c.id, "track": tr.id, "style": style}


def _part(ed: Ed, old: list[tuple[Any, Clip]], a: float, b: float, look: Any, given: dict[str, Any], style: str) -> dict[str, Any]:
    """Captions that are there get another look from a to b. What lies outside keeps its own, as clips before and after."""
    keep: list[tuple[Any, Clip]] = []
    fresh: list[tuple[Any, Clip]] = []  # one for each set: a second language keeps its own words
    for t, c in old:
        if c.captions and not any(t is q for q, _ in fresh):
            fresh.append((t, c.model_copy(deep=True, update={"captions": look(c.captions), "ties": {}})))
    for t, c in old:
        if c.start < a - 1e-6:
            keep.append((t, tl.tail_cut(c, c.end - a)))
        if c.end > b + 1e-6:
            keep.append((t, tl.head_cut(c, b - c.start, ed.fps)))
        t.clips.remove(c)
    taken: set[str] = set()
    for t, c in keep:
        c.ties = {k: v for k, v in c.ties.items() if k not in ("start", "end") or (k == "start") == (c.start < a)}
        if c.id in taken:
            c.id = new_id("c")
        taken.add(c.id)
        t.clips.append(c)
        tl.sort(t)
    for t, new in fresh:
        if new.id in taken:
            new.id = new_id("c")
        taken.add(new.id)
        new.start, new.duration = a, round(b - a, 6)
        for k, v in given.items():
            ed.tie(new, k, v)
        ed.put(t, new, "error")
    ed.touched += [*(c.id for _, c in fresh), *(c.id for _, c in keep)]
    return {"restyled": [c.id for _, c in fresh], "style": style, "from": fmt(a), "to": fmt(b), **({"kept_their_style": [f"{c.id} {fmt(c.start)}-{fmt(c.end)} {c.captions.style if c.captions else ''}" for _, c in keep]} if keep else {})}


@op("text")
def hide_captions(ed: Ed, start: Any, end: Any) -> dict[str, Any]:
    """Hide captions for a while (e.g. behind a full-screen title)."""
    a, b = ed.time(start), ed.time(end)
    n = 0
    for t in ed.seq.tracks:
        for c in t.clips:
            if c.kind == "captions" and c.captions:
                c.captions.hide.append([a, b])
                for i, v in enumerate((start, end)):
                    ed.tie(c, f"captions.hide.{len(c.captions.hide) - 1}.{i}", v)
                ed.touched.append(c.id)
                n += 1
    if not n:
        raise UserError("There are no captions")
    return {"hidden": f"{fmt(a)}-{fmt(b)}"}


def sample(words: str) -> str:
    """The note on a text clip that shows what a template came with. It stops being true when the words are changed."""
    return f"sample text: {words}"


@op("text")
def title(ed: Ed, template: str, at: Any = 0, duration: Any = None, text: Any = None, colors: list[str] | None = None, position: str | list[Any] | None = None, scale: float = 1.0, params: dict[str, Any] | None = None, behind: str | bool = False) -> dict[str, Any]:
    """Insert a designed, animated title from catalog(kind="titles"): lower thirds, big titles, quotes, lists, counters, CTAs, end cards...
    text: a string or a dict of the template's fields. Everything lands as ordinary, grouped, editable clips.
    at="@publish" shows it on that spoken word, duration="@done.end" keeps it until that one. Without text it shows sample words.
    plate, huge_word, rolling_number and opening_list find each of their words in the speech after ``at`` and finish arriving on it; params.when
    names the moments yourself, one for each word, those on the plate too: ["@one million", 4.2]. behind=true (or a matte asset) puts the title behind the person."""
    from ..library.titles import TEMPLATES, build
    from .charts import TITLES, from_title

    words = lambda: ed.warn(f"Title {template} shows its sample words, which are not yours. Give text: {json.dumps({k: v for k, v in TEMPLATES[template].fields.items() if k not in TEMPLATES[template].keep}, ensure_ascii=False)}")  # noqa: E731
    if template in TITLES:
        r = from_title(ed, template, at, duration, text, colors, position, params or {})
        if text is None:
            words()
            c = ed.find(r["clip"])[1]
            c.note = sample(json.dumps(c.chart.rows if c.chart else template))
        return r
    t0 = ed.time(at)
    dur = ed.length(duration, t0) if duration is not None else None
    params = dict(params or {})
    said: list[Any] = []
    lost: list[str] = []
    if template in TEMPLATES and TEMPLATES[template].spoken:
        said, lost = _moments(ed, template, text, at, t0, dur, params)
        if said:
            params["when"] = [round(t - t0, 4) for t, _ in said]
        params["room"] = round(t0 - _shot_start(ed, min([t for t, _ in said], default=t0)), 4)
    if template == "type_on" and "typing" not in params and (typed := _typed(ed, text, t0, dur)):
        params["typing"] = typed
    clips, info = build(template, ed.doc, ed.seq, text, dur, colors, position, scale, params)
    clips[0]["made"] = {**info["made"], "offset": round(float(clips[0].get("start", 0)), 6)}
    base = max((i for i, t in enumerate(ed.seq.tracks) if t.type == "video" and any(q.start < t0 + info["duration"] and q.end > t0 and q.kind != "captions" for q in t.clips)), default=0) + 1
    ids = []
    for d, word in zip(clips, info["on"]):
        layer = d.pop("layer", 0)
        c = Clip.model_validate(tidy(d, ed.fps, d["duration"]))
        if text is None and c.text and c.text.text:
            c.note = sample(c.text.text)
        stop = snap(t0 + c.start + c.duration, ed.fps)
        c.start = snap(t0 + c.start, ed.fps) if word is None else math.floor((t0 + c.start) * ed.fps + 0.02) / ed.fps  # on the frame before, so that nothing arrives late
        c.duration = max(1 / ed.fps, snap(c.duration, ed.fps) if word is None else round(stop - c.start, 6))
        c.group = info["group"]
        if word is not None and said and said[word][1]:
            ed.tie(c, "start", said[word][1], round(c.start - said[word][0], 6))
        elif is_word(at):
            ed.tie(c, "start", at, round(c.start - t0, 6))
        if is_word(duration) and dur is not None and abs(c.end - t0 - dur) < 1.5 / ed.fps:
            ed.tie(c, "end", duration)
        tr = tl.free_track(ed.seq, c.start, c.end, c.kind, base + layer)
        while ed.seq.tracks.index(tr) < base:
            base += 1
        ed.put(tr, c, "error")
        base = max(base, ed.seq.tracks.index(tr) - layer)
        ids.append(c.id)
    ed.touched += ids
    if text is None:
        words()
    main = tl.main_track(ed.seq)
    last = max((c.end for c in main.clips if c.id not in ids), default=0.0) if main and main.type == "video" else 0.0
    first = ed.find(ids[0])[1]
    first.made = {**(first.made or {}), "offset": round(first.start - t0, 6)}
    if duration is None and t0 < last - 0.3 and max(ed.find(i)[1].end for i in ids) > last + 0.1:
        ed.warn(f"This title stays {max(ed.find(i)[1].end for i in ids) - last:.1f}s longer than the last shot, over an empty picture: duration=\"end\" ends it with the film")
    out = {"group": info["group"], "clips": ids, "duration": info["duration"]}
    if said:
        out["words_at"] = {w: round(t, 2) for (_, _, w), (t, _) in zip(units(TEMPLATES[template], info["made"]["text"]), said)}
    if lost:
        out["not_said_there"] = f"{', '.join(lost)}: they come with the word before. params.when gives each word its own moment"
    if behind:
        from .looks import behind_subject

        out["behind"] = behind_subject(ed, f"group:{info['group']}", None if behind is True else str(behind))
        if template in TEMPLATES and "y" in TEMPLATES[template].params and position is None and not {"y", "shift"} <= {*params} and ed.grab:
            out |= _clear_of_person(ed, info, ids, out["behind"]["cutout"], t0, {"y", "shift", "size"} & {*params})
    if template in TEMPLATES and (TEMPLATES[template].spoken or params.get("typing")):
        for c in (ed.find(i)[1] for i in ids):  # a title that ends with its shot leaves by the cut
            if c.anim_out and any(q.kind in ("video", "image", "solid", "gradient", "generator") and q.id not in ids and abs(q.end - c.end) < 1.5 / ed.fps for t in ed.seq.tracks if t.type == "video" for q in t.clips if not q.masks):
                c.anim_out = None
    return out


def _clear_of_person(ed: Ed, info: dict[str, Any], ids: list[str], cutout: str | list[str], t0: float, asked: set[str]) -> dict[str, Any]:
    """Move a title that stands behind somebody to where the person hides as little of its words as possible, and make it smaller only if that is
    not enough. The outline comes from the cut-out itself, so hair and hands count too."""
    import numpy as np

    from ..library.titles import build
    from ..render.text import layout_text

    made = info["made"]
    W, H = ed.seq.width, ed.seq.height
    cs = [ed.find(i)[1] for i in ids]
    lo, hi = max(c.start for c in cs if c.kind == "text"), max(c.end for c in cs)
    lo = min(c.start for c in cs if c.kind == "text")
    ts = [lo + (hi - lo) * q for q in np.linspace(0.02, 0.98, 12)]
    only = {cutout} if isinstance(cutout, str) else {*cutout}
    fr = ed.grab(ed.doc, ed.seq.id, ts, 180, only, transparent=True)  # type: ignore[call-arg]
    body = np.stack([f[..., 3].astype(np.float32) / 255 for f in fr])
    h, w = body.shape[1:]
    total = np.pad(body.cumsum(1).cumsum(2), ((0, 0), (1, 0), (1, 0)))

    def hidden(x0: float, y0: float, x1: float, y1: float, since: float) -> float:
        """How much of a box the person covers while the word is there: the head moves, so what counts is nearly the worst moment, not the mean."""
        a, b, c, d = (int(np.clip(round(v), 0, m)) for v, m in ((x0 * w / W, w), (y0 * h / H, h), (x1 * w / W, w), (y1 * h / H, h)))
        every = np.sort((total[:, d, c] - total[:, b, c] - total[:, d, a] + total[:, b, a])[[t >= min(since, ts[-1]) for t in ts]]) / max(1, (c - a) * (d - b))
        return float(every[-2:].mean())

    def parts(**p: Any) -> tuple[list[Any], dict[str, Any]]:
        return build(made["title"], ed.doc, ed.seq, made["text"], made["duration"], list(made["colors"]), None, made["scale"], {**made["params"], **p})

    def cost(raw: list[Any]) -> tuple[float, float]:
        """How many letters cannot be read, as a share of the word that loses most, and how much of all words is hidden."""
        worst, every = 0.0, []
        for d in raw:
            if d["kind"] != "text":
                continue
            lay = layout_text(TextSpec(**d["text"]), EvalCtx(w=W, h=H))
            x, y = d["transform"]["x"] - d["transform"]["anchor"][0] * lay.w, d["transform"]["y"] - lay.h / 2
            since = t0 + d.get("start", 0.0) + float((d.get("anim_in") or {}).get("duration", 0.0))
            qs = [hidden(x + c.x, y + c.y - c.size * 0.55, x + c.x + c.adv, y + c.y, since) for c in lay.clusters if c.text.strip()]
            every += qs
            worst = max(worst, sum(min(1.0, max(0.0, q - 0.25) * 2.5) for q in qs) / max(1, len(qs)))
        return worst, sum(every) / max(1, len(every))

    first = 244 / 1920 if H > 1.5 * W else 0.07  # the first letters stay below the bar at the top of the app
    best: tuple[float, dict[str, Any], float] | None = None
    given = {k: v for k, v in made["params"].items() if k in asked}
    for size in [given["size"]] if "size" in given else (1.0, 0.9, 0.8, 0.7, 0.6):
        top = first + 0.72 * 196 * size / 1920 * (1 if H > 1.5 * W else 1.5)
        for step in range(1 if "y" in given else 5):
            for shift in [given["shift"]] if "shift" in given else (0.1, -0.1, 0.2, -0.2, 0.3, -0.3):
                p = {"y": given.get("y", round(top + 0.018 * step, 4)), "shift": shift, "size": size}
                raw, _ = parts(**p)
                worst, mean = cost(raw)
                score = worst * 6 + mean * 0.8 + (1 - size) * 1.3 + 0.02 * step + 0.05 * (abs(shift) - 0.1)
                if best is None or score < best[0]:
                    best = (score, p, worst)
    assert best is not None
    raw, _ = parts(**best[1])
    for c, d in zip(cs, raw):
        d.pop("layer", 0)
        n = Clip.model_validate(tidy(d, ed.fps, d["duration"]))
        for f in ("text", "shape", "transform", "anim_in", "anim_out"):
            setattr(c, f, getattr(n, f))
    cs[0].made = {**(cs[0].made or {}), "params": {**made["params"], **best[1]}}
    if best[2] > 0.2:
        ed.warn(f"The person hides {best[2]:.0%} of the letters of a word of this title wherever it stands. Frame them lower with op frame_face (y 0.53 to 0.58) before the title, use shorter words, or leave out behind")
    return {"placed": {**best[1], "letters_hidden": round(best[2], 2)}}


def _shot_start(ed: Ed, t: float) -> float:
    """The last change of picture before a moment. A title that belongs to this shot does not begin over the one before."""
    from .clips import picture_box

    cut = 0.0
    for tr in ed.seq.tracks:
        cs = [c for c in tr.clips if tr.type == "video" and not tr.hidden and c.enabled and c.kind in ("video", "image", "sequence", "html", "solid", "gradient", "generator") and not c.masks]
        for c in cs:
            if not cut < c.start <= t + 1e-6:
                continue
            _, _, w, h = picture_box(ed, c, 0.0)
            goes_on = any(q.asset and q.asset == c.asset and abs(q.end - c.start) < 0.5 / ed.fps and abs(tl.source_range(q)[1] - tl.source_range(c)[0]) < 1.5 / ed.fps and c.transition_in is None and picture_box(ed, q, q.duration)[2:] == picture_box(ed, c, 0.0)[2:] for q in cs)
            if w * h > 0.35 * ed.seq.width * ed.seq.height and not goes_on:
                cut = c.start
            size, side = c.transform.scale, c.crop.bottom
            if isinstance(size, dict) and isinstance(side, dict) and len(side.get("kf") or []) > 1:  # a speaker on the way into a window: what stands beside it waits
                cut = max(cut, min(t, c.start + 0.8 * float(side["kf"][1]["t"])))
    return cut


def _typed(ed: Ed, text: Any, t0: float, dur: float | None) -> float | None:
    """How long a line takes to be said, when somebody says it while it is typed."""
    from ..core import spoken as sp

    line = text.get("text") if isinstance(text, dict) else text
    heard = sp.heard(ed.doc, ed.seq)
    hit = _named(heard, line, t0 - 0.35, t0 + (dur or 5.0)) if isinstance(line, str) and line.strip() else None
    if hit is None or hit[1] != len(line.split()):  # type: ignore[union-attr] - a hit came from a line
        return None
    return round(max(0.4, heard[hit[0] + hit[1] - 1].t1 - t0 - 0.25), 3)


def _moments(ed: Ed, template: str, text: Any, at: Any, t0: float, dur: float | None, params: dict[str, Any]) -> tuple[list[tuple[float, str | None]], list[str]]:
    """When each word of a title is said (sequence time) and how that word is named, and the words nobody says there."""
    from ..core import spoken as sp
    from ..library.titles import TEMPLATES, _fields

    t = TEMPLATES[template]
    every = units(t, _fields(t, text))
    if given := params.pop("when", None):
        if not isinstance(given, list) or len(given) != len(every):
            raise UserError(f"when needs one moment for each of the {len(every)} words: {' '.join(w for *_, w in every)}", 'For example "when": ["@first", "@second.end", 4.2]')
        return [(ed.said(v).t, v) if is_word(v) else (ed.time(v), None) for v in given], []
    heard = sp.heard(ed.doc, ed.seq)
    end = t0 + (dur or t.dur)
    if not [w for w in heard if t0 - 0.35 <= w.t0 < end]:
        return [], []
    out: list[tuple[float, str | None]] = []
    lost: list[str] = []
    groups: dict[tuple[str, int], list[str]] = {}
    for f, n, w in every:
        groups.setdefault((f, n), []).append(w)
    before = t0 - 0.35
    for (f, _), ws in groups.items():
        since = before if isinstance(t.fields[f], list) else t0 - 0.35  # items come one after the other, fields in any order
        whole = _named(heard, " ".join(ws), since, end)
        for i, w in enumerate(ws):
            if not sp.plain(w):  # "&" and "–" come with the word before
                out.append((out[-1][0] if out else t0, None))
                continue
            hit = (whole[0] + i, whole[1]) if whole and whole[1] == len(ws) else (_named(heard, w, since, end) or (None, 0))
            if hit[0] is None or not sp.plain(heard[hit[0]].text):
                last = out[-1][0] if out else t0
                out.append((last + (0.08 if out else 0.0), None))
                lost.append(w)
                continue
            j = hit[0]
            same = [i2 for i2, _ in sp._hits(heard, heard[j].text)]
            word = heard[j].text.strip(".,!?;:…\"“”„()")
            out.append((heard[j].t0, f"@{word}#{same.index(j) + 1}" if len(same) > 1 else f"@{word}"))
            since = heard[j].t0 + 0.01
        before = max(before, since)
    if every and is_word(at) and out[0][1] is None:
        out[0] = (t0, at)
    return out, lost


def _named(heard: list[Any], text: str, since: float, end: float) -> tuple[int, int] | None:
    """First place after a moment where this is said: (index, number of heard words)."""
    from ..core import spoken as sp

    return next(((i, j - i) for i, j in sp._hits(heard, text) if since <= heard[i].t0 < end), None)


# --------------------------------------------------------------------------- editing by words


def spoken(ed: Ed) -> list[Word]:
    ws = tx.timeline_words(ed.doc, ed.seq)
    if not ws:
        miss = tx.missing(ed.doc, ed.seq)
        raise UserError("No transcript on the timeline", f"Run media_transcribe on {', '.join(miss)}" if miss else "The timeline has no speech")
    return ws


def word_edges(words: list[Word], i: int, j: int, limit: float = 0.12) -> tuple[float, float]:
    """Cut points in the gaps around words[i:j], so no neighbour is clipped."""
    a, b = words[i].t0, words[j - 1].t1
    if i > 0:
        gap = a - words[i - 1].t1
        a -= min(limit, max(0.0, gap / 2))
    else:
        a = max(0.0, a - limit)
    if j < len(words):
        gap = words[j].t0 - b
        b += min(limit, max(0.0, gap / 2)) if gap < limit * 2 else gap - min(limit, gap / 2)
    return a, b


def cut_ranges(ed: Ed, ranges: list[tuple[float, float]], crossfade: float = 0.0) -> float:
    """Remove ranges (sequence time) from the talking tracks, last first. Returns the seconds removed."""
    from ..core.model import Transition

    merged: list[list[float]] = []
    for a, b in sorted(ranges):
        if b - a < 1.5 / ed.fps:
            continue
        if merged and a <= merged[-1][1] + 1 / ed.fps:
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b])
    cut = main_tracks(ed)
    before = ed.seq.end()
    joins = []
    for a, b in reversed(merged):
        notes: list[str] = []
        tl.remove_range(ed.seq, a, b, ed.fps, cut, True, notes, ed.beds())
        for x in notes:
            ed.warn(x)
        joins = [snap(a, ed.fps), *[j - (b - a) for j in joins]]
    if crossfade > 0:
        for tr in ed.seq.tracks:
            if tr.id in cut:
                for c in tr.clips:
                    if any(abs(c.start - j) < 2 / ed.fps for j in joins) and tl.prev_clip(tr, c, ed.fps) and c.transition_in is None:
                        c.transition_in = Transition(type="crossfade", duration=max(1 / ed.fps, snap(crossfade, ed.fps)))
    return before - ed.seq.end()


@op("text")
def remove_silence(ed: Ed, min_length: float = 0.45, keep: float = 0.12, threshold_db: float | None = None, use: Literal["auto", "words", "level"] = "auto", crossfade: float = 0.0) -> dict[str, Any]:
    """Tighten a talking video: cut pauses longer than min_length, leaving ``keep`` seconds of air at each side. Uses word timing when there
    is a transcript, sound level otherwise. Overlays, captions and music stay in sync."""
    ranges: list[tuple[float, float]] = []
    words = tx.timeline_words(ed.doc, ed.seq)
    if use == "words" and not words:
        raise UserError("No transcript on the timeline", "Run media_transcribe, or use='level'")
    if words and use != "level":
        prev = 0.0
        for w in [*words, None]:
            t = w.t0 if w else ed.seq.end()
            if t - prev >= min_length:
                a = prev + keep if prev > 0 else 0.0
                b = t - keep if w else t
                if b > a:
                    ranges.append((a, b))
            if w:
                prev = max(prev, w.t1)
        how = "words"
    else:
        from pathlib import Path

        from ..ai.registry import Job, check_params, get

        cache: dict[str, Any] = {}
        mains = main_tracks(ed)
        for tr in ed.seq.tracks:
            if tr.id not in mains:
                continue
            for c in tr.clips:
                if not c.asset or c.kind not in ("video", "audio") or c.audio.mute or not ed.asset(c.asset).has_audio:
                    continue
                if c.asset not in cache:
                    t = get("silence_detect")
                    cache[c.asset] = t.fn(Job(Path("/dev/null")), ed.asset(c.asset), check_params(t, {"min_length": min_length, "padding": 0.0, "threshold_db": threshold_db})).sidecar["silences"]
                from ..core.retime import clip_time

                lo, hi = tl.source_range(c)
                for s0, s1 in cache[c.asset]:
                    s0, s1 = max(s0, lo), min(s1, hi)
                    if s1 - s0 < min_length:
                        continue
                    p, q = clip_time(c, s0), clip_time(c, s1)
                    if p is not None and q is not None:
                        ranges.append((c.start + min(p, q) + keep, c.start + max(p, q) - keep))
        how = "level"
    if not ranges:
        return {"cuts": 0, "note": f"no pause longer than {min_length}s"}
    lost = cut_ranges(ed, ranges, crossfade)
    return {"cuts": len(ranges), "removed_seconds": round(lost, 2), "duration": round(ed.seq.end(), 2), "by": how}


@op("text")
def cut_words(ed: Ed, phrase: str | list[str] | None = None, start: Any = None, end: Any = None, nth: int = 1, every: bool = False) -> dict[str, Any]:
    """Delete spoken words from the video by their text (cuts land in the gaps between words). phrase: exact words as in transcript_get;
    a list removes several. every=true removes all occurrences. Or give start/end in sequence time, snapped to whole words."""
    words = spoken(ed)
    spans: list[tuple[int, int]] = []
    if phrase:
        for p in phrase if isinstance(phrase, list) else [phrase]:
            if every:
                n = 1
                while True:
                    try:
                        spans.append(tx.find_phrase(words, p, n))
                        n += 1
                    except UserError:
                        if n == 1:
                            raise
                        break
            else:
                spans.append(tx.find_phrase(words, p, nth))
    elif start is not None and end is not None:
        a, b = ed.time(start), ed.time(end)
        idx = [i for i, w in enumerate(words) if (w.t0 + w.t1) / 2 >= a and (w.t0 + w.t1) / 2 <= b]
        if not idx:
            raise UserError("No words in that range")
        spans.append((idx[0], idx[-1] + 1))
    else:
        raise UserError("Give phrase, or start and end")
    said = [" ".join(w.text for w in words[i:j]) for i, j in spans]
    lost = cut_ranges(ed, [word_edges(words, i, j) for i, j in spans])
    return {"cut": said if len(said) < 20 else len(said), "removed_seconds": round(lost, 2), "duration": round(ed.seq.end(), 2)}


@op("text")
def keep_words(ed: Ed, ranges: list[Any], pad: float = 0.12) -> dict[str, Any]:
    """Keep only these parts of the talk and drop everything else. ranges: [[start, end], ...] in sequence time (snapped to whole words)
    or phrases as text. Order on the timeline is kept."""
    words = spoken(ed)
    keep: list[tuple[float, float]] = []
    for r in ranges:
        if isinstance(r, str):
            i, j = tx.find_phrase(words, r)
        else:
            a, b = ed.time(r[0]), ed.time(r[1])
            idx = [k for k, w in enumerate(words) if (w.t0 + w.t1) / 2 >= a - 1e-3 and (w.t0 + w.t1) / 2 <= b + 1e-3]
            if not idx:
                raise UserError(f"No words between {r[0]} and {r[1]}")
            i, j = idx[0], idx[-1] + 1
        a, b = word_edges(words, i, j, pad)
        keep.append((a, min(b, words[j - 1].t1 + pad)))
    keep.sort()
    drop = []
    t = 0.0
    for a, b in keep:
        if a > t:
            drop.append((t, a))
        t = max(t, b)
    drop.append((t, ed.seq.end()))
    cut_ranges(ed, drop)
    return {"kept": len(keep), "duration": round(ed.seq.end(), 2)}


@op("text")
def remove_fillers(ed: Ed, words: list[str] | None = None, repeats: bool = True, pauses: float | None = None) -> dict[str, Any]:
    """Remove filler sounds (um, uh, erm, ăă...) and stuttered repeats. words: your own list, may include phrases such as "you know".
    pauses: also cut silences longer than this."""
    said = spoken(ed)
    fill = {w.lower() for w in (words or ["um", "umm", "uh", "uhh", "uhm", "erm", "er", "ah", "hmm", "mm", "mhm", "ăă", "îîî", "ăăă", "eh", "euh", "äh", "ähm", "ehm", "este"])}
    single = {f for f in fill if " " not in f}
    phrases = [f for f in fill if " " in f]
    norm = [w.text.lower().strip('.,!?;:"…-') for w in said]
    spans: list[tuple[int, int]] = [(i, i + 1) for i, w in enumerate(norm) if w in single]
    for p in phrases:
        k = p.split()
        spans += [(i, i + len(k)) for i in range(len(norm) - len(k) + 1) if norm[i : i + len(k)] == k]
    if repeats:
        for i in range(len(norm) - 1):
            if norm[i] and norm[i] == norm[i + 1] and said[i + 1].t0 - said[i].t1 < 0.6 and norm[i] not in ("very", "really", "no", "yes", "da", "nu", "foarte", "so", "bye", "ha"):
                spans.append((i, i + 1))
    if not spans and pauses is None:
        return {"removed": 0, "note": "no fillers found"}
    gone = [" ".join(norm[i:j]) for i, j in sorted(spans)]
    lost = cut_ranges(ed, [word_edges(said, i, j) for i, j in spans]) if spans else 0.0
    out: dict[str, Any] = {"removed": len(spans), "words": sorted(set(gone))[:20], "removed_seconds": round(lost, 2)}
    if pauses is not None:
        out["pauses"] = remove_silence(ed, min_length=pauses)
    out["duration"] = round(ed.seq.end(), 2)
    return out


@op("text")
def bleep(ed: Ed, words: list[str], mode: Literal["bleep", "mute"] = "bleep") -> dict[str, Any]:
    """Censor spoken words with a tone or silence (captions show them starred)."""
    from ..audio.sfx import render_file
    from ..core.model import Asset
    from ..media.probe import probe

    want = {w.lower() for w in words}
    hits = [w for w in spoken(ed) if w.text.lower().strip('.,!?;:"') in want]
    if not hits:
        raise UserError("None of those words is spoken")
    n = 0
    for w in hits:
        for t in ed.seq.tracks:
            for c in t.clips:
                if c.start <= w.t0 < c.end and c.asset and ed.asset(c.asset).has_audio and not c.audio.mute and t.bus != "music":
                    a, b = w.t0 - c.start, w.t1 - c.start
                    g = c.audio.gain_db if isinstance(c.audio.gain_db, dict) and "kf" in c.audio.gain_db else {"kf": [{"t": 0.0, "v": float(c.audio.gain_db or 0) if not isinstance(c.audio.gain_db, dict) else 0.0, "ease": "hold"}]}
                    lvl = g["kf"][0]["v"]
                    g["kf"] = sorted([*g["kf"], {"t": round(a - 0.01, 3), "v": lvl, "ease": "linear"}, {"t": round(a, 3), "v": -90, "ease": "hold"}, {"t": round(b, 3), "v": -90, "ease": "linear"}, {"t": round(b + 0.01, 3), "v": lvl, "ease": "hold"}], key=lambda k: k["t"])
                    c.audio.gain_db = g
                    ed.touched.append(c.id)
                    n += 1
        if mode == "bleep":
            p = render_file("beep_censor", {"duration": max(0.1, w.t1 - w.t0)}, 0)
            asset: Asset = probe(p)
            same = next((q for q in ed.doc.assets.values() if q.path == asset.path), None)
            if same is None:
                ed.doc.assets[asset.id] = asset
                same = asset
            k = Clip(kind="audio", asset=same.id, start=w.t0, duration=max(1 / ed.fps, snap(w.t1 - w.t0, ed.fps)))
            tr = next((t for t in ed.seq.tracks if t.type == "audio" and t.bus == "sfx" and not tl.overlaps(t, k.start, k.end)), None)
            if tr is None:
                tr = tl.free_track(ed.seq, k.start, k.end, "audio", len(ed.seq.tracks))
                tr.bus, tr.name = "sfx", "SFX"
            ed.put(tr, k, "error")
    for t in ed.seq.tracks:
        for c in t.clips:
            if c.captions:
                c.captions.censor = sorted({*c.captions.censor, *want})
    return {"censored": len(hits), "clips": n}
