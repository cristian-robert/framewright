"""Automatic review of a sequence: the mistakes a careful editor looks for before delivery."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from ..core import hosts
from ..core import timeline as tl
from ..core import transcript as tx
from ..core.anim import EvalCtx, max_abs
from ..core.errors import UserError
from ..core.links import reader
from ..core.model import Asset, Clip, Project, Sequence
from ..core.retime import is_plain
from ..core.timecode import even, fmt, footage_rate, to_frame
from ..ops.values import everything, short_name
from ..ops.text import sample
from ..render.html import HIDDEN, page_errors
from . import craft, damage, pace, privacy, smalltext
from .visual import SAFE, Area


SLACK = 30  # px at 1080x1920 a line may reach into the area of the app: from phone to phone it differs by more
SOFT = 1.4  # enlarged more than this, a face loses the texture of its skin


def _stutter(src: float, fps: float) -> tuple[str, str] | None:
    """What an uneven frame rate does to footage, and what helps. Footage with nearly twice the frames hides it."""
    if src < 20 or src > 1.9 * fps or even(src, fps):
        return None
    if src < fps:
        n = round(fps / (fps - src))
        return f"one frame in {n} is shown twice", f"op set_sequence fps={src:g} when most of the footage has that rate; else media_tool interpolate_frames with fps={fps:g}, then op replace; not for a person, whose face tears in invented frames"
    return f"one frame in {round(src / (src - fps))} is left out", f"op set_sequence fps={src:g}, or keep it when little moves in this clip"


def _page_problems(doc: Project, c: Any, seq: Sequence) -> list[tuple[str, str, float]]:
    """Text on an html page that is cut off, tiny, or lies on other text for a second or longer (not just while passing by)."""
    from ..render.html import ensure_html, page_text

    ensure_html(c, seq, doc=doc)
    found: dict[tuple[str, str], list[float]] = {}
    for t, items in page_text(c, seq, doc):
        for i, (s, x0, y0, x1, y1, h) in enumerate(items):
            on = x1 > 0 and x0 < 1 and y1 > 0 and y0 < 1
            if on and (x0 < -0.004 or y0 < -0.004 or x1 > 1.004 or y1 > 1.004):
                found.setdefault(("cut", s), []).append(t)
            if on and h * seq.height < min(seq.width, seq.height) * 0.024:
                found.setdefault(("tiny", s), []).append(t)
            for s2, a0, b0, a1, b1, _ in items[i + 1 :]:
                over = max(0.0, min(x1, a1) - max(x0, a0)) * max(0.0, min(y1, b1) - max(y0, b0))
                if s2 != s and over > 0.35 * min((x1 - x0) * (y1 - y0), (a1 - a0) * (b1 - b0)):
                    found.setdefault(("over", f"{s[:28]}\" and \"{s2[:28]}"), []).append(t)
    say = {"cut": ("warning", "Page text is cut off at the frame edge"), "tiny": ("info", "Page text is very small"), "over": ("warning", "Page texts lie on top of each other")}
    out = [(say[k][0], f"{say[k][1]}: \"{s}\"", ts[0]) for (k, s), ts in found.items() if len(ts) >= 2]
    return sorted(out, key=lambda q: q[2])[:12]


def _use(platform: str | None) -> str:
    """The post or ad whose app buttons a text was held against, in words."""
    where = {"tiktok": "TikTok", "reels": "Reels", "shorts": "Shorts"}.get((platform or "").removesuffix("_ad"), "the vertical apps")
    return f"{'an ad' if platform == 'ads' or (platform or '').endswith('_ad') else 'a normal post'} on {where}"


def _caption_outside(engine: Any, doc: Project, seq: Sequence, c: Any, pages: list[Any], safe: Area) -> tuple[float, str] | None:
    """First caption page whose ink leaves the area free of app buttons, and where."""
    ps = sorted(pages, key=lambda q: -sum(len(w.text) for w in q.words))[:6]
    ts = [(p.start + p.end) / 2 for p in ps]
    for p, a in zip(ps, engine.frames(doc, seq.id, ts, 360, {c.id}, transparent=True)):
        ys, xs = np.nonzero(a[..., 3] > 100)
        if not len(xs):
            continue
        h, w = a.shape[:2]
        l, r, t, b = xs.min() / w * 1080, xs.max() / w * 1080, ys.min() / h * 1920, ys.max() / h * 1920
        by, where = safe.over(l, t, r, b)
        if by > SLACK:
            return p.start, where
    return None


def _cover_cut(engine: Any, doc: Project, seq: Sequence) -> tuple[float, str, str] | None:
    """Words on a vertical cover that the 3:4 tile of the Instagram profile grid cuts off: when, which, where. The cover is the first frame, or the marker "cover"."""
    from ..ai._vision_apple import apple
    from .visual import tile

    t = next((m.t for m in seq.markers if m.name.strip().lower() == "cover"), 0.0)
    ours = {c.id for tr in seq.tracks for c in tr.clips if c.kind not in ("video", "audio")}  # words we put there, not signs that were filmed
    if not ours or abs(seq.width / seq.height - 9 / 16) > 0.02:
        return None
    img = engine.frames(doc, seq.id, [t], 1080, ours)[0]
    h = img.shape[0]
    _, y0, _, y1 = tile(img.shape[1], h)
    cut = []
    for q in apple().call("vision", img=np.ascontiguousarray(img[..., [2, 1, 0, 3]]), do=["text"], langs=[], min_height=0.0, words=False)["text"]:
        top, bottom = q["box"][1] * h, q["box"][3] * h
        if q["conf"] >= 0.4 and len(q["text"].strip()) > 1 and (top < y0 - 0.15 * (bottom - top) or bottom > y1 + 0.15 * (bottom - top)):
            cut.append((q["text"], "top" if top < y0 else "bottom"))
    return (t, "\" and \"".join(s[:40] for s, _ in cut[:3]), cut[0][1]) if cut else None


def _app_preview(engine: Any, doc: Project, seq: Sequence, add: Any) -> None:
    """The rules of the App Store for the video on the product page."""
    from ..core import places

    end = seq.end()
    try:
        p, (w, h) = places.app_preview(seq.width, seq.height)
    except UserError as e:
        add("error", f"No app preview has this shape: {e.message}", fix=e.hint)
        p, (w, h) = places.PLACES["app_preview_iphone"], (886, 1920)
    for level, what, fix in places.video_faults(p, w, h, end, min(seq.fps, 30.0)):
        add(level, f"The app preview {what}", fix=fix)
    t = next((m.t for m in seq.markers if m.name.strip().lower() == "cover"), 5.0)
    if end > t:
        a = engine.frames(doc, seq.id, [t], 320)[0][..., :3].astype(np.float32)
        if a.std() < 9:
            add("warning", f"The frame at {t:g} s is nearly empty, and it is the picture people see before they press play", t, fix="show the app at 5 s, or choose another poster frame in App Store Connect")
    framed = next((c for tr in seq.tracks for c in tr.clips if c.device is not None and c.enabled), None)
    if framed:
        add("warning", "A device is drawn around the app: guideline 2.3.4 allows only screen captures of the app, with text and voice on top", framed.start, framed.id, "op device (type none), then set size=null and fit=cover, so that the recording fills the picture")
    if not any(c.kind in ("video", "image") and c.enabled for tr in seq.tracks for c in tr.clips):
        add("warning", "No recording of the app is on the timeline: an app preview has to show the app itself (guideline 2.3.4)", 0.0)


def face_hidden(full: np.ndarray, less: np.ndarray, box: tuple[float, float, float, float]) -> float:
    """Share of a face that changes when the text is taken away. An oval, because the corners of a face box are background."""
    h, w = full.shape[:2]
    x0, y0, x1, y1 = box
    yy, xx = np.mgrid[0:h, 0:w]
    oval = ((xx / w - (x0 + x1) / 2) / max(1e-6, 0.4 * (x1 - x0))) ** 2 + ((yy / h - (y0 + y1) / 2) / max(1e-6, 0.42 * (y1 - y0))) ** 2 < 1
    changed = np.abs(full.astype(np.int16) - less.astype(np.int16)).max(2) > 24
    return float(changed[oval].mean()) if oval.any() else 0.0


def _media(doc: Project, seq: Sequence) -> set[str]:
    """Assets that a sequence shows or plays, also through nested ones."""
    out: set[str] = set()
    todo, seen = [seq], {seq.id}
    while todo:
        for c in (c for t in todo.pop().tracks for c in t.clips):
            out.update(c.files())
            if c.sequence in doc.sequences and c.sequence not in seen:
                seen.add(c.sequence)
                todo.append(doc.sequences[c.sequence])
    return out


def before_export(engine: Any, doc: Project, seq: Sequence, lo: float = 0.0, hi: float | None = None) -> list[dict[str, Any]]:
    """Errors in this part that need neither picture nor sound to be found: captions without words, sample text, text off the canvas, lost files."""
    away = {c.id for t in seq.tracks for c in t.clips if c.end <= lo or (hi is not None and c.start >= hi)}
    try:
        return [q for q in check(engine, doc, seq, deep=False, quick=True)["issues"] if q["level"] == "error" and q.get("clip") not in away]
    except Exception as e:  # looking for mistakes never stands in the way of the film
        return [{"level": "error", "what": f"Could not be checked before the export: {e}"}]


def check(engine: Any, doc: Project, seq: Sequence, platform: str | None = None, deep: bool = True, quick: bool = False) -> dict[str, Any]:
    """Problems first, then measured facts. quick: only what the document tells."""
    issues: list[dict[str, Any]] = []
    fps = seq.fps
    end = seq.end()

    def add(level: str, what: str, t: float | None = None, clip: str | None = None, fix: str | None = None) -> None:
        d: dict[str, Any] = {"level": level, "what": what}
        if t is not None:
            d["at"] = fmt(t)
        if clip:
            d["clip"] = clip
        if fix:
            d["fix"] = fix
        issues.append(d)

    if end <= 0:
        return {"issues": [{"level": "error", "what": "The sequence is empty"}]}
    photo = doc.kind == "photo"  # one picture: nothing about time, sound or pace applies
    for p in tl.validate(doc):
        add("error", p)
    broken = False
    for where, c0, q0 in everything(doc, seq.id):
        at = f'{{"op": "set", "clip": "{c0.id}", "{short_name(q0.path)}": ...}}. ' if c0 else ""
        add("warning" if q0.range else "error", f"{where}: {q0.what}", c0.start if c0 else None, c0.id if c0 else None, at + q0.hint)
        broken |= not q0.range
    for c, ref in hosts.missing(seq):
        add("warning", f"It is drawn on a clip that does not exist ({ref}), so it is not shown", c.start, c.id, "set follow={\"clip\": \"<id>\"} to the clip it belongs to, or op remove")
    needed, elsewhere = _media(doc, seq), {f for s in doc.sequences.values() for t in s.tracks for c in t.clips for f in c.files()}
    gone = [a for a in doc.assets.values() if a.id in elsewhere and not Path(a.path).exists()]
    for a in gone:
        here = a.id in needed
        add("error" if here else "info", f"Media file is gone: {a.path}" + ("" if here else ", used in another sequence"), fix="media_import the file again and use op replace")
    open_ = privacy.loose(doc, needed, add)
    if broken or open_ or any(a.id in needed for a in gone):  # neither picture nor sound can be made
        return {"verdict": "fix errors first", "sequence": seq.id, "issues": issues, "facts": {"duration": round(end, 2)}}

    # ---- structure
    vids = [t for t in seq.tracks if t.type == "video" and not t.hidden]
    cover: list[tuple[float, float]] = sorted((c.start, c.end) for t in vids for c in t.clips if c.enabled and c.kind not in ("captions", "null", "adjustment"))
    t0 = 0.0
    for a, b in cover:
        if a > t0 + 1.5 / fps:
            add("error" if a - t0 > 0.1 else "warning", f"Empty picture for {a - t0:.2f}s (background shows)", t0, fix="close_gaps, or extend the clip before")
        t0 = max(t0, b)
    if end > t0 + 1.5 / fps and not photo:
        add("warning", f"Picture ends at {fmt(t0)} but the timeline runs to {fmt(end)}", t0)
    main = next((t for t in vids if t is tl.main_track(seq)), None)
    uneven: dict[str, tuple[Asset, Clip]] = {}
    soft: dict[str, tuple[float, float, Asset, Clip]] = {}
    for t in vids:
        for c in t.clips:
            if c.kind in ("video", "image") and c.duration < 4 / fps and not photo:
                add("warning", f"Very short shot ({to_frame(c.duration, fps)} frames): reads as a flash", c.start, c.id)
            if c.kind == "video" and c.asset:
                a2 = doc.assets.get(c.asset)
                if a2 and c.enabled and (is_plain(c.retime) or a2.interpret.get("fps")):
                    uneven.setdefault(a2.id, (a2, c))
                if a2 and a2.width and a2.height and c.fit != "none" and not (c.device or c.view):
                    box = c.size if isinstance(c.size, (list, tuple)) else (seq.width, seq.height)  # [w, null] keeps the proportions; an animated size is not judged
                    each = [x / y for x, y in zip(box, (a2.width, a2.height)) if isinstance(x, (int, float))] if c.size is None or box is c.size else []
                    fitted = (min if c.fit == "contain" else max)(each, default=0.0)
                    k = fitted * max_abs(c.transform.scale, 1.0)
                    if k > SOFT and k > soft.get(a2.id, (0.0,))[0]:
                        soft[a2.id] = (k, fitted, a2, c)
                if a2 and a2.width and c.fit != "none" and c.size is None:
                    sc = c.transform.scale if isinstance(c.transform.scale, (int, float)) else 1
                    if c.fit == "contain" and t is main and abs(a2.width / a2.height - seq.width / seq.height) > 0.05 and not c.background and sc == 1:
                        add("info", f"{a2.name} leaves bars on the canvas", c.start, c.id, "fit='cover', or background={'type':'blur'}")
            if c.kind in ("video", "image") and c.asset and c.enabled and (c.device or c.view) and (a4 := doc.assets.get(c.asset)) and a4.width and isinstance(c.transform.scale, (int, float)):
                from ..ops.clips import picture_box
                from ..ops.registry import Ed

                k = picture_box(Ed(doc, seq), c)[2] / a4.width * (max_abs(c.view.zoom, 1.0) if c.view else 1.0)
                if k > 1.35:
                    add("warning", f"{a4.name} is shown {k:.1f}x its own size on its screen and will look soft", c.start, c.id, "a wider view (op readable without sharp), a smaller device, or a recording at twice the size")
    for k, fitted, a2, c in soft.values():
        done = "upscale" in a2.tags
        loud = not done and (k > 2.05 or fitted > SOFT)  # a closer framing for a moment is a choice; footage smaller than the canvas is a loss all the time
        add("warning" if loud else "info", f"{a2.name} is enlarged {k:.1f}x and will look soft", c.start, c.id, "already upscaled: a wider framing is the only sharper choice" if done else "use media_tool upscale, then op replace; for a person SeedVR2: help(\"enlarge\")")
    for a2, c in uneven.values():
        if said := _stutter(footage_rate(a2), fps):
            add("warning", f"{a2.name} has {footage_rate(a2):g} fps and the timeline {fps:g}: {said[0]}, so movement stutters", c.start, c.id, said[1])
    if main and not photo:
        cs = sorted(main.clips, key=lambda c: c.start)
        for a3, b3 in zip(cs, cs[1:]):
            if a3.asset and a3.asset == b3.asset and a3.kind == "video" and a3.transition_in is None and b3.transition_in is None:
                g = b3.src_in - tl.source_range(a3)[1]
                over = any(q.start < b3.start - 0.05 and q.end > b3.start + 0.05 and q.kind in ("video", "image") for t in vids if t is not main for q in t.clips)
                same = a3.transform.scale == b3.transform.scale
                if 0.04 < g < 20 and same and not over:
                    add("info", "Jump cut in the same shot", b3.start, b3.id, "cover with b-roll, auto_zoom, or a morph/flow transition")

    if platform and platform.removesuffix("_ad") in ("tiktok", "reels", "shorts") and seq.width >= seq.height:
        add("warning", f"{platform} is vertical, but this sequence is {seq.width}x{seq.height}", fix="check the 9:16 sequence (sequence=...), or op resize")
    if platform == "app_store":
        _app_preview(engine, doc, seq, add)
    # ---- text
    boxes: list[tuple[Any, float, tuple[float, float, float, float]]] = []
    safe = SAFE.get(platform or ("organic" if seq.height > seq.width and not photo else ""), None)
    samples: set[str | None] = set()
    from ..render.text import current_text, layout_text

    for t in vids:
        for c in t.clips:
            if c.chart and c.enabled and c.note == sample(json.dumps(c.chart.rows)):
                add("error", "This chart still shows the sample numbers of its template", c.start, c.id, 'op chart with clip and data={"Mon":12,"Tue":15}, or remove it')
            if c.kind != "text" or not c.text or not c.enabled:
                continue
            if c.note == sample(c.text.text) and (c.group is None or c.group not in samples):
                samples.add(c.group)
                add("error", f"This title still shows the sample words of its template: \"{c.text.text[:40]}\"", c.start, c.id, 'op set with text="your words", or remove the title and add it with text')
            words = len(c.text.text.split())
            if not photo and c.duration < max(0.7, words * 0.22):
                add("warning", f"{words} words on screen for only {c.duration:.1f}s", c.start, c.id, "hold longer or shorten the text")
            ctx = EvalCtx(t=c.duration / 2, dur=c.duration, T=c.start + c.duration / 2, fps=fps, w=seq.width, h=seq.height, clip=reader(seq))
            try:
                lay = layout_text(c.text, ctx, current_text(c.text, ctx))
            except Exception as e:
                add("error", f"Text cannot be laid out: {e}", c.start, c.id)
                continue
            if c.follow or c.parent:
                continue
            from ..core import anim

            tf = c.transform
            x, y = anim.num(tf.x, ctx, seq.width), anim.num(tf.y, ctx, seq.height)
            sx, sy = anim.vec2(tf.scale, ctx)
            ax, ay = anim.vec2(tf.anchor, ctx)
            l, tp = x - ax * lay.w * sx, y - ay * lay.h * sy
            r, b = l + lay.w * sx, tp + lay.h * sy
            boxes.append((c, c.start + c.duration * 0.5, (l / seq.width, tp / seq.height, r / seq.width, b / seq.height)))
            if l < -2 or tp < -2 or r > seq.width + 2 or b > seq.height + 2:
                add("error", f"Text runs off the canvas: \"{c.text.text[:40]}\"", c.start, c.id, "smaller size, max_width, or fit=true")
            elif safe and seq.height > seq.width:
                kx, ky = seq.width / 1080, seq.height / 1920
                by, where = safe.over(l / kx, tp / ky, r / kx, b / ky)
                if by > SLACK:
                    reads = current_text(c.text, EvalCtx(t=c.duration, dur=c.duration, T=c.end, fps=fps, w=seq.width, h=seq.height, clip=reader(seq))) if c.text.counter else c.text.text
                    add("info", f"Text reaches {where} ({_use(platform)}): \"{(reads or c.text.text)[:40]}\"", c.start, c.id, "view(guides=[...]) shows the area")
            if lay.size * sy < min(seq.width, seq.height) * 0.024:
                add("warning", f"Text is only {lay.size * sy:.0f}px tall: hard to read on a phone", c.start, c.id)
    for t in vids:
        for c in t.clips:
            if c.kind == "captions" and c.enabled:
                from ..library.captions import pages_for

                pages, _ = pages_for(doc, seq, c)
                if not pages:
                    add("error", "Caption clip shows nothing (no words under it)", c.start, c.id, "media_transcribe the clips")
                fast = [p for p in pages if sum(len(w.text) for w in p.words) / max(0.1, p.end - p.start) > 32]
                if len(fast) > max(2, len(pages) * 0.1):
                    add("info", f"{len(fast)} of {len(pages)} caption pages go by very fast", fast[0].start, c.id, "raise max_words")
                out_of = _caption_outside(engine, doc, seq, c, pages, safe) if deep and safe and pages and seq.height > seq.width else None
                if out_of:
                    add("info", f"Captions reach {out_of[1]} ({_use(platform)})", out_of[0], c.id, "overrides y, size or width; view(guides=[...]) shows the area")
            if c.kind == "html" and c.enabled and deep:
                for level, what, at in _page_problems(doc, c, seq):
                    add(level, what, c.start + at, c.id, "op edit_html")
                if HIDDEN in (said := page_errors(c, seq, doc)):
                    add("error", next(q for q in said.splitlines() if HIDDEN in q), c.start, c.id, "media_tool hide_private on that file, or take it out of the page")
    from ..ops.charts import review

    review(doc, seq, add)
    from ..interchange import languages
    from ..ops.registry import Ed
    from ..ops.slides import review as review_slides

    review_slides(Ed(doc, seq), add)

    languages.review(doc, seq, add)
    if deep and platform in (None, "reels") and (hit := _cover_cut(engine, doc, seq)):
        add("warning" if platform else "info", f"Cover text is outside the 3:4 tile of the Instagram profile grid, at the {hit[2]}: \"{hit[1]}\"", hit[0], fix="keep it in the middle three quarters of the height (view guides=['reel_cover']), or add a marker named 'cover' at a better frame")
    speech = tx.timeline_words(doc, seq)
    if speech:
        edges = [c.start for t in seq.tracks for c in t.clips if c.enabled and c.kind in ("video", "audio") and not c.audio.mute and not t.muted and c.asset and tx.path_for(doc, c.asset).exists()]
        for e in edges:
            w = next((w for w in speech if w.t0 + 0.06 < e < w.t1 - 0.06), None)
            if w:
                add("warning", f"Cut lands inside the word \"{w.text}\"", e, fix="op roll or trim by a few frames")

    if photo:
        facts: dict[str, Any] = {"size": f"{seq.width}x{seq.height}"}
        if deep:
            _over_faces(engine, doc, seq, vids, boxes, add)
        return _verdict(seq, issues, facts)
    if not photo:
        craft.run(doc, seq, end, add)
    if quick:
        return _verdict(seq, issues, {"duration": round(end, 2)})
    strip = None
    if deep:
        try:
            strip = pace.watch(engine, doc, seq)
        except (UserError, OSError) as e:  # a missing file or a broken page: everything that needs no picture is still checked
            deep = False
            add("error", f"The picture cannot be rendered: {e}")
    damage.run(engine, doc, seq, strip, add)
    # ---- sound
    facts = {"duration": round(end, 2), "size": f"{seq.width}x{seq.height}", "fps": fps}
    from ..audio.engine import AudioEngine, measure, voice_over_music
    from ..audio.source import SR

    mix = AudioEngine(doc).mix(seq, stems=True)
    m = measure(mix.master)
    facts["audio"] = {"lufs": m["lufs"], "true_peak_db": m["true_peak_db"], "range_lu": m["lra"]}
    if not np.any(mix.master):
        add("info", "There is no sound at all", fix="nothing to do: export preset app_preview adds the silent stereo track the App Store asks for" if platform == "app_store" else None)
    else:
        lv = np.sqrt((mix.master[: len(mix.master) // 2400 * 2400].reshape(-1, 2400, 2) ** 2).mean((1, 2)))
        quiet = lv < 10 ** (-55 / 20)
        i = 0
        while i < len(quiet):
            j = i
            while j < len(quiet) and quiet[j]:
                j += 1
            if (j - i) * 0.05 > 0.8:
                add("info" if i else "warning", f"Silence for {(j - i) * 0.05:.1f}s", i * 0.05, fix="music or room tone, or cut it")
            i = max(j, i + 1)
        if m["true_peak_db"] > -0.5:
            add("error", f"True peak {m['true_peak_db']} dB will clip after encoding", fix="set_sequence true_peak=-1")
        if seq.loudness is not None and abs(m["lufs"] - seq.loudness) > 1 and m["lufs"] > -60:
            add("warning", f"Loudness is {m['lufs']} LUFS, target {seq.loudness}")
        gap = voice_over_music(mix, [(w.t0, w.t1) for w in speech])
        if gap is not None:
            facts["audio"]["voice_over_music_db"] = gap
            if gap < 9:
                add("warning", f"Music is only {gap:.0f} dB under the voice", fix="op duck(track): its default keeps music 17 dB under")
            elif 22 < gap < 60:
                add("info", f"Music is {gap:.0f} dB under the voice, hardly audible; 14 to 20 is usual", fix="raise the music's gain_db; op duck(track) then keeps it 17 dB under the voice")
    if strip is not None:
        facts["pace"] = pace.measure(strip, seq, speech, mix.master, SR)
        if pace.judged(doc, seq, platform):
            pace.judge(strip, seq, facts["pace"], speech, add)
        smalltext.run(engine, doc, seq, strip, add)
    if deep:
        privacy.run(engine, doc, seq, strip, add)
    if strip is not None and seq.loops:
        from ..ops.loops import look

        facts["loop"] = look(engine.frames, doc, seq)
        if facts["loop"]["seam"] != "not visible":
            add("warning", f"The loop jumps from its last frame to its first (step {facts['loop']['jump']}, usual step {facts['loop']['usual_step']})", end, None, "op make_loop, or set_sequence(loops=false) if it does not have to repeat")
    if deep:
        _over_faces(engine, doc, seq, vids, boxes, add)
    # ---- picture
    if deep:
        n = int(min(90, max(8, end * 2)))
        ts = [end * (i + 0.5) / n for i in range(n)]
        g = strip.near(ts) if strip and strip.whole else np.stack([f[..., :3].astype(np.float32).mean(2) for f in engine.frames(doc, seq.id, ts, 240)])
        mean = g.mean((1, 2))
        for i, v in enumerate(mean):
            if v < 6 and g[i].max() < 28:
                add("warning" if 0.6 < ts[i] < end - 1.2 else "info", "Black frame", ts[i])
        d = np.abs(np.diff(g, axis=0)).mean((1, 2))
        still = 0
        for i, v in enumerate(d):
            still = still + 1 if v < 0.12 else 0
            if still * end / n >= 4 and (still + 1) * end / n < 4 + end / n + 1e-6:
                add("info", "Nothing moves for 4 seconds", max(0.0, ts[i + 1] - still * end / n), fix="slow zoom, cut away, or animate")
        first = strip.gray[0] if strip else g[0]
        if first.max() < 28:
            add("warning", "The first frame is black: that is what feeds show as the cover", 0.0)
        facts["mean_brightness_pct"] = round(float(mean.mean()) / 2.55, 1)
        cuts = len(main.clips) if main else 0
        facts["average_shot_seconds"] = round(end / max(1, cuts), 2)
    return _verdict(seq, issues, facts)


def _over_faces(engine: Any, doc: Project, seq: Sequence, vids: list[Any], boxes: list[tuple[Any, float, tuple[float, float, float, float]]], add: Any) -> None:
    """Look at the picture without any text."""
    if boxes:
        from .faces import find

        plain = {c.id for t in vids for c in t.clips if c.kind not in ("text", "captions", "shape")}
        every: set[str] | None = None
        for c, t, (l, tp, r, b) in boxes[:24]:
            img = engine.frames(doc, seq.id, [t], 720, plain)[0]
            for x0, y0, x1, y1 in find(img):
                ox, oy = min(r, x1) - max(l, x0), min(b, y1) - max(tp, y0)
                if ox > 0 and oy > 0 and ox * oy > 0.12 * (x1 - x0) * (y1 - y0) and (x1 - x0) > 0.05:
                    if every is None:  # what the text really hides: it may sit behind the person, or be see-through
                        every = {q.id for u in seq.tracks for q in u.clips}
                    full, less = (engine.frames(doc, seq.id, [t], 720, w)[0][..., :3].astype(np.int16) for w in (every, every - {c.id}))
                    # with a cut-out of the subject above it, text is behind them on purpose: only a failed cut-out is worth a warning
                    own = next(i for i, u in enumerate(seq.tracks) if any(q.id == c.id for q in u.clips))
                    behind = any(q.start <= t < q.end and any(k.type == "asset" for k in q.masks) for u in seq.tracks[own + 1 :] for q in u.clips)
                    if face_hidden(full, less, (x0, y0, x1, y1)) < (0.3 if behind else 0.06):
                        continue
                    add("warning", f"Text covers a face: \"{c.text.text[:40]}\"", t, c.id, f"face is at x {x0:.0%}-{x1:.0%}, y {y0:.0%}-{y1:.0%}; move the text or use op behind_subject")
                    break


def _verdict(seq: Sequence, issues: list[dict[str, Any]], facts: dict[str, Any]) -> dict[str, Any]:
    order = {"error": 0, "warning": 1, "info": 2}
    issues.sort(key=lambda q: order[q["level"]])
    seen: dict[str, int] = {}
    out = []
    for q in issues:
        k = q["what"]
        seen[k] = seen.get(k, 0) + 1
        if seen[k] <= 3:
            out.append(q)
    more = {k: v - 3 for k, v in seen.items() if v > 3}
    return {"verdict": "fix errors first" if any(q["level"] == "error" for q in out) else "ok to export" if not any(q["level"] == "warning" for q in out) else "usable, see warnings", "sequence": seq.id, "issues": out, **({"more_of_the_same": more} if more else {}), "facts": facts}
