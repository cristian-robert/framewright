"""Craft rules that can be measured: things arrive on their word, people keep their size, no trick twice in a row, one calm moment."""

from __future__ import annotations

from collections.abc import Callable
from itertools import pairwise

from ..core import spoken
from ..core import timeline as tl
from ..core import transcript as tx
from ..core.anim import ease_fn
from ..core.errors import UserError
from ..core.model import AnimPreset, Clip, Project, Sequence, Track
from ..library.animations import MOVES, TEXT
from ..ops.clips import picture_box
from ..ops.registry import Ed

Add = Callable[..., None]
KEEP, STEP = 1.085, 1.6  # a person's size stays within the first, or changes by the second
PLAIN = ("crossfade", "dip", "film_dissolve", "morph_cut")


def settled(a: AnimPreset) -> float:
    """Seconds until an entrance looks finished: 95 % of the way. Soft landings take long after that, and nobody sees it."""
    if a.type == "none" or a.duration <= 0:
        return 0.0
    preset = {**MOVES, **TEXT}.get(a.type, {})
    if a.unit != "all" or preset.get("unit", "all") != "all":
        return a.delay + a.duration * 0.92
    f = ease_fn(a.ease or preset.get("ease", "out_cubic"))
    p = next((i / 50 for i in range(51) if all(abs(f(j / 50) - 1) <= 0.05 for j in range(i, 51))), 1.0)
    return a.delay + a.duration * p


def _on_words(seq: Sequence, add: Add) -> None:
    """An element that belongs to a spoken word has arrived when the word is said."""
    seen: set[str] = set()
    parts = [(c, c.ties["start"]) for t in seq.tracks if t.type == "video" and not t.hidden for c in t.clips if c.enabled and c.anim_in and "start" in c.ties and c.kind not in ("captions", "adjustment", "null")]
    parts.sort(key=lambda q: (q[0].kind != "text", -(len(q[0].text.text) if q[0].text else 0)))
    for c, tie in parts:
        r = spoken.parse(tie.at, seq.fps)
        if r.edge != "start" or r.off > 1.5 / seq.fps or (c.group and c.group in seen) or c.anim_in is None:
            continue  # put behind the word on purpose, or judged by its largest text already
        if c.group:
            seen.add(c.group)
        late = c.start + settled(c.anim_in) - (c.start - r.off)
        if late > 1.6 / seq.fps:
            what = f'"{c.text.text[:30]}"' if c.text and c.text.text else c.name or c.kind
            to = f"@{r.text}{f'#{r.nth}' if r.nth else ''} {r.off - late:+.2f}"
            add("warning" if late > 0.4 else "info", f"{what} arrives {late:.2f}s after its word \"{r.text}\" is said; it should stand there on the word, never after it", c.start, c.id, f'start the title or clip at "{to}"')


def _sizes(doc: Project, seq: Sequence, main: Track, add: Add) -> None:
    """A person comes closer in a slow push or in a clear step. What lies between looks as if somebody bumped into the camera."""
    ed = Ed(doc, seq)
    faces = {q for d in doc.tracks_data.values() if d.get("kind") == "face" for q in (d.get("asset"), *d.get("copies", []))}

    def wide(c: Clip, t: float) -> float:
        try:
            return picture_box(ed, c, t)[2]
        except UserError:  # sizes that follow other clips cannot be read here
            return 0.0

    def talks(c: Clip) -> bool:
        return c.kind == "video" and c.enabled and not (c.device or c.view or c.border) and not any(v != 0 for v in (c.crop.left, c.crop.top, c.crop.right, c.crop.bottom)) and (c.asset in faces or (not c.audio.mute and tx.path_for(doc, c.asset or "").exists()))

    cs = sorted(main.clips, key=lambda c: c.start)
    jumps, pushes = [], []
    for c in (q for q in cs if talks(q)):
        ws = [wide(c, c.duration * i / 8) for i in range(9)]
        if min(ws) > 0 and KEEP + 0.01 < max(ws) / min(ws) < STEP:
            pushes.append((c, max(ws) / min(ws)))
    for a, b in pairwise(cs):
        if not (talks(a) and talks(b)) or not ed.same_as(a.asset or "", b.asset or "") or b.transition_in or abs(b.start - a.end) > 1.5 / seq.fps:
            continue
        w0, w1 = wide(a, a.duration), wide(b, 0.0)
        if not w0 or not w1:
            continue
        step = max(w0, w1) / min(w0, w1)
        if KEEP < step < STEP:
            jumps.append((b, step))
    how = "keep the size, or make the step 1.6 times or more where the footage is sharp enough (op frame_face); a slow push of 3 to 8 % keeps a shot alive"
    if jumps:
        add("info", f"The person changes size {jumps[0][1]:.2f} times at a cut{f', and at {len(jumps) - 1} more' if len(jumps) > 1 else ''}: between 1.08 and 1.6 times that reads as a mistake", jumps[0][0].start, jumps[0][0].id, how)
    if pushes:
        add("info", f"The person grows {pushes[0][1]:.2f} times within one shot{f', and in {len(pushes) - 1} more' if len(pushes) > 1 else ''}; a push of 3 to 8 % is felt, more is noticed", pushes[0][0].start, pushes[0][0].id, how)


def _twice(main: Track, add: Add) -> None:
    """The same trick at two cuts in a row."""
    cs = [c for c in sorted(main.clips, key=lambda c: c.start)[1:]]
    run: list[Clip] = []
    worst: list[Clip] = []
    for c in cs:
        k = c.transition_in.type if c.transition_in else None
        run = [*run, c] if k and run and run[-1].transition_in and run[-1].transition_in.type == k else [c] if k and k not in PLAIN else []
        worst = max(worst, run, key=len)
    if len(worst) > 1 and worst[0].transition_in:
        add("info", f"{worst[0].transition_in.type} comes {len(worst)} times in a row: a trick that repeats is a template", worst[1].start, worst[1].id, "a plain cut in between, or another move of the same family")


def _calm(doc: Project, seq: Sequence, main: Track, end: float, add: Add) -> None:
    """A talking video needs one or two seconds in which only the person is there."""
    if end < 12 or end > 90 or not tx.timeline_words(doc, seq):
        return
    busy = [(c.start, c.end) for t in seq.tracks if t.type == "video" and t is not main and not t.hidden for c in t.clips if c.enabled and c.kind not in ("captions", "adjustment", "null", "generator", "gradient") and not (c.kind == "solid" and c.duration > 0.8 * end) and not any(k.type == "asset" for k in c.masks)]
    talk = [c for c in main.clips if c.kind == "video" and not c.audio.mute and tx.path_for(doc, c.asset or "").exists()]
    if len(busy) < 3 or not talk or sum(c.duration for c in talk) < 0.5 * end:
        return
    best = 0.0
    for c in talk:
        edges = [c.start, *sorted(x for a, b in busy for x in (a, b) if c.start < x < c.end), c.end]
        for a, b in pairwise(edges):
            if not any(x < b - 1e-6 and y > a + 1e-6 for x, y in busy):
                best = max(best, b - a)
    if best < 1.0:
        add("info", f"There is no calm moment: the person is never alone for longer than {best:.1f}s", None, None, "take the graphics away for 1 to 2 seconds, best where the honest line or the offer is said")


def run(doc: Project, seq: Sequence, end: float, add: Add) -> None:
    _on_words(seq, add)
    main = tl.main_track(seq)
    if main and main.type == "video":
        _sizes(doc, seq, main, add)
        _twice(main, add)
        _calm(doc, seq, main, end, add)
