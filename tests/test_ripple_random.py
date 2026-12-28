"""Random edits: whatever is trimmed, cut, retimed or removed, clips keep their order, nothing overlaps, only the main track moves others, what
hangs on a clip keeps it, and edits tied to words don't jump."""

import random
from itertools import count
from types import SimpleNamespace

import pytest

from framewright.core import hosts, model, spoken
from framewright.core import timeline as tl
from framewright.core import transcript as tx
from framewright.core.errors import UserError
from framewright.core.model import Asset, Clip, Project, Sequence, Track
from framewright.core.retime import source_time
from framewright.ops.registry import Ed, run_op
from framewright.ops.words import catch_up, whereabouts

FPS = 30
AT = ("delete_range", "insert_gap", "split", "add")  # these name a time, not a clip


@pytest.fixture(autouse=True)
def ids(monkeypatch):
    """Counted ids: of so many random ones two would be the same now and then, and a failure could not be repeated."""
    n = count(1)
    monkeypatch.setattr(model, "secrets", SimpleNamespace(token_hex=lambda _: f"{next(n):06x}"))


def build(r: random.Random) -> Project:
    doc = Project(id="p", name="p", active="s", sequences={"s": Sequence(id="s", width=1080, height=1920, fps=FPS)})
    doc.assets["a_v"] = Asset(id="a_v", kind="video", path="/v.mov", name="v", duration=60, width=1920, height=1080, fps=30, has_audio=True)
    doc.assets["a_s"] = Asset(id="a_s", kind="audio", path="/s.wav", name="s", duration=60, has_audio=True, tags=["voice"])
    doc.assets["a_m"] = Asset(id="a_m", kind="audio", path="/m.wav", name="m", duration=60, has_audio=True)
    f = lambda n: round(n / FPS, 6)  # noqa: E731

    def row(kind: str, asset: str | None, gaps: bool, n: int) -> list[Clip]:
        out, t = [], 0
        for _ in range(n):
            t += r.choice([0, 0, r.randint(1, 60)]) if gaps else 0
            d = r.randint(4, 150)
            more = {"text": {"text": "x"}} if kind == "text" else {}
            out.append(Clip(kind=kind, asset=asset, start=f(t), duration=f(d), src_in=f(r.randint(60, 300)) if asset else 0.0, **more))
            t += d
        return out

    seq = doc.sequences["s"]
    seq.tracks = [
        Track(id="v1", type="video", name="Main", clips=row("video", "a_v", False, r.randint(2, 6))), Track(id="v2", type="video", name="Over", clips=row("text", None, True, r.randint(1, 6))),
        Track(id="a1", type="audio", name="Voice", bus="dialogue", clips=row("audio", "a_s", True, r.randint(1, 6))), Track(id="a2", type="audio", name="Music", bus="music", clips=[Clip(kind="audio", asset="a_m", start=0, duration=f(r.randint(60, 600)))]),
    ]  # fmt: skip
    return doc


def furnish(doc: Project, r: random.Random) -> None:
    """One or several backdrops below the shots, marks on what the shots show, and edges tied to words."""
    seq = doc.seq()
    f = lambda n: round(n / FPS, 6)  # noqa: E731
    shots, end = seq.tracks[0].clips, round(seq.tracks[0].clips[-1].end * FPS)
    if n := r.choice([0, 1, 1, 2, 3]):
        cuts = sorted({0, *(r.randint(1, end - 1) for _ in range(n - 1)), end})
        seq.tracks.insert(0, Track(id="v0", name="Back", clips=[Clip(kind="gradient", gradient={"colors": ["#000", "#fff"]}, start=f(a), duration=f(b - a)) for a, b in zip(cuts, cuts[1:])]))  # type: ignore[arg-type]
    drawn, t = Track(id="v3", name="Marks"), 0
    for c in shots:
        for _ in range(r.randint(0, 2)):
            a = max(t, r.randint(round(c.start * FPS), round(c.end * FPS)))
            b = min(round(c.end * FPS), a + r.randint(3, 30))
            if b > a:
                drawn.clips.append(Clip(kind="shape", start=f(a), duration=f(b - a), follow={"clip": c.id, "point": [0.5, 0.5], "inside": True}))
                t = b
    seq.tracks.insert(len([q for q in seq.tracks if q.type == "video"]), drawn)
    words = spoken.heard(doc, seq)
    for c, edge in [(c, "start") for t in seq.tracks for c in t.clips if c.kind == "text"] + [(c, "end") for c in shots]:
        if words and r.random() < 0.5:
            at = c.start if edge == "start" else c.end
            w = min(words, key=lambda w: abs(w.t0 - at))
            if abs(w.t0 - at) < 2:
                alike = [q for q in words if q.text == w.text]
                nth = next(n for n, q in enumerate(alike, 1) if q is w)
                c.ties[edge] = spoken.tie_of(spoken.find(words, f"@{w.text}#{nth}" if len(alike) > 1 else f"@{w.text}", FPS), round(at - w.t0, 6))


def edit(r: random.Random, c: Clip, more: bool = False) -> dict:
    d = c.duration
    mid = round(c.start + d * r.uniform(0.2, 0.8), 3)
    new = {"op": "add", "asset": "a_v", "src_in": 30, "duration": round(r.uniform(0.3, 2), 3), "at": mid, "track": "v1"}
    return r.choice([
        {"op": "trim", "duration": round(d * r.uniform(0.2, 1.8), 3)}, {"op": "trim", "start": round(c.start + d * r.uniform(-0.3, 0.7), 3)} if c.start > 1 else {"op": "trim", "end": round(c.end - d * 0.3, 3)},
        {"op": "trim", "start": round(c.start + d * 0.2, 3), "end": round(c.end - d * 0.2, 3)}, {"op": "remove", "ripple": True}, {"op": "remove"},
        *([{"op": "speed", "speed": r.uniform(0.5, 3)}] if c.kind in ("video", "audio") else []), {"op": "delete_range", "start": round(c.start + d * 0.2, 3), "end": round(c.end + 0.4, 3)}, {"op": "insert_gap", "at": round(c.start + d / 2, 3), "duration": 0.7},
        *([{"op": "split", "at": mid}, {"op": "split", "at": mid, "all_tracks": True}, {**new, "mode": "insert"}, {**new, "mode": "overwrite"}, *([{"op": "freeze_frame", "at": mid, "duration": 0.5}] if c.kind == "video" else [])] if more else []),
    ])  # fmt: skip


def tidy(doc: Project, seq: Sequence, tr: Track, op: dict, lead: str, before: dict, what: tuple) -> None:
    """What holds after every edit."""
    assert not tl.validate(doc), what
    for t in seq.tracks:
        assert all(q.start >= 0 and q.duration > 0 and abs(q.start * FPS - round(q.start * FPS)) < 1e-3 and abs(q.duration * FPS - round(q.duration * FPS)) < 1e-3 for q in t.clips), what
        was, now = [q[0] for q in before.get(t.id, [])], [q.id for q in sorted(t.clips, key=lambda q: q.start)]
        both = [x for x in was if x in now]
        assert both == [x for x in now if x in both], what  # the order is what it was
        if tr.id != lead and t is not tr and op["op"] in ("trim", "speed", "remove"):
            assert before[t.id] == [(q.id, q.start, q.duration) for q in t.clips], what  # only the main track moves others


def places(seq: Sequence) -> dict[str, list[tuple[float, float]]]:
    return {t.id: [(q.start, q.duration) for q in t.clips] for t in seq.tracks}


@pytest.mark.parametrize("seed", range(8))
def test_random_edits(seed):
    done = 0
    for i in range(250):
        r = random.Random(seed * 1000 + i)
        doc = build(r)
        seq = doc.seq()
        ed = Ed(doc, seq)
        for _ in range(r.randint(1, 4)):
            tr = r.choice([t for t in seq.tracks if t.clips] or [None])
            if tr is None:
                break
            c = r.choice(tr.clips)
            op, lead = edit(r, c), tl.main_track(seq).id
            before = {t.id: [(q.id, q.start, q.duration) for q in t.clips] for t in seq.tracks}
            keep = doc.model_copy(deep=True)
            said = len(ed.warnings)
            try:
                run_op(ed, op if op["op"] in AT else {**op, "clip": c.id})
            except UserError:
                doc, seq = keep, keep.seq()
                ed = Ed(doc, seq)
                continue
            done += 1
            what = (seed, i, op, tr.id, before, {t.id: [(q.id, q.start, q.duration) for q in t.clips] for t in seq.tracks})
            tidy(doc, seq, tr, op, lead, before, what)
            if lead == "v1" and tr.id == lead and op["op"] in ("trim", "speed", "remove", "insert_gap"):
                now_d = {q.id: q.duration for t in seq.tracks if t.id == "a1" for q in t.clips}
                for x, _, d in before["a1"]:  # a voice is whole, or it went with its time and that was said
                    assert now_d.get(x) == d or (x not in now_d and len(ed.warnings) > said), what
    assert done > 250


@pytest.mark.parametrize("seed", [0, 1, 2, 3, 103, 118, 121, 131, 142, 207])  # the large ones each found a mistake once
def test_random_edits_with_everything(seed):
    """Backdrops, marks on shots, ties, splits, inserts and freezes together. A tie must change nothing while its word stays."""
    done = ties = marks = 0
    for i in range(80):
        r = random.Random(77_000 + seed * 1000 + i)
        doc = build(r)
        tx.save(doc, "a_s", {"lang": "en", "words": [{"t0": n * 0.5 + 0.1, "t1": n * 0.5 + 0.4, "text": f"w{n}"} for n in range(118)]})
        furnish(doc, r)
        for _ in range(r.randint(1, 4)):
            seq = doc.seq()
            tr = r.choice([t for t in seq.tracks if t.clips] or [None])
            if tr is None:
                break
            c = r.choice(tr.clips)
            op, lead = edit(r, c, True), tl.main_track(seq).id
            if lead not in ("v1", "a1", "v2"):  # the shots are gone, and a colour leads
                break
            before = {t.id: [(q.id, q.start, q.duration) for q in t.clips] for t in seq.tracks}
            over = {q.id for t in seq.tracks for q in t.clips for ref in hosts.refs(q).values() if hosts.on_screen(seq.find(ref)[1], q.start)}
            spec = op if op["op"] in AT else {**op, "clip": c.id}
            keep, bare = doc.model_copy(deep=True), doc.model_copy(deep=True)
            for t in bare.seq().tracks:
                for q in t.clips:
                    spoken.loosen(q)
            tied = whereabouts(doc)
            heard = [(w.text, w.t0) for w in spoken.heard(doc, seq)]
            ed = Ed(doc, seq)
            try:
                run_op(ed, spec)
            except UserError:
                doc = keep
                continue
            done += 1
            what = (seed, i, spec, tr.id, before, {t.id: [(q.id, q.start, q.duration) for q in t.clips] for t in seq.tracks})
            tidy(doc, seq, tr, op, lead, before, what)
            assert not hosts.missing(seq), what
            for q in (q for t in seq.tracks for q in t.clips if hosts.marks(q)):  # a mark is still over the clip it marks
                host = seq.find(hosts.refs(q)["follow"])[1]
                if q.id in over and tr.id in (lead, "a1", "a2"):
                    marks += 1
                    assert hosts.on_screen(host, q.start), (*what, q.id, q.start, (host.id, host.start, host.end))
            followed, _ = catch_up(doc, tied)
            assert not tl.validate(doc), what
            if [(w.text, w.t0) for w in spoken.heard(doc, seq)] == heard and tied:
                ties += 1
                run_op(Ed(bare, bare.seq()), spec)
                assert not followed and places(seq) == places(bare.seq()), (*what, followed, places(bare.seq()))
    assert done > 80 and marks > 40 and ties > 20


CARDS = [
    {"kind": "chart", "chart": {"type": "bar", "columns": ["a", "b"], "rows": [["x", 1], ["y", 2]]}}, {"kind": "slide", "slide": {"items": ["one", "two"], "reveal": [0.2, 1.1]}},
    {"kind": "compare", "compare": {"before": {"asset": "a_v"}, "after": {"asset": "a_v", "src_in": 9}}},
]  # fmt: skip


def stage(r: random.Random) -> Project:
    """A recording with its camera, charts, slides and comparisons in one row; marks and labels on them, and titles that only lie there."""
    doc = build(r)
    seq = doc.seq()
    f = lambda n: round(n / FPS, 6)  # noqa: E731
    doc.assets |= {k: Asset(id=k, kind="video", path=f"/{k}.mov", name=k, duration=60, width=1920, height=1080, fps=30) for k in ("a_r", "a_c")}
    late, t = r.choice([0.0, 0.0, 0.4]), 0
    row, cams, drawn = [], Track(id="cam", name="Camera"), Track(id="v3", name="Marks")
    for n in range(r.randint(2, 6)):
        d = r.randint(12, 150)
        if n == 0 or r.random() < 0.5:
            c = Clip(kind="video", asset="a_r", src_in=f(300 * n), start=f(t), duration=f(d), group=r.choice([None, f"g{n}"]))
            cams.clips.append(Clip(kind="video", asset="a_c", src_in=c.src_in + late, start=c.start, duration=c.duration, group=c.group, beside=c.id))
        else:
            c = Clip(start=f(t), duration=f(d), **r.choice(CARDS))
        row.append(c)
        a = 0
        for _ in range(r.randint(0, 2)):
            a += r.randint(0, d // 2)
            long = min(d - a, r.randint(3, 20))
            if long > 0:
                hangs = {"follow": {"clip": c.id, "point": [0.5, 0.5]}} if r.random() < 0.7 else {"shot": c.id}
                drawn.clips.append(Clip(kind="shape", start=f(t + a), duration=f(long), **hangs))
            a += long
        t += d
    seq.tracks = [Track(id="v1", name="Main", clips=row), *seq.tracks[1:2], cams, drawn, *seq.tracks[2:]]
    if r.random() < 0.4:
        seq.tracks.insert(0, Track(id="v0", name="Back", clips=[Clip(kind="gradient", gradient={"colors": ["#000", "#fff"]}, start=0, duration=f(t))]))  # type: ignore[arg-type]
    return doc


def travel(r: random.Random, seq: Sequence, c: Clip) -> dict:
    row = [q.id for q in seq.tracks[1 if seq.tracks[0].id == "v0" else 0].clips]
    far = round(r.uniform(-2, 6), 2)
    return r.choice([
        {"op": "move", "clip": c.id, "by": far}, {"op": "move", "clip": c.id, "by": far, "track": r.choice(["v2", "v3", "v9"])}, {"op": "move", "clip": c.id, "at": round(r.uniform(0, 12), 2), "mode": r.choice(["insert", "overwrite"])},
        {"op": "set", "clip": c.id, "start": round(c.start + 4, 2)}, {"op": "reorder", "order": r.sample(row, len(row))} if row else {"op": "close_gaps"}, {"op": "slip", "clip": c.id, "by": round(r.uniform(-1, 1), 2)}, {"op": "slide", "clip": c.id, "by": round(r.uniform(-1, 1), 2)},
        {"op": "close_gaps"}, {"op": "duplicate", "clip": c.id, "at": round(seq.end() + 1, 2)}, {"op": "reverse", "clip": c.id},
    ])  # fmt: skip


def frames(seq: Sequence, q: Clip) -> bool:
    """A mark as long as its clip has no moment of its own."""
    hit = seq.find(next(iter(hosts.refs(q).values())))
    return hit is not None and q.duration > hit[1].duration - 2 / FPS


def moment(seq: Sequence, q: Clip) -> tuple[str, float] | None:
    """What of its host a mark points at: (what the host shows, which second of it)."""
    hit = seq.find(next((x for how, x in hosts.refs(q).items() if how != "beside"), ""))
    if not hit or not hosts.on_screen(hit[1], q.start):
        return None
    c = hit[1]
    if c.kind in ("video", "compare"):  # of one that runs backwards, the end of the mark is the earlier moment
        return c.asset or "", source_time(c, (q.end if c.retime.reverse else q.start) - c.start, None, 0.0)
    return "", q.start - c.start + (c.drawn.gone if c.drawn else 0.0)


@pytest.mark.parametrize("seed", range(8))
def test_random_travel(seed):
    """Clips are moved, put in a new order, slipped and cut in turn: marks stay on their moment, the camera in step, and the rest where it was."""
    done = marks = steps = 0
    for i in range(100):
        r = random.Random(33_000 + seed * 1000 + i)
        doc = stage(r)
        for _ in range(r.randint(1, 5)):
            seq = doc.seq()
            tr = r.choice([t for t in seq.tracks if any(not q.beside for q in t.clips)] or [None])
            if tr is None:
                break
            c = r.choice([q for q in tr.clips if not q.beside])
            goes = r.random() < 0.6
            op = travel(r, seq, c) if goes else edit(r, c, True)
            spec = op if goes or op["op"] in AT else {**op, "clip": c.id}
            keep = doc.model_copy(deep=True)
            points = {q.id: moment(seq, q) for t in seq.tracks for q in t.clips if hosts.refs(q) and not q.beside and q.id != c.id and not frames(seq, q)}
            loose = {q.id: q.start for t in seq.tracks for q in t.clips if t.id == "v2" and tr is not t and not hosts.refs(q)}
            ed = Ed(doc, seq)
            try:
                run_op(ed, spec)
            except UserError:
                doc = keep
                continue
            done += 1
            what = (seed, i, spec, tr.id, places(keep.seq()), places(seq), ed.warnings)
            assert not tl.validate(doc) and not hosts.missing(seq), (tl.validate(doc), *what)
            assert all(q.start >= 0 and q.duration > 0 for t in seq.tracks for q in t.clips), what
            here = {q.id: (t, q) for t in seq.tracks for q in t.clips}
            rows = {t.id: n for n, t in enumerate(seq.tracks)}
            for t, q in here.values():
                if q.beside:
                    host = here[q.beside][1]
                    steps += 1
                    assert abs(q.start - host.start) < 1e-4 and abs(q.duration - host.duration) < 1e-4 and rows[t.id] > rows[here[host.id][0].id], (*what, q.id)
                    diff = {round(source_time(q, x * q.duration, None, 0.0) - source_time(host, x * q.duration, None, 0.0), 2) for x in (0, 0.3, 0.8)}
                    assert max(diff) - min(diff) <= 0.02 and min(abs(x - d) for x in diff for d in (0, 0.4)) <= 0.021, (*what, q.id, diff)
                elif points.get(q.id) and not ((op.get("ripple") or op.get("mode") == "insert") and t.id == tr.id) and (hosts.marks(q) or op["op"] in ("move", "set", "reorder", "close_gaps") and op.get("mode") != "overwrite"):
                    now = moment(seq, q) or ("off its clip", -1.0)
                    was = points[q.id]
                    marks += 1
                    head = keep.seq().find(q.id)[1].duration - q.duration > 1e-3  # a mark whose first moment was cut away begins with the next
                    begins = not was[0] and (op["op"] in ("trim", "delete_range", "add", "slide") or op.get("mode") == "overwrite") or op["op"] == "speed" and here[hosts.refs(q)["follow"]][1].retime.reverse  # a card that lost its first seconds begins anew, and a mark on it stays over the same picture
                    assert head or begins or c.id == q.id or now[0] == was[0] and abs(now[1] - was[1]) < 0.11, (*what, q.id, was, now)
            if goes and spec.get("mode", "error") == "error":
                assert all(here[k][1].start == at for k, at in loose.items()), what
    assert done > 150 and marks > 150 and steps > 200, (done, marks, steps)
