"""One design in another shape. Pictures and words that stood side by side go below each other and the other way round;
what belongs together stays together, words are wrapped again, and nothing leaves the canvas."""

from __future__ import annotations

from dataclasses import dataclass, field

from ..core import anim
from ..core.anim import EvalCtx
from ..core.errors import UserError
from ..core.model import Clip, Project, Sequence
from ..render.text import current_text, layout_text

Box = tuple[float, float, float, float]


@dataclass
class Item:
    clip: Clip
    box: Box

    @property
    def text(self) -> bool:
        return self.clip.kind == "text"


@dataclass
class Group:
    """Things that lie on each other: a button and its label, a badge on a picture."""

    items: list[Item]
    band: str = ""  # a picture from edge to edge: "wide" or "tall"

    @property
    def box(self) -> Box:
        bs = [i.box for i in self.items]
        return min(b[0] for b in bs), min(b[1] for b in bs), max(b[2] for b in bs), max(b[3] for b in bs)

    @property
    def words(self) -> bool:
        """Only text, no picture."""
        return any(i.text for i in self.items) and not any(i.clip.kind in ("image", "video", "svg", "html", "sequence") for i in self.items)


@dataclass
class Scene:
    groups: list[Group] = field(default_factory=list)
    fixed: list[Clip] = field(default_factory=list)  # animated places, which are left where the resize put them


def _static(c: Clip) -> bool:
    tf = c.transform
    return not any(isinstance(v, dict) for v in (tf.x, tf.y, tf.scale, tf.rotation, c.size)) and not c.follow and not c.parent and tf.corners is None


def box_of(doc: Project, seq: Sequence, c: Clip, t: float) -> Box | None:
    """Where a clip stands on the canvas, turned or not. None for kinds that fill it."""
    ctx = EvalCtx(t=t - c.start, dur=c.duration, T=t, fps=seq.fps, w=seq.width, h=seq.height)
    tf = c.transform
    x, y = anim.num(tf.x, ctx, seq.width), anim.num(tf.y, ctx, seq.height)
    sx, sy = anim.vec2(tf.scale, ctx)
    ax, ay = anim.vec2(tf.anchor, ctx)
    if c.kind == "text" and c.text:
        lay = layout_text(c.text, ctx, current_text(c.text, ctx))
        w, h = lay.w * sx, lay.h * sy
    elif c.kind == "shape" and c.shape:
        w, h = anim.num(c.shape.w, ctx) * sx, anim.num(c.shape.h, ctx) * sy
    elif c.kind in ("image", "video", "svg", "html", "sequence"):
        from ..ops.devices import outline
        from ..ops.registry import Ed

        try:
            bx, by, bw, bh = outline(Ed(doc, seq), c)
        except (UserError, TypeError, ValueError):
            return None
        return bx, by, bx + bw, by + bh
    else:
        return None
    return x - ax * w, y - ay * h, x + (1 - ax) * w, y + (1 - ay) * h


def scene(doc: Project, seq: Sequence, t: float) -> Scene:
    """What stands on the canvas at t, without what fills it."""
    out = Scene()
    found: list[Item] = []
    W, H = seq.width, seq.height
    for tr in seq.tracks:
        if tr.type != "video" or tr.hidden:
            continue
        for c in tr.clips:
            if not c.enabled or not c.start <= t < c.end + 1e-6:
                continue
            b = box_of(doc, seq, c, t)
            if b is None or b[2] - b[0] >= 0.9 * W and b[3] - b[1] >= 0.9 * H:
                continue
            if _static(c):
                found.append(Item(c, b))
            else:
                out.fixed.append(c)
    for i in found:
        same = [g for g in out.groups if any(_on(i, q) for q in g.items)]
        new = Group([i, *[q for g in same for q in g.items]])
        out.groups = [g for g in out.groups if g not in same] + [new]
    for g in out.groups:
        if len(g.items) == 1 and g.items[0].clip.kind in ("image", "video"):
            x0, y0, x1, y1 = g.box
            g.band = "wide" if x1 - x0 >= 0.97 * W else "tall" if y1 - y0 >= 0.97 * H else ""
    return out


def _on(a: Item, b: Item) -> bool:
    """Do they lie on each other, or belong to one group of clips?"""
    if a.clip.group and a.clip.group == b.clip.group:
        return True
    w, h = min(a.box[2], b.box[2]) - max(a.box[0], b.box[0]), min(a.box[3], b.box[3]) - max(a.box[1], b.box[1])
    if w <= 0 or h <= 0:
        return False
    small = min((i.box[2] - i.box[0]) * (i.box[3] - i.box[1]) for i in (a, b))
    return w * h > (0.35 if a.text and b.text else 0.18) * max(1.0, small)


def _put(seq: Sequence, i: Item, f: float, dx: float, dy: float, about: tuple[float, float]) -> None:
    """Scale a clip by f about a point and move it."""
    c = i.clip
    ctx = EvalCtx(w=seq.width, h=seq.height)
    x, y = anim.num(c.transform.x, ctx, seq.width), anim.num(c.transform.y, ctx, seq.height)
    c.transform.x, c.transform.y = round(about[0] + (x - about[0]) * f + dx, 2), round(about[1] + (y - about[1]) * f + dy, 2)
    if abs(f - 1) > 1e-4:
        if c.size is not None and c.kind != "text":
            c.size = [None if q is None else round(q * f, 2) for q in c.size] if isinstance(c.size, list) else round(c.size * f, 2)
            if isinstance(c.radius, (int, float)):
                c.radius = round(c.radius * f, 2)
        else:
            c.transform.scale = [round(q * f, 4) for q in c.transform.scale] if isinstance(c.transform.scale, list) else round(c.transform.scale * f, 4)


class _Sheet:
    def __init__(self, doc: Project, seq: Sequence, t: float):
        self.doc, self.seq, self.t = doc, seq, t
        self.said: list[str] = []

    def fresh(self, g: Group) -> None:
        for i in g.items:
            i.box = box_of(self.doc, self.seq, i.clip, self.t) or i.box

    def scale(self, g: Group, f: float) -> None:
        x0, y0, x1, y1 = g.box
        for i in g.items:
            _put(self.seq, i, f, 0, 0, ((x0 + x1) / 2, (y0 + y1) / 2))
        self.fresh(g)

    def move(self, g: Group, dx: float, dy: float) -> None:
        for i in g.items:
            _put(self.seq, i, 1, dx, dy, (0, 0))
        self.fresh(g)

    def narrow(self, g: Group, width: float) -> None:
        """Bring a group to a width: a single text is wrapped, everything else becomes smaller."""
        x0, _, x1, _ = g.box
        if x1 - x0 <= width + 1:
            return
        c = g.items[0].clip
        if len(g.items) == 1 and c.kind == "text" and c.text and isinstance(c.transform.scale, (int, float)) and " " in c.text.text.strip():
            c.text.max_width, c.text.fit = round(width / c.transform.scale, 1), False
            self.fresh(g)
            self.said.append(f'"{c.text.text[:24]}" wrapped')
            x0, _, x1, _ = g.box
        if x1 - x0 > width + 1:  # one long word, or a group
            self.scale(g, width / (x1 - x0))

    def stack(self, gs: list[Group], area: Box, gaps: list[float], align: str) -> None:
        """Words below each other in an area, as large as they fit, in the middle of its height."""
        x0, y0, x1, y1 = area
        for g in gs:
            self.narrow(g, x1 - x0)
        for _ in range(5):  # more room than before may be used, but a headline stays a headline and does not fill everything
            need = sum(g.box[3] - g.box[1] for g in gs) + sum(gaps)
            if need > 0.62 * (y1 - y0) or max(g.box[2] - g.box[0] for g in gs) > 0.93 * (x1 - x0) and all(len(g.items) > 1 or " " not in (g.items[0].clip.text.text if g.items[0].clip.text else "") for g in gs):
                break
            gaps = [q * 1.08 for q in gaps]
            for g in gs:
                self.scale(g, 1.08)
                self.narrow(g, x1 - x0)
        for _ in range(12):
            need = sum(g.box[3] - g.box[1] for g in gs) + sum(gaps)
            if need <= y1 - y0:
                break
            f = max(0.8, min(0.95, ((y1 - y0) / need) ** 0.6))
            gaps = [q * f for q in gaps]
            for g in gs:
                c = g.items[0].clip
                if len(g.items) == 1 and c.kind == "text" and c.text and isinstance(c.text.max_width, (int, float)):
                    c.text.max_width = round(c.text.max_width / f, 1)  # smaller letters may use the whole line
                self.scale(g, f)
                self.narrow(g, x1 - x0)
            self.said.append("text made smaller")
        y = y0 + max(0.0, (y1 - y0 - sum(g.box[3] - g.box[1] for g in gs) - sum(gaps)) / 2)
        for g, gap in zip(gs, [*gaps, 0.0]):
            bx0, by0, bx1, by1 = g.box
            dx = x0 - bx0 if align == "left" else x1 - bx1 if align == "right" else (x0 + x1) / 2 - (bx0 + bx1) / 2
            self.move(g, dx, y - by0)
            y += by1 - by0 + gap

    def picture(self, g: Group, cell: Box) -> None:
        """A picture into its part of the canvas: from edge to edge if it was so before, else whole with air around it."""
        x0, y0, x1, y1 = cell
        if g.band:
            c = g.items[0].clip
            c.size, c.fit, c.transform.scale, c.transform.anchor = [round(x1 - x0, 1), round(y1 - y0, 1)], "cover", 1.0, [0.5, 0.5]
            c.transform.x, c.transform.y = round((x0 + x1) / 2, 1), round((y0 + y1) / 2, 1)
            self.fresh(g)
            return
        bx0, by0, bx1, by1 = g.box
        air = 0.07 * min(x1 - x0, y1 - y0)
        self.scale(g, min((x1 - x0 - 2 * air) / (bx1 - bx0), (y1 - y0 - 2 * air) / (by1 - by0)))
        bx0, by0, bx1, by1 = g.box
        self.move(g, (x0 + x1 - bx0 - bx1) / 2, (y0 + y1 - by0 - by1) / 2)


def relay(doc: Project, sid: str, w: int, h: int, new_id: str, t: float) -> list[str]:
    """Add a copy of a sequence in another shape to the project. Returns what a person should know about it."""
    from ..ops.registry import Ed
    from ..ops.structure import duplicate, resize

    src = doc.seq(sid)
    s, names = duplicate(src, new_id, src.name)
    doc.sequences[new_id] = s
    old = scene(doc, src, t)
    full = {c.id for tr in src.tracks for c in tr.clips if c.kind == "shape" and c.shape and not isinstance(c.shape.w, dict) and not isinstance(c.shape.h, dict) and _covers(doc, src, c, t)}
    resize(Ed(doc, s), w, h)
    for q in full:  # a plain ground stays one
        c = next(c for tr in s.tracks for c in tr.clips if c.id == names[q])
        assert c.shape
        c.shape.w, c.shape.h, c.transform.scale, c.transform.x, c.transform.y, c.transform.anchor = w, h, 1.0, "50%", "50%", [0.5, 0.5]
    z = _Sheet(doc, s, t)
    k = min(w, h) / min(src.width, src.height)
    clips = {c.id: c for tr in s.tracks for c in tr.clips}
    groups: list[Group] = []
    before: list[Box] = []
    for g in sorted(old.groups, key=lambda q: (round(q.box[1] / (0.08 * src.height)), q.box[0])):
        n = Group([Item(clips[names[i.clip.id]], (0, 0, 0, 0)) for i in g.items], g.band)
        z.fresh(n)
        gx, gy = (g.box[0] + g.box[2]) / 2, (g.box[1] + g.box[3]) / 2
        nx, ny = gx * w / src.width, gy * h / src.height
        if len(n.items) > 1:  # the parts keep their distance from each other, not from the canvas
            for i, j in zip(n.items, g.items):
                a, b = (j.box[0] + j.box[2]) / 2 - gx, (j.box[1] + j.box[3]) / 2 - gy
                _put(s, i, 1, nx + a * k - (i.box[0] + i.box[2]) / 2, ny + b * k - (i.box[1] + i.box[3]) / 2, (0, 0))
            z.fresh(n)
        groups.append(n)
        before.append(g.box)
    if not groups:
        return []
    edge = 0.06 * min(w, h)
    pics = [g for g in groups if not g.words]
    words = [g for g in groups if g.words]
    gaps = _gaps([b for g, b in zip(groups, before) if g.words], 0.035 * min(src.width, src.height), k)
    beside = len(groups) > 1 and bool(pics and words) and any(_beside(before[i], before[j]) for i, a in enumerate(groups) for j, b in enumerate(groups) if a.words != b.words)
    big = max(pics, key=lambda g: (g.box[2] - g.box[0]) * (g.box[3] - g.box[1]), default=None)
    was, now = src.width / src.height, w / h
    align = _aligned([b for g, b in zip(groups, before) if g.words], words, src.width)
    if big and words and beside and now < 1.15 < was:
        first = _middle(before[groups.index(words[0])])[0] < _middle(before[groups.index(big)])[0]
        cut = 0.44 if first else 0.56
        top, low = (0.0, 0.0, float(w), cut * h), (0.0, cut * h, float(w), float(h))
        z.picture(big, low if first else top)
        area = top if first else low
        z.stack(words, (edge, area[1] + (1.3 * edge if first else 0.5 * edge), w - edge, area[3] - (0.5 * edge if first else 1.3 * edge)), gaps, align)
        z.said.append("picture and text now stand below each other")
        rest = [g for g in pics if g is not big]
    elif big and words and not beside and was < 1.3 <= now:
        left = (edge * 1.3, 1.1 * edge, 0.50 * w, h - 1.1 * edge)
        z.picture(big, (0.54 * w, 0.0, float(w), float(h)))
        z.stack(words, left, gaps, align)
        z.said.append("picture and text now stand beside each other")
        rest = [g for g in pics if g is not big]
    else:
        for g in groups:
            if g.band:
                x0, y0, x1, y1 = before[groups.index(g)]
                z.picture(g, (x0 / src.width * w, y0 / src.height * h, x1 / src.width * w, y1 / src.height * h))
            else:
                z.narrow(g, w - 2 * edge)
        _spread(z, groups, before, w, h, edge, k)
        rest = groups
    for g in rest:
        if g.band:
            continue
        x0, y0, x1, y1 = g.box
        bx, by = before[groups.index(g)][0], before[groups.index(g)][1]
        cut_off = bx < -1 or by < -1 or before[groups.index(g)][2] > src.width + 1 or before[groups.index(g)][3] > src.height + 1
        if cut_off:  # it ran out of the frame before, and may again
            continue
        m = 0.5 * edge
        dx = max(0.0, m - x0) or min(0.0, w - m - x1)
        dy = max(0.0, m - y0) or min(0.0, h - m - y1)
        if abs(dx) > 0.5 or abs(dy) > 0.5:
            z.move(g, dx, dy)
    if old.fixed:
        z.said.append(f"{len(old.fixed)} moving clip(s) were only scaled")
    return list(dict.fromkeys(z.said))


def _covers(doc: Project, seq: Sequence, c: Clip, t: float) -> bool:
    b = box_of(doc, seq, c, t)
    return b is not None and b[0] <= 0.01 * seq.width and b[1] <= 0.01 * seq.height and b[2] >= 0.99 * seq.width and b[3] >= 0.99 * seq.height


def _middle(b: Box) -> tuple[float, float]:
    return (b[0] + b[2]) / 2, (b[1] + b[3]) / 2


def _beside(a: Box, b: Box) -> bool:
    high = min(a[3], b[3]) - max(a[1], b[1])
    wide = min(a[2], b[2]) - max(a[0], b[0])
    return high > 0.3 * min(a[3] - a[1], b[3] - b[1]) and wide < 0.25 * min(a[2] - a[0], b[2] - b[0])


def _aligned(boxes: list[Box], groups: list[Group], width: float) -> str:
    """The edge the words shared before; a single text says it itself."""
    if len(boxes) > 1:
        for side, name in ((0, "left"), (2, "right")):
            if max(b[side] for b in boxes) - min(b[side] for b in boxes) < 0.03 * width:
                return name
        mids = [_middle(b)[0] for b in boxes]
        if max(mids) - min(mids) < 0.03 * width:
            return "center"
    said = [i.clip.text.align for g in groups for i in g.items if i.clip.text is not None]
    return "left" if said and said[0] in ("left", "justify") else said[0] if said else "center"


def _gaps(boxes: list[Box], usual: float, k: float) -> list[float]:
    return [max(0.35 * usual, min(2.4 * usual, b[1] - a[3])) * k for a, b in zip(boxes, boxes[1:])]


def _spread(z: _Sheet, groups: list[Group], before: list[Box], w: int, h: int, edge: float, k: float) -> None:
    """Same arrangement as before: push apart what now lies on each other, and make it smaller when it does not fit the height."""
    order = sorted(range(len(groups)), key=lambda i: before[i][1])
    for _ in range(10):
        for n, j in enumerate(order):
            for i in order[:n]:
                a, b = groups[i], groups[j]
                if a.band or b.band or before[j][1] < before[i][3] - 0.25 * min(before[i][3] - before[i][1], before[j][3] - before[j][1]):
                    continue  # they did not stand below each other
                gap = max(0.0, min(before[j][1] - before[i][3], 0.05 * h / k)) * k
                if min(a.box[2], b.box[2]) > max(a.box[0], b.box[0]) and b.box[1] < a.box[3] + 0.6 * gap:
                    z.move(b, 0, a.box[3] + gap - b.box[1])
        free = [g for g in groups if not g.band]
        if not free:
            return
        high, low = min(g.box[1] for g in free), max(g.box[3] for g in free)
        if low <= h - 0.6 * edge and high >= 0.6 * edge:
            return
        if low - high <= h - 1.2 * edge:
            d = (h - 0.6 * edge - low) if low > h - 0.6 * edge else 0.6 * edge - high
            for g in free:
                z.move(g, 0, d)
            return
        for g in free:
            y = _middle(g.box)[1]
            z.scale(g, 0.9)
            z.move(g, 0, (h / 2 - y) * 0.1)
        z.said.append("everything made smaller to fit the height")
