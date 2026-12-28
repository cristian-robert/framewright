"""Drawn devices: they take the recording's shape, hide nothing of it, stand in a straight row, and change with one call."""

import subprocess

import cv2
import numpy as np
import pytest

from framewright.core.errors import UserError
from framewright.core.paths import ffmpeg
from framewright.core.model import Device
from framewright.ops.clips import picture_box
from framewright.ops.devices import outline
from framewright.render.devices import shell


def movie(path, frames, fps=10):
    h, w = frames[0].shape[:2]
    subprocess.run([ffmpeg(), "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}", "-r", str(fps), "-i", "-", "-crf", "10", "-pix_fmt", "yuv420p", str(path)], input=b"".join(f.tobytes() for f in frames), check=True)
    return str(path)


def page(w, h, top=(250, 250, 250), bar=None):
    """A page with a coloured frame along its whole edge, so that anything covered or cut shows."""
    a = np.full((h, w, 3), 250, np.uint8)
    a[: h // 8] = top
    cv2.rectangle(a, (0, 0), (w - 1, h - 1), (200, 60, 20), max(2, w // 60))
    for i in range(6):
        cv2.putText(a, f"Row {i} of the page", (w // 10, h // 4 + i * h // 10), 0, w / 500, (30, 30, 30), 2)
    if bar:
        a[: round(0.15 * w)] = 252
        cv2.putText(a, "09:41", (round(0.11 * w), round(0.1 * w)), 0, w / 420, (10, 10, 10), max(2, w // 200), cv2.LINE_AA)
        cv2.rectangle(a, (round(0.76 * w), round(0.062 * w)), (round(0.88 * w), round(0.095 * w)), (10, 10, 10), -1)
        if bar == "island":
            r = round(0.044 * w)
            cv2.rectangle(a, (round(0.35 * w) + r, round(0.036 * w)), (round(0.65 * w) - r, round(0.036 * w) + 2 * r), (0, 0, 0), -1)
            for x in (round(0.35 * w) + r, round(0.65 * w) - r):
                cv2.circle(a, (x, round(0.036 * w) + r), r, (0, 0, 0), -1)
    return a


@pytest.fixture(scope="module")
def files(tmp_path_factory):
    d = tmp_path_factory.mktemp("dev")
    mk = lambda n, a, b=None: movie(d / f"{n}.mp4", [a] * 15 + [a if b is None else b] * 15)
    return {
        "web": mk("web", page(600, 1300)), "island": mk("island", page(600, 1304, bar="island")), "clock": mk("clock", page(600, 1290, bar="clock")), "wide": mk("wide", page(1280, 800)),
        "square": mk("square", page(800, 800)), "colour": mk("colour", np.full((1300, 600, 3), (200, 40, 40), np.uint8), np.full((1300, 600, 3), (40, 160, 40), np.uint8)),
    }  # fmt: skip


@pytest.fixture
def desk(run, engine, request, files):
    size = getattr(request, "param", "540x960")
    p = run("project_create", name=request.node.name[:30], format=size, fps=10, background="#C8D8C8").data["project"]
    ids = {k: run("media_import", project=p, paths=[f]).data["assets"][0].split()[0] for k, f in files.items()}

    class Desk:
        id, asset = p, ids
        w, h = (int(v) for v in size.split("x"))

        def edit(self, *ops):
            return run("edit", project=p, ops=list(ops)).data

        def clip(self, ref=None):
            return next(c for t in self.doc.seq().tracks for c in t.clips if ref is None or c.id == ref)

        def box(self, c):
            from framewright.ops.registry import Ed

            return np.array(outline(Ed(self.doc, self.doc.seq()), c))

        def picture(self, c):
            from framewright.ops.registry import Ed

            return np.array(picture_box(Ed(self.doc, self.doc.seq()), c))

        def frame(self, t=0.5, only=None, clear=False):
            return engine.frames(self.doc, None, [t], None, only, transparent=clear)[0].astype(int)

        doc = property(lambda self: engine.store(p).doc)

    return Desk()


@pytest.mark.parametrize("kind", ["phone", "tablet", "laptop", "browser", "window"])
@pytest.mark.parametrize("size", [(390, 844), (844, 390), (1280, 720), (800, 800)])
def test_a_device_lies_around_the_picture(kind, size):
    g = shell(Device(type=kind, top=0.1, bottom=0.05), *size)
    x0, y0, x1, y1 = g.screen
    assert x0 <= 0 and y0 <= 0 and x1 >= size[0] and y1 >= size[1]
    assert g.left >= -x0 and g.top >= -y0 and g.right >= x1 - size[0] and g.bottom >= y1 - size[1]
    twice = shell(Device(type=kind, top=0.1, bottom=0.05), 2 * size[0], 2 * size[1])
    assert (twice.left, twice.top, twice.bottom, twice.radius) == pytest.approx((2 * g.left, 2 * g.top, 2 * g.bottom, 2 * g.radius))


@pytest.mark.parametrize(("name", "kind"), [("web", "phone"), ("web", "tablet"), ("island", "phone"), ("clock", "phone"), ("wide", "laptop"), ("wide", "browser"), ("wide", "window"), ("square", "tablet"), ("wide", "phone")])
def test_nothing_of_the_recording_is_covered_or_cut(desk, name, kind):
    desk.edit({"op": "add", "asset": desk.asset[name]}, {"op": "device", "clip": "$0", "type": kind, "size": "full", "shadow": False, "address": "example.com" if kind == "browser" else None})
    c = desk.clip()
    x, y, w, h = desk.picture(c)
    a = desk.doc.asset(c.asset)
    assert w / h == pytest.approx(a.width / a.height, rel=1e-3)
    bx, by, bw, bh = desk.box(c)
    assert bx >= 0 and by >= 0 and bx + bw <= desk.w and by + bh <= desk.h and max(bw / desk.w, bh / desk.h) == pytest.approx(0.96, abs=0.01)
    framed = desk.frame()
    d, cut = c.device, c.device.cutout
    c.device = None
    bare = desk.frame()
    c.device = d
    # the coloured line along the page's edge shows on all four sides
    line = 0.5 * max(2, a.width // 60) * w / a.width
    for px, py in ((x + line, y + h / 2), (x + w - line, y + h / 2), (x + w * 0.4, y + h - line), *([(x + w * 0.25, y + line)] if name in ("web", "wide", "square") else [])):
        near = framed[int(py) - 1 : int(py) + 2, int(px) - 1 : int(px) + 2]
        assert (near[..., 2] - near[..., 0]).max() > 60, (name, kind, px, py)
    # inside it every pixel is the page's own. A device lies on whole pixels, so the picture may be up to one px beside the bare one
    part = np.s_[int(y) + 7 : int(y + h) - 7, int(x) + 7 : int(x + w) - 7]
    soft = lambda f, dx=0, dy=0: cv2.blur(np.roll(f, (dy, dx), (0, 1))[..., :3].astype(np.uint8), (5, 5))[part].astype(int)
    bad = np.min([np.abs(soft(framed, dx, dy) - soft(bare)).max(2) for dx in (-1, 0, 1) for dy in (-1, 0, 1)], 0) > 30
    u = min(w, h)
    n = int(0.15 * u) if kind == "phone" else int(0.06 * u)
    corner = np.zeros_like(bad)
    corner[:n, :n] = corner[:n, -n:] = corner[-n:, :n] = corner[-n:, -n:] = True
    if name == "clock":  # its bar has an empty middle, so an opening is drawn there and nowhere else
        assert cut == "island"
        corner[: int(0.135 * u), int(0.33 * w) : int(0.67 * w)] = True
    assert not (bad & ~corner).any(), (name, kind, np.argwhere(bad & ~corner)[:5])
    assert bad.mean() < (0.012 if name != "clock" else 0.05)


def test_a_recorded_status_bar_is_seen_and_a_missing_one_added(desk):
    for name in ("web", "island", "clock"):
        desk.edit(*([{"op": "remove", "clip": "all"}] if desk.doc.seq().end() else []), {"op": "add", "asset": desk.asset[name]}, {"op": "device", "clip": "track:v1"})
        c = desk.clip()
        assert c.device.type == "phone"
        if name == "web":
            assert c.device.top > 0.1 and c.device.status == "9:41" and c.device.cutout == "island" and c.device.home and (c.view is None or c.view.top == 0)
        else:
            assert c.device.top == 0 and not c.device.status and c.device.cutout == ("none" if name == "island" else "island")
            assert 0.1 < c.view.top * 1300 / 600 < 0.19


def test_the_added_bar_takes_the_colour_of_the_page(desk):
    desk.edit({"op": "add", "asset": desk.asset["colour"]}, {"op": "device", "clip": "$0", "size": "full"})
    c = desk.clip()
    x, y, w, h = desk.picture(c)
    ks = c.device.top_color["kf"]
    assert [k["t"] for k in ks] == pytest.approx([0, 1.5], abs=0.11)
    for t in (0.5, 2.5):
        f = desk.frame(t)
        col = f[int(y + h / 2), int(x + w / 2), :3]
        assert np.abs(f[int(y - 0.03 * w), int(x + w * 0.3), :3] - col).max() < 14 and np.abs(f[int(y + h + 0.045 * w), int(x + w * 0.2), :3] - col).max() < 14


def test_a_recorded_page_brings_its_address(desk, engine):
    import json

    f = engine.store(desk.id).folder / "analysis" / desk.asset["wide"] / "recording.json"
    f.parent.mkdir(parents=True, exist_ok=True)
    for url, want in (("https://www.example.com/shop?a=1", "example.com"), ("http://127.0.0.1:8000/x", "")):
        f.write_text(json.dumps({"what": "web", "steps": [{"do": "open", "url": url}]}))
        desk.edit({"op": "add", "asset": desk.asset["wide"]}, {"op": "device", "clip": "last", "type": "browser"})
        assert desk.doc.seq().tracks[0].clips[-1].device.address == want
    f.unlink()


def test_one_call_changes_or_removes_it(desk):
    desk.edit({"op": "add", "asset": desk.asset["wide"]}, {"op": "device", "clip": "$0", "type": "browser", "address": "a.com", "size": 0.7, "x": 250, "y": 300})
    c, b = desk.clip(), desk.box(desk.clip())
    assert (b[0] + b[2] / 2, b[1] + b[3] / 2) == pytest.approx((250, 300), abs=0.1)
    desk.edit({"op": "device", "clip": c.id, "dark": True})
    c = desk.clip()
    assert c.device.dark and c.device.address == "a.com" and desk.box(c) == pytest.approx(b, abs=0.2)
    desk.edit({"op": "device", "clip": c.id, "type": "laptop"})
    c = desk.clip()
    n = desk.box(c)
    assert c.device.type == "laptop" and (n[0] + n[2] / 2, n[1] + n[3] / 2) == pytest.approx((250, 300), abs=0.2) and n[2] <= b[2] + 0.1 and n[3] <= b[3] + 0.1 and sum(e.type == "drop_shadow" for e in c.effects) == 1
    was = desk.picture(c)
    desk.edit({"op": "device", "clip": c.id, "type": "none"})
    c = desk.clip()
    assert c.device is None and not c.effects and desk.picture(c) == pytest.approx(was)


def test_all_shots_in_the_same_phone(desk):
    """Recordings of slightly different shapes: the phone does not move or change size from shot to shot."""
    a = desk.asset
    desk.edit(*[{"op": "add", "asset": a[k], "src_out": 1} for k in ("island", "web", "clock")], {"op": "device", "clip": "track:v1", "size": "large"})
    bs = [desk.box(c) for c in desk.doc.seq().tracks[0].clips]
    assert all(b == pytest.approx(bs[0], abs=0.3) for b in bs[1:])
    ink = []
    for t in (0.5, 1.5, 2.5):
        f = desk.frame(t, {c.id for c in desk.doc.seq().tracks[0].clips}, clear=True)[..., 3]
        ys, xs = np.nonzero(f > 250)
        ink.append((xs.min(), xs.max(), ys.min(), ys.max()))
    assert ink[0] == ink[1] == ink[2]


@pytest.mark.parametrize("desk", ["540x960", "960x540"], indirect=True)
@pytest.mark.parametrize("names", [("island", "web", "clock"), ("wide", "web"), ("web", "wide", "island")])
def test_several_stand_on_one_line(desk, names):
    r = desk.edit({"op": "devices", "clips": [{"asset": desk.asset[n], **({"type": "laptop"} if n == "wide" else {})} for n in names], "at": 0, "duration": 2, "labels": [n.title() for n in names], "gap": 20})["results"]
    cs = [desk.clip(q["clip"]) for q in r["devices"]]
    bs = np.array([desk.box(c) for c in cs])
    foot = bs[:, 1] + bs[:, 3]
    assert np.ptp(foot) < 0.02
    gaps = bs[1:, 0] - (bs[:-1, 0] + bs[:-1, 2])
    assert gaps == pytest.approx([20] * (len(names) - 1), abs=0.02)
    assert bs[0, 0] == pytest.approx(desk.w - bs[-1, 0] - bs[-1, 2], abs=0.05) and bs[0, 0] >= 0 and bs[:, 1].min() >= 0
    phones = bs[[c.device.type == "phone" for c in cs]]
    assert np.ptp(phones[:, 2:], axis=0).max() < 0.02  # the same size to a fiftieth of a pixel
    f = desk.frame(1.0, {c.id for c in cs}, clear=True)[..., 3]
    low = [max(np.nonzero(f[:, int(b[0] + b[2] / 2)] > 250)[0]) for b in bs]
    assert np.ptp(low) <= 1 and low[0] == pytest.approx(foot[0] - 1, abs=1)
    for turn in range(2):  # each label stands above the middle of its device, also on another canvas
        for c, q in zip(cs, r["labels"]):
            b, m = desk.box(desk.clip(c.id)), desk.frame(1.0, {q}, clear=True)[..., 3]
            ys, xs = np.nonzero(m > 100)
            assert (xs.min() + xs.max()) / 2 == pytest.approx(b[0] + b[2] / 2, abs=3) and 0 <= ys.min() and b[1] - 0.12 * b[3] - 30 < ys.min() and ys.max() < b[1]
        if not turn:
            desk.edit({"op": "resize", "width": desk.h, "height": desk.w})


def test_a_zoom_moves_the_page_and_not_the_phone(desk):
    a = desk.asset["island"]
    desk.edit({"op": "add", "asset": a}, {"op": "device", "clip": "$0", "size": "full", "shadow": False}, {"op": "zoom", "clip": "$0", "to": 2, "start": 1, "focus": [0.5, 0.9], "of": "picture", "style": "punch"})
    c = desk.clip()
    x, y, w, h = desk.picture(c)
    one, two = desk.frame(0.5), desk.frame(1.5)
    same = np.abs(one - two)[..., :3].max(2) <= 3
    bar = int(y + c.view.top * h)
    assert same[: bar - 1].all() and same[int(y + h) + 1 :].all() and same[:, : int(x) - 1].all()  # phone and recorded status bar stand still
    assert not same[bar + 2 : int(y + h) - 2, int(x) + 2 : int(x + w) - 2].all()
    v = c.view
    assert v.y["kf"][-1]["v"] + 0.5 / 2 == pytest.approx(1, abs=1e-3)  # as far down as the page goes


def test_a_phone_that_looks_in_from_below_shows_what_is_tapped(desk):
    """The lower third of the phone lies below the canvas. A tap down there brings the page up inside the phone."""
    desk.edit({"op": "add", "asset": desk.asset["web"]}, {"op": "device", "clip": "$0", "width": 460, "position": "peek"})
    c = desk.clip()
    x, y, w, h = desk.picture(c)
    assert y + 0.9 * h > desk.h
    desk.edit({"op": "zoom", "clip": c.id, "to": 1.2, "start": 0, "focus": [0.5, 0.9], "of": "picture", "style": "punch"}, {"op": "taps", "clip": c.id, "at": [[1, 0.5, 0.9]], "style": "dot"})
    m = next(q for t in desk.doc.seq().tracks for q in t.clips if q.name == "Tap")
    f = desk.frame(1.1, {m.id}, clear=True)[..., 3]
    ys, _ = np.nonzero(f > 100)
    assert len(ys) and ys.max() < desk.h - 5 and ys.min() > desk.h * 0.5
    low = desk.frame(1.1)[-3, int(x + w / 2), :3]
    assert low.min() > 150 or low[2] > 150  # the page, not a hole, at the lower edge


def test_trimming_leaves_out_empty_margins_only(desk, run, tmp_path):
    """A wide page with its content in the middle: the window closes around the content, which shows larger and is not cut."""
    a = np.full((800, 1600, 3), 246, np.uint8)
    a[:60] = (90, 40, 30)  # a bar over the whole width does not count as content
    for i in range(10):
        cv2.putText(a, "Content of the page in the middle", (500, 140 + i * 60), 0, 1.0, (30, 30, 30), 2)
    end = 500 + cv2.getTextSize("Content of the page in the middle", 0, 1.0, 2)[0][0]
    f = movie(tmp_path / "wide.mp4", [a] * 20)
    s = run("media_import", project=desk.id, paths=[f]).data["assets"][0].split()[0]
    desk.edit({"op": "add", "asset": s}, {"op": "device", "clip": "$0", "type": "browser", "size": "full"})
    plain = desk.picture(desk.clip())[2]
    desk.edit({"op": "device", "clip": "track:v1", "size": "full", "trim": True})
    c = desk.clip()
    assert c.crop.left == pytest.approx(500 / 1600 - 0.02, abs=0.012) and c.crop.right == pytest.approx(1 - end / 1600 - 0.02, abs=0.012)
    assert desk.picture(c)[2] > 1.6 * plain and desk.box(c)[2] == pytest.approx(0.96 * desk.w, abs=0.5)


def test_a_zoom_made_before_becomes_one_on_the_screen(desk):
    desk.edit({"op": "add", "asset": desk.asset["wide"]}, {"op": "zoom", "clip": "$0", "to": 2, "start": 0.5, "end": 2, "focus": [0.3, 0.4], "of": "picture", "hold": False}, {"op": "device", "clip": "$0", "type": "browser"})
    c = desk.clip()
    assert isinstance(c.transform.scale, float) and max(k["v"] for k in c.view.zoom["kf"]) == 2 and c.view.zoom["kf"][-1]["v"] == 1
    assert c.view.x["kf"][1]["v"] == pytest.approx(0.3, abs=0.03) and c.view.y["kf"][1]["v"] == pytest.approx(0.4, abs=0.11)


def test_the_edge_is_sharp_when_the_device_grows(desk):
    desk.edit({"op": "add", "asset": desk.asset["web"]}, {"op": "device", "clip": "$0", "size": 0.4, "shadow": False}, {"op": "keyframe", "clip": "$0", "field": "scale", "keys": [[0, 1], [2, 2.4]]})
    f = desk.frame(2.5, {desk.clip().id}, clear=True)[..., 3]
    row = f[f.shape[0] // 2]
    assert ((row > 20) & (row < 235)).sum() <= 5  # both edges together, keys included


def test_mistakes_are_explained(desk):
    desk.edit({"op": "add", "asset": desk.asset["web"]})
    for op, why in (
        ({"type": "laptop"}, "needs a wide picture"), ({"size": "huge"}, "Unknown size"), ({"position": "middle"}, "Unknown position"), ({"color": "gren"}, "colour"),
    ):  # fmt: skip
        with pytest.raises(UserError, match=why):
            desk.edit({"op": "device", "clip": "track:v1", **op})
    desk.edit({"op": "add", "asset": desk.asset["web"]})
    with pytest.raises(UserError, match="never on screen at the same time"):
        desk.edit({"op": "devices", "clips": [c.id for c in desk.doc.seq().tracks[0].clips]})
    with pytest.raises(UserError, match="2 to 8"):
        desk.edit({"op": "devices", "clips": ["a"]})
