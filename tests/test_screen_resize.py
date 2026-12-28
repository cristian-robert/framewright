"""A new canvas shape keeps in view what is typed and tapped, keeps devices whole, and never blows a recording up. Small text gets a closer view."""

import json
import subprocess

import cv2
import numpy as np
import pytest

from framewright.core.paths import ffmpeg, projects_dir
from framewright.ops.devices import outline
from framewright.ops.registry import Ed

W, H = 1280, 720


@pytest.fixture(scope="module")
def typing(tmp_path_factory):
    """A page with a field at the right. Letters appear in it from 1 to 3 s; at 4 s a tick appears far left. Magenta underlines mark both places."""
    f = tmp_path_factory.mktemp("typ") / "typing.mp4"
    p = subprocess.Popen([ffmpeg(), "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}", "-r", "10", "-i", "-", "-crf", "12", "-pix_fmt", "yuv420p", str(f)], stdin=subprocess.PIPE)
    word = "Green velvet chair"
    for i in range(60):
        t = i / 10
        a = np.full((H, W, 3), 248, np.uint8)
        for r in range(14):
            cv2.putText(a, "Some small words of a page that says nothing", (40, 60 + r * 46), 0, 0.42, (70, 70, 70), 1, cv2.LINE_AA)
        cv2.rectangle(a, (900, 300), (1200, 350), (255, 255, 255), -1)
        cv2.rectangle(a, (900, 300), (1200, 350), (120, 120, 120), 2)
        cv2.rectangle(a, (900, 354), (1200, 362), (255, 0, 255), -1)
        n = int(np.clip((t - 1) / 2, 0, 1) * len(word))
        cv2.putText(a, word[:n], (912, 334), 0, 0.7, (20, 20, 20), 2, cv2.LINE_AA)
        cv2.rectangle(a, (60, 600), (90, 630), (60, 160, 60) if t >= 4 else (200, 200, 200), -1)
        cv2.rectangle(a, (60, 634), (90, 642), (0, 200, 255), -1)
        p.stdin.write(a.tobytes())
    p.stdin.close()
    assert p.wait() == 0
    return str(f)


@pytest.fixture
def desk(run, engine, typing, request):
    p = run("project_create", name=request.node.name[:30], format="1920x1080", fps=10, background="#334455").data["project"]
    a = run("media_import", project=p, paths=[typing]).data["assets"][0].split()[0]

    class Desk:
        id, asset = p, a

        def edit(self, *ops):
            return run("edit", project=p, ops=list(ops)).data

        def log(self, clicks, actions=(), pointer="mouse"):
            f = projects_dir() / p / "analysis" / a / "taps.json"
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_text(json.dumps({"pointer": pointer, "size": [W, H], "clicks": clicks, "actions": list(actions)}))

        def mark(self, t, colour):
            f = engine.frames(self.doc, None, [t], None)[0][..., :3].astype(int)
            ys, xs = np.nonzero(np.abs(f - colour).max(2) < 60)
            return (xs.min(), ys.min(), xs.max() + 1, ys.max() + 1) if len(xs) > 20 else None

        def outline(self, c):
            return outline(Ed(self.doc, self.doc.seq()), c)

        doc = property(lambda self: engine.store(p).doc)
        clips = property(lambda self: [c for t in self.doc.seq().tracks for c in t.clips])

    return Desk()


FIELD, TICK = (255, 0, 255), (255, 200, 0)


@pytest.mark.parametrize("how", ["typing", "log"])
@pytest.mark.parametrize(("w", "h"), [(1080, 1920), (1080, 1080)])
def test_what_is_typed_stays_in_view(desk, how, w, h):
    if how == "log":
        desk.log([{"t": 0.8, "x": 0.82, "y": 0.45, "box": [900 / W, 300 / H, 1200 / W, 350 / H]}, {"t": 4.0, "x": 75 / W, "y": 615 / H}], [{"t": 1.0, "end": 3.0, "do": "type"}])
    desk.edit({"op": "add", "asset": desk.asset})
    r = desk.edit({"op": "resize", "width": w, "height": h})["results"]
    assert r["screens"][0]["aimed_at"] == ("recording log" if how == "log" else "typing")
    c = desk.clips[0]
    k = 300 / W * 1.0  # the field's share of the picture
    for t in (1.2, 2.0, 2.9):
        m = desk.mark(t, FIELD)
        assert m and m[0] > 0.01 * w and m[2] < 0.99 * w, (t, m)  # all of the field, not just the letters
        assert (m[2] - m[0]) / 300 <= 1.02  # not one pixel larger than recorded
        assert (m[2] - m[0]) >= 0.95 * min(300, 300 * w / W * 2.5)
    if how == "log":
        assert desk.mark(4.0, TICK)
    f0 = c.transform.x
    assert isinstance(f0, (int, float)) or len(f0["kf"]) <= 5
    del k


def test_it_does_not_wander(desk):
    """Between the two places there is one move, in time for the second; the picture rests otherwise."""
    desk.log([{"t": 1.0, "x": 0.82, "y": 0.45}, {"t": 4.0, "x": 75 / W, "y": 615 / H}])
    desk.edit({"op": "add", "asset": desk.asset}, {"op": "resize", "width": 1080, "height": 1920})
    x = desk.clips[0].transform.x["kf"]
    vs = [k["v"] for k in x]
    assert len(set(vs)) == 2 and sum(a != b for a, b in zip(vs, vs[1:])) == 1
    a, b = next((p, q) for p, q in zip(x, x[1:]) if p["v"] != q["v"])
    assert b["t"] == pytest.approx(3.9, abs=0.05) and 0.5 < b["t"] - a["t"] < 1.2


def test_plain_and_contain_work_as_before(desk):
    desk.edit({"op": "add", "asset": desk.asset})
    assert "screens" not in desk.edit({"op": "resize", "width": 1080, "height": 1920, "screens": "plain"})["results"]
    c = desk.clips[0]
    assert c.fit == "cover" and c.transform.x == "50%" and c.transform.scale == 1
    desk.edit({"op": "resize", "width": 1920, "height": 1080, "fit": "contain"})
    assert desk.clips[0].fit == "contain"


def test_devices_stay_whole_and_centred(desk):
    a = {"asset": desk.asset}
    desk.edit({"op": "devices", "clips": [{**a, "type": "laptop"}, {**a, "type": "browser"}], "at": 0, "duration": 2, "intro": "rise"})
    before = [desk.outline(c) for c in desk.clips]
    desk.edit({"op": "resize", "width": 1080, "height": 1920})
    now = [desk.outline(c) for c in desk.clips]
    for b, n in zip(before, now):
        assert n[2] / n[3] == pytest.approx(b[2] / b[3], rel=1e-3) and n[0] >= 0 and n[1] >= 0 and n[0] + n[2] <= 1080 and n[1] + n[3] <= 1920
    assert now[0][1] + now[0][3] == pytest.approx(now[1][1] + now[1][3], abs=0.1)
    gap = [q[1][0] - q[0][0] - q[0][2] for q in (before, now)]
    assert gap[1] / gap[0] == pytest.approx(now[0][2] / before[0][2], rel=0.01) and now[0][0] == pytest.approx(1080 - now[1][0] - now[1][2], abs=0.2)


def test_one_phone_uses_the_taller_canvas(desk):
    desk.edit({"op": "add", "asset": desk.asset}, {"op": "device", "clip": "$0", "type": "tablet", "size": 0.8})
    s = desk.outline(desk.clips[0])
    desk.edit({"op": "resize", "width": 1080, "height": 1920})
    n = desk.outline(desk.clips[0])
    assert max(n[2] / 1080, n[3] / 1920) == pytest.approx(max(s[2] / 1920, s[3] / 1080), abs=0.01) and n[0] + n[2] / 2 == pytest.approx(540, abs=0.2)


def test_polishing_after_a_resize_keeps_the_taps_in_view(desk):
    desk.log([{"t": 1.0, "x": 0.82, "y": 0.5}, {"t": 4.0, "x": 75 / W, "y": 638 / H}], pointer="touch")
    desk.edit({"op": "add", "asset": desk.asset}, {"op": "resize", "width": 1080, "height": 1920}, {"op": "screen_polish", "clip": "track:v1"})
    assert desk.mark(0.8, FIELD) and desk.mark(3.6, TICK)
    assert all(desk.mark(t, FIELD if t < 2 else TICK) for t in (1.5, 4.6))


def test_small_text_gets_a_closer_view_up_to_the_recordings_own_pixels(desk):
    desk.edit({"op": "resize", "width": 1080, "height": 1920}, {"op": "add", "asset": desk.asset, "size": [640, 360]})
    r = desk.edit({"op": "readable", "clip": "track:v1", "text": 50})
    q = r["results"]["clips"][0]
    assert q["views"] and q["views"][0]["zoom"] == pytest.approx(2.0, abs=0.01)  # 640 px show 1280: twice is one to one
    assert q["now"] == pytest.approx(2 * q["small_text_px"], abs=1) and any("too few pixels" in w for w in r["warnings"])
    more = desk.edit({"op": "readable", "clip": "track:v1", "text": 50, "sharp": 1.5})["results"]["clips"][0]
    assert more["views"][0]["zoom"] > 2.4
    easy = desk.edit({"op": "readable", "clip": "track:v1", "text": 6})["results"]["clips"][0]
    assert not easy["views"] and not isinstance(desk.clips[0].view.zoom, dict)


def test_a_closer_view_does_not_cut_the_lines(run, engine, tmp_path):
    """On a phone page the lines begin at the left margin. The view goes as close as the longest of them allows, and no line loses its beginning."""
    a = np.full((1560, 720, 3), 250, np.uint8)
    words = ["Order number 4711", "Two bowls, one jug", "Glazed in green", "Ready on Friday", "Paid by card", "Pick up at the desk", "Thank you"]
    for i in range(14):
        cv2.putText(a, words[i % 7], (30, 180 + i * 90), 0, 0.75, (40, 40, 40), 2, cv2.LINE_AA)
    cv2.imwrite(str(tmp_path / "order.png"), a)
    p = run("project_create", name="lines", format="1080x1920", fps=30).data["project"]
    s = run("media_import", project=p, paths=[str(tmp_path / "order.png")]).data["assets"][0].split()[0]
    r = run("edit", project=p, ops=[{"op": "add", "asset": s, "duration": 3}, {"op": "device", "clip": "$0", "height": 800}, {"op": "readable", "clip": "$0", "text": 60, "sharp": 3}]).data["results"][2]
    v = r["clips"][0]["views"][0]
    left, right = v["at"][0] - 0.5 / v["zoom"], v["at"][0] + 0.5 / v["zoom"]
    longest = max(cv2.getTextSize(w, 0, 0.75, 2)[0][0] for w in words)
    assert v["zoom"] > 1.5 and left < 30 / 720 and right > (30 + 0.93 * longest) / 720


def test_a_marker_runs_on_into_the_second_half_of_a_cut(desk):
    desk.edit({"op": "add", "asset": desk.asset}, {"op": "split", "at": 2.0}, {"op": "taps", "clip": "at:1", "at": [[1.95, 0.5, 0.5]]})
    m = next(c for c in desk.clips if c.name == "Tap")
    assert m.end > 2.3
