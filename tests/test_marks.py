"""Marks on a recording stay beside their element, and the drawn pointer changes over buttons and fields."""

import json

import numpy as np
import pytest
from PIL import Image

import private_pages as pp
from framewright.core.errors import UserError
from framewright.core.paths import projects_dir

LABEL = (0x12, 0xC4, 0x5A)


def near(img, rgb, tol=40):
    m = np.abs(img[..., :3].astype(int) - rgb).max(-1) < tol
    ys, xs = np.nonzero(m)
    return (xs.min(), ys.min(), xs.max() + 1, ys.max() + 1, len(xs)) if len(xs) else None


@pytest.fixture(scope="module")
def page(tmp_path_factory):
    s = pp.Sheet(720, 1280, "#FFFFFF")
    s.put(60, 120, "Settings", size=44, weight=700)
    s.put(60, 420, "Wallet", size=34)
    s.d.rounded_rectangle((60, 700, 380, 780), 16, fill="#2255DD")
    s.put(150, 718, "Publish", size=34, color="#FFFFFF", weight=600)
    s.put(60, 1000, "Sign out", size=30)
    f = tmp_path_factory.mktemp("page") / "page.png"
    s.im.save(f)
    return str(f), {w.text: w.box for w in s.words}


def test_marks_stand_beside_their_element_also_in_a_zoom(run, engine, page):
    path, at = page
    p = run("project_create", name="marks", format="720x1280", fps=30).data["project"]
    a = run("media_import", project=p, paths=[path]).data["assets"][0].split()[0]
    run("edit", project=p, ops=[{"op": "add", "asset": a, "duration": 4, "name": "app"}, {"op": "zoom", "clip": "app", "to": 1.6, "start": 1, "end": 4, "focus": [0.3, 0.45]}])
    bare = engine.frames(engine.store(p).doc, None, [0.8, 2.5])
    for style in ("arrow", "box", "circle", "underline", "number"):
        r = run("edit", project=p, ops=[{"op": "annotate", "clip": "app", "on": "Publish", "style": style, "label": "Tap here", "color": "#12C45A", "at": 0, "duration": 4, "clear": True}]).data["results"]
        assert r["marks"][0]["from"] == 0 and r["marks"][0]["to"] == 4, style
        x0, y0, x1, y1 = at["Publish"]
        for t, was, img in zip((0.8, 2.5), bare, engine.frames(engine.store(p).doc, None, [0.8, 2.5]), strict=True):
            if t > 1:  # where the word is in the zoom: its white letters on the blue button
                b = near(was, (0x22, 0x55, 0xDD), 30)
                k = (b[2] - b[0]) / 320
                x0, y0, x1, y1 = (b[0] + (at["Publish"][0] - 60) * k, b[1] + (at["Publish"][1] - 700) * k, b[0] + (at["Publish"][2] - 60) * k, b[1] + (at["Publish"][3] - 700) * k)
            new = np.abs(img[..., :3].astype(int) - was[..., :3]).max(-1) > 40
            word = new[int(y0) + 2 : int(y1) - 2, int(x0) + 2 : int(x1) - 2]
            assert word.mean() < 0.01, (style, t)  # the element itself stays free
            around = new[max(0, int(y0) - 300) : int(y1) + 300, max(0, int(x0) - 300) : int(x1) + 300]
            assert around.sum() > 1500, (style, t)
            b = near(img, LABEL)
            assert b and b[0] > 3 and b[2] < 717 and b[1] > 3 and b[3] < 1277, (style, t, b)  # the label is whole
    # an arrow ends close to the edge of what it points at
    run("edit", project=p, ops=[{"op": "annotate", "clip": "app", "on": "Publish", "style": "arrow", "color": "#12C45A", "at": 0, "duration": 1, "clear": True}])
    b = near(engine.frames(engine.store(p).doc, None, [0.8])[0], LABEL)
    x0, y0, x1, y1 = at["Publish"]
    gap = max(b[0] - x1, x0 - b[2], b[1] - y1, y0 - b[3])
    assert 2 < gap < 24
    assert run("edit", project=p, ops=[{"op": "annotate", "clip": "app", "clear": True}]).data["results"]["removed"] == 1


def test_marks_go_with_a_page_that_scrolls_and_end_with_their_element(run, engine, tmp_path):
    f = pp.scrolled(pp.account(), stops=(700,))
    path = pp.film(str(tmp_path / "s.mp4"), f.frames)
    p = run("project_create", name="scrolls", format="720x1280", fps=30).data["project"]
    a = run("media_import", project=p, paths=[path]).data["assets"][0].split()[0]
    run("edit", project=p, ops=[{"op": "add", "asset": a, "name": "app"}])
    r = run("edit", project=p, ops=[{"op": "annotate", "clip": "app", "on": "Ultima plată", "style": "box", "color": "#12C45A", "at": 0, "duration": 9}, {"op": "annotate", "clip": "app", "on": "Telefon", "style": "label", "label": "Nou", "color": "#FF00AA", "at": 0, "duration": 9}]).data["results"]
    end = r[1]["marks"][0]["to"]
    gone = next(i for i, s in enumerate(f.says) if not any(w.text == "Telefon" for w, _, _ in s)) / 30
    assert abs(end - gone) < 0.15 and r[0]["marks"][0]["to"] > 1.5
    for i in (5, 22, 30, 50):
        w = next(b for q, b, _ in f.says[i] if q.text == "Ultima plată")
        b = near(engine.frames(engine.store(p).doc, None, [i / 30])[0], LABEL)
        assert abs((b[1] + b[3]) / 2 - (w[1] + w[3]) / 2) < 6 and b[1] < w[1] and b[3] > w[3], i


def test_several_marks_and_mistakes(run, engine, page):
    path, _ = page
    p = run("project_create", name="several", format="720x1280", fps=30).data["project"]
    run("project_history", project=p, action="brand", value={"colors": ["#FFFFFF", "#12C45A"]})
    a = run("media_import", project=p, paths=[path]).data["assets"][0].split()[0]
    run("edit", project=p, ops=[{"op": "add", "asset": a, "duration": 4, "name": "app"}])
    r = run("edit", project=p, ops=[{"op": "annotate", "clip": "app", "style": "number", "marks": [{"on": "Settings", "label": "Start"}, {"on": "Wallet"}, {"on": [0.1, 0.77, 0.3, 0.81], "start": 2}]}]).data["results"]["marks"]
    assert [m["number"] for m in r] == [1, 2, 3] and r[2]["from"] == 2
    texts = [c.text.text for t in engine.store(p).doc.seq().tracks for c in t.clips if c.kind == "text"]
    assert texts == ["1", "Start", "2", "3"] or sorted(texts) == ["1", "2", "3", "Start"]
    assert near(engine.frames(engine.store(p).doc, None, [2.8])[0], LABEL)  # the strong brand colour, not the white one
    for bad, why in (({"on": "Checkout"}, "never on screen"), ({"on": [3, 4]}, "not understood"), ({"on": "Wallet", "label": "x" * 80}, "80 characters"), ({"marks": [{"onn": "Wallet"}]}, "unknown field"), ({"on": "Wallet", "style": "label"}, "needs label")):
        with pytest.raises(UserError, match=why):
            run("edit", project=p, ops=[{"op": "annotate", "clip": "app", **bad}])


def test_pointer_looks(run, engine, tmp_path):
    """Arrow on the page, hand on the button, text bar on the field; or the owner's picture with its tip on the spot."""
    s = pp.Sheet(960, 600, "#FFFFFF")
    s.d.rounded_rectangle((400, 250, 560, 310), 12, fill="#2255DD")
    s.d.rounded_rectangle((640, 420, 900, 470), 8, outline="#999999", width=2)
    path = pp.film(str(tmp_path / "m.mp4"), [s.array()] * 120)
    pic = Image.new("RGBA", (64, 64))
    from PIL import ImageDraw

    ImageDraw.Draw(pic).polygon([(20, 2), (60, 60), (4, 50)], fill="#E0218A")
    pic.save(tmp_path / "own.png")
    p = run("project_create", name="pointer", format="960x600", fps=30).data["project"]
    a, own = (q.split()[0] for q in run("media_import", project=p, paths=[path, str(tmp_path / "own.png")]).data["assets"])
    st = engine.store(p)
    f = projects_dir() / p / "analysis" / a / "taps.json"
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps({"pointer": "mouse", "size": [960, 600], "clicks": [{"t": 1.5, "x": 0.5, "y": 0.4667, "box": [400 / 960, 250 / 600, 560 / 960, 310 / 600], "label": "go"}, {"t": 3.0, "x": 0.8, "y": 0.742, "box": [640 / 960, 0.7, 900 / 960, 470 / 600], "label": "mail"}], "actions": [{"t": 3.05, "end": 3.8, "do": "type", "label": "mail"}]}))
    ts = np.arange(0, 4, 1 / 30)
    with st.edit("track") as doc:
        doc.tracks_data["mt_p"] = {"name": "m.mp4 pointer", "kind": "point", "asset": a, "t": ts.tolist(), "x": np.interp(ts, [0, 1.3, 1.8, 2.6], [0.1, 0.5, 0.5, 0.8]).tolist(), "y": np.interp(ts, [0, 1.3, 1.8, 2.6], [0.2, 0.4667, 0.4667, 0.742]).tolist(), "scale": [1.0] * len(ts), "rotation": [0.0] * len(ts), "ref_t": 0}  # fmt: skip
    run("edit", project=p, ops=[{"op": "add", "asset": a, "name": "app"}, {"op": "screen_polish", "clip": "app", "zoom": 1, "rings": False}])
    pt = lambda: sorted((c for t in st.doc.seq().tracks for c in t.clips if c.name == "Pointer"), key=lambda c: c.start)  # noqa: E731
    got = pt()
    kinds = [("hand" if c.shape.d.count("M") == 4 else "beam" if c.shape.d.count("M") == 3 else "arrow") for c in got]
    assert kinds == ["arrow", "hand", "arrow", "beam"] and got[1].start < 1.5 < got[1].end and got[3].start < 3 < got[3].end
    assert all(abs(x.end - y.start) < 1e-6 for x, y in zip(got, got[1:], strict=False))  # never two, never none
    for t, x, y in ((1.5, 480, 280), (3.5, 768, 445)):
        img = engine.frames(st.doc, None, [t], None, {c.id for c in got}, transparent=True)[0]
        ys, xs = np.nonzero(img[..., 3] > 128)
        if t < 2:  # the finger's tip is on the spot
            assert abs(ys.min() - y) < 4 and abs(xs[ys <= ys.min() + 2].mean() - x) < 5
        else:
            assert abs(xs.mean() - x) < 4 and abs(ys.mean() - y) < 4
    run("project_history", project=p, action="brand", value={"cursor": {"image": own, "size": 3}, "colors": ["#12C45A"]})
    run("edit", project=p, ops=[{"op": "screen_polish", "clip": "app", "zoom": 1}])
    assert len(pt()) == 1 and pt()[0].asset == own
    img = engine.frames(st.doc, None, [1.5], None, {pt()[0].id}, transparent=True)[0]
    ys, xs = np.nonzero(img[..., 3] > 128)
    assert abs(ys.min() - 280) < 3 and abs(xs[ys <= ys.min() + 2].mean() - 480) < 4
    ring = next(c for t in st.doc.seq().tracks for c in t.clips if c.name == "Click")
    assert ring.shape.stroke.upper().startswith("#12C45A")
    with pytest.raises(UserError, match="neither arrow"):
        run("edit", project=p, ops=[{"op": "screen_polish", "clip": "app", "cursor": "rocket"}])
