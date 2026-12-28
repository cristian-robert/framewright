"""Motion graphics: visualisers show the sound that plays, operators change outlines by the right amount, everything is exact at any frame."""

from __future__ import annotations

import json
import math
import zipfile

import numpy as np
import pytest
import soundfile as sf

from framewright.core.anim import EvalCtx
from framewright.core.errors import UserError
from framewright.core.model import ShapeSpec
from framewright.render import burnin, lottie, pathops
from framewright.render import sound as snd
from framewright.render.shapes import render_shape, shape_outline

SR = 48000


def tone(path, *parts, seconds=4.0):
    """A sound made of (frequency, from, to, level) pieces."""
    t = np.arange(int(SR * seconds)) / SR
    x = sum(np.where((t >= a) & (t < b), np.sin(2 * np.pi * f * t) * v, 0.0) for f, a, b, v in parts)
    sf.write(path, np.asarray(x, np.float32), SR)
    return str(path)


@pytest.fixture
def stage(run, engine, request):
    p = run("project_create", name=request.node.name[:40], format="640x360", fps=30).data["project"]

    class Stage:
        id = p

        def media(self, *paths):
            return [a.split()[0] for a in run("media_import", project=p, paths=[str(q) for q in paths]).data["assets"]]

        def edit(self, *ops):
            r = run("edit", project=p, ops=list(ops)).data
            return r["results"] if len(ops) > 1 else [r["results"]]

        def frames(self, ts, width=640, only=None, transparent=True):
            return [f.astype(int) for f in engine.frames(engine.store(p).doc, None, list(ts), width, only, transparent)]

        def export(self, path, **o):
            return run("export", project=p, path=str(path), **o).data

        @property
        def seq(self):
            return engine.store(p).doc.seq()

        @property
        def doc(self):
            return engine.store(p).doc

    return Stage()


def heights(f, n):
    """Lit pixels in each of n equal columns, as a share of the height."""
    w = f.shape[1] / n
    return np.array([(f[:, int((i + 0.5) * w), 3] > 128).mean() for i in range(n)])


def centre(f, rgb, tol=70):
    m = (np.abs(f[..., :3] - np.array(rgb)).max(2) < tol) & (f[..., 3] > 128)
    ys, xs = np.nonzero(m)
    return (xs.mean() + 0.5, ys.mean() + 0.5, m.sum()) if len(xs) else None


# --------------------------------------------------------------------------- the sound


BARS = {"bars": 24, "gap": 0.2, "glow": 0, "min_height": 0, "low": 50, "high": 16000, "rounding": 0}


def bar_of(f, n=24, lo=50, hi=16000):
    return int(n * math.log(f / lo) / math.log(hi / lo))


def test_a_tone_lights_its_own_bar_when_it_plays(stage, tmp_path):
    a, = stage.media(tone(tmp_path / "t.wav", (300, 0.5, 1.0, 0.5), (5000, 1.5, 2.0, 0.5)))
    stage.edit({"op": "add", "asset": a, "at": 0}, {"op": "add", "generator": {"type": "spectrum_bars", "params": BARS}, "at": 0, "duration": 4})
    quiet, low, high, after = (heights(f, 24) for f in stage.frames([0.3, 0.75, 1.75, 3.5]))
    assert quiet.max() == 0 and after.max() < 0.02
    assert low.argmax() == bar_of(300) and low.max() > 0.8 and low[bar_of(5000)] == 0
    assert high.argmax() == bar_of(5000) and high.max() > 0.8 and high[bar_of(300)] < 0.1
    assert (low > 0.5).sum() <= 3


def test_only_the_voice_or_the_music_can_be_shown(stage, tmp_path):
    v, m = stage.media(tone(tmp_path / "v.wav", (400, 0, 4, 0.4)), tone(tmp_path / "m.wav", (4000, 0, 4, 0.4)))
    stage.edit({"op": "add_track", "type": "audio", "name": "Host", "id": "h", "bus": "dialogue"}, {"op": "add", "asset": v, "track": "h", "at": 0}, {"op": "add", "asset": m, "track": "a1", "at": 0})
    ids = [r["clip"] for r in stage.edit(*({"op": "visualizer", "source": s, "size": [640, 360], **BARS} for s in ("voice", "a1", "mix", ["Host", "a1"])))]
    both = {bar_of(400), bar_of(4000)}
    for cid, want in zip(ids, [{bar_of(400)}, {bar_of(4000)}, both, both]):
        h = heights(stage.frames([2.0], only={cid})[0], 24)
        assert {int(i) for i in np.flatnonzero(h > 0.75)} == want
    with pytest.raises(UserError, match="nobody"):
        stage.edit({"op": "visualizer", "source": "nobody"})


def test_a_silent_source_is_reported(run, stage, tmp_path):
    a, = stage.media(tone(tmp_path / "m.wav", (400, 0, 4, 0.4)))
    stage.edit({"op": "add", "asset": a, "track": "a1", "at": 0})
    r = run("edit", project=stage.id, ops=[{"op": "visualizer", "source": "voice"}]).data
    assert "a1" in r["warnings"][0]


@pytest.mark.parametrize("style", ["bars", "waveform", "round", "scope"])
def test_the_export_shows_what_the_viewer_shows(stage, tmp_path, style):
    from PIL import Image

    a, = stage.media(tone(tmp_path / "t.wav", *((200 * 1.5**i, 0.2 * i, 0.2 * i + 0.5, 0.3) for i in range(9)), seconds=2))
    stage.edit({"op": "add", "asset": a, "at": 0}, {"op": "visualizer", "style": style, "size": [560, 300]})
    folder = stage.export(tmp_path / "seq", preset="png_sequence")["path"]
    ts = [0, 7, 31, 45, 59]
    moved = []
    for i, f in zip(ts, stage.frames([t / 30 for t in ts])):
        e = np.array(Image.open(f"{folder}/{i:05d}.png").convert("RGBA")).astype(int)
        near = np.minimum(f[..., 3], e[..., 3]) > 8
        assert np.abs(e[..., 3] - f[..., 3]).max() <= 2 and np.abs(e[..., :3] - f[..., :3])[near].max(initial=0) <= 24  # colours of faint pixels are divided by a small alpha
        moved.append(e)
    assert np.abs(moved[1][..., 3] - moved[3][..., 3]).mean() > 0.5


def test_a_sound_edit_elsewhere_renders_nothing_again(stage, tmp_path):
    a, b = stage.media(tone(tmp_path / "a.wav", (300, 0, 12, 0.4), (900, 5, 7, 0.2), seconds=12), tone(tmp_path / "b.wav", (2000, 0, 1, 0.05), seconds=1))
    stage.edit({"op": "add", "asset": a, "at": 0, "track": "a1"}, {"op": "visualizer", "style": "bars"})
    assert stage.export(tmp_path / "1.mp4")["frames_rendered"] == 360
    assert stage.export(tmp_path / "2.mp4")["frames_rendered"] == 0
    stage.edit({"op": "add_track", "type": "audio", "id": "x"}, {"op": "add", "asset": b, "track": "x", "at": 10})
    assert 0 < stage.export(tmp_path / "3.mp4")["frames_rendered"] <= 180


def test_same_picture_in_every_process_and_order(tmp_path):
    x = np.random.default_rng(1).standard_normal(SR * 3).astype(np.float32) * np.linspace(0, 1, SR * 3, dtype=np.float32)
    p = {k: v["default"] for k, v in snd.BANDS.items()}
    one = snd.Hearing({}, {"mix": snd.Sound.of(x)})
    two = snd.Hearing.load(one.save(tmp_path))
    ts = [0.0, 0.5, 1.234, 2.9, 5.0]
    first = [one.sounds["mix"].bands(t, 32, p) for t in ts]
    again = [two.sounds["mix"].bands(t, 32, p) for t in reversed(ts)][::-1]
    assert all(np.array_equal(a, b) for a, b in zip(first, again)) and all(np.isfinite(a).all() and 0 <= a.min() <= a.max() <= 1 for a in first)
    assert (first[3][:, 1] >= first[3][:, 0] - 1e-6).all()  # the peak mark never sits below its bar


def test_attack_and_release_shape_the_movement():
    t = np.arange(SR * 3) / SR
    s = snd.Sound.of(np.where((t > 1) & (t < 1.5), np.sin(2 * np.pi * 1000 * t), 0).astype(np.float32))
    p = {k: v["default"] for k, v in snd.BANDS.items()} | {"low": 500, "high": 2000, "attack": 0}
    level = lambda at, **k: s.bands(at, 1, p | k)[0, 0]  # noqa: E731
    assert level(0.9) == 0 and level(1.04) > 0.7
    assert level(1.8, release=0.1) < 0.15 < 0.4 < level(1.8, release=0.6)
    assert level(1.0, attack=0.3) < level(1.0) + 0.05 and level(1.05, attack=0.3) < level(1.05) - 0.1


def test_waveform_is_loud_where_the_sound_is(stage, tmp_path):
    a, = stage.media(tone(tmp_path / "t.wav", (300, 1, 2, 0.5)))
    r = stage.edit({"op": "add", "asset": a, "at": 0}, {"op": "add", "generator": {"type": "waveform", "params": {"seconds": 0, "fade": 0, "min_height": 2, "color": "#FF0000", "color2": "#0000FF"}}, "at": 0, "duration": 4})
    f, = stage.frames([1.5], only={r[1]["clip"]})
    h = heights(f, 40)
    assert h[12:18].min() > 0.6 and h[:8].max() < 0.03 and h[22:].max() < 0.03
    assert f[180, 180, 0] > 200 and f[180, 300, 2] > 200  # heard part in one colour, the rest in the other


def test_the_wave_scrolls_past_the_playhead(stage, tmp_path):
    a, = stage.media(tone(tmp_path / "t.wav", (300, 2.0, 2.2, 0.5)))
    r = stage.edit({"op": "add", "asset": a, "at": 0}, {"op": "add", "generator": {"type": "waveform", "params": {"seconds": 2, "fade": 0, "min_height": 0, "color2": "#FFFFFF"}}, "at": 0, "duration": 4})
    at = [np.nonzero(f[..., 3] > 128)[1].mean() / 640 for f in stage.frames([1.6, 2.1, 2.6], only={r[1]["clip"]})]
    assert at == pytest.approx([0.75, 0.5, 0.25], abs=0.02)


def test_inside_a_nested_sequence_the_outer_sound_is_shown(stage, tmp_path):
    a, = stage.media(tone(tmp_path / "t.wav", (300, 0, 1, 0.5), (5000, 2, 3, 0.5)))
    stage.edit({"op": "add_sequence", "name": "Graphic", "id": "g"}, {"op": "activate", "sequence": "g"} if False else {"op": "marker", "at": 0})
    stage.edit({"op": "add", "asset": a, "at": 0, "track": "a1"})
    from framewright.core.model import Clip, Track

    d = stage.doc.model_copy(deep=True)
    g = d.sequences["g"]
    g.width, g.height, g.fps, g.background = 640, 360, 30, "#00000000"
    g.tracks = [Track(id="v1", clips=[Clip(kind="generator", generator={"type": "spectrum_bars", "params": BARS}, duration=2)])]
    d.seq().tracks[1].clips.append(Clip(kind="sequence", sequence="g", start=1.5, duration=2))
    heard = snd.hear(d, d.seq())
    from framewright.render.compositor import Renderer
    from framewright.render.gl import GPU

    r = Renderer(GPU(), d, heard)
    f = r.rgba(2.5, 1.0, transparent=True).astype(int)  # one second into the graphic, when the high tone plays outside
    assert heights(f, 24).argmax() == bar_of(5000)


def test_own_glsl_hears_the_mix(stage, tmp_path):
    a, = stage.media(tone(tmp_path / "t.wav", (300, 0, 1, 0.5)))
    code = "vec4 generate(vec2 uv){float v=band(int(uv.x*float(nbands))).x;return vec4(1)*step(1.-uv.y,v);}"
    r = stage.edit({"op": "add", "asset": a, "at": 0}, {"op": "add", "generator": {"type": "glsl", "code": code, "params": {"bars": 24, "low": 50, "high": 16000}}, "at": 0, "duration": 3})
    f, = stage.frames([0.5], only={r[1]["clip"]})
    assert heights(f, 24).argmax() == bar_of(300)


# --------------------------------------------------------------------------- Lottie


def square(name, colour, pos):
    still = lambda v: {"a": 0, "k": v}  # noqa: E731
    return {
        "ty": 4, "nm": name, "ip": 0, "op": 60, "st": 0, "ks": {"o": still(100), "r": still(0), "p": pos, "a": still([0, 0, 0]), "s": still([100, 100, 100])},
        "shapes": [{"ty": "gr", "it": [{"ty": "rc", "p": still([0, 0]), "s": still([40, 40]), "r": still(0)}, {"ty": "fl", "c": still(colour), "o": still(100)}, {"ty": "tr", "p": still([0, 0]), "a": still([0, 0]), "s": still([100, 100]), "r": still(0), "o": still(100)}]}],
    }  # fmt: skip


@pytest.fixture(scope="module")
def movie(tmp_path_factory):
    """A red square that moves 10 px a frame, a blue one that stands still, and a word."""
    d = {
        "v": "5.7.4", "fr": 30, "ip": 0, "op": 60, "w": 640, "h": 360, "assets": [], "fonts": {"list": [{"fName": "Inter-Bold", "fFamily": "Inter", "fStyle": "Bold", "ascent": 73}]},
        "layers": [
            square("Box", [1, 0, 0, 1], {"a": 1, "k": [{"t": 0, "s": [20, 50, 0], "i": {"x": 1, "y": 1}, "o": {"x": 0, "y": 0}}, {"t": 60, "s": [620, 50, 0]}]}), square("Still", [0, 0, 1, 1], {"a": 0, "k": [320, 150, 0]}),
            {"ty": 5, "nm": "Title", "ip": 0, "op": 60, "st": 0, "ks": {"o": {"a": 0, "k": 100}, "r": {"a": 0, "k": 0}, "p": {"a": 0, "k": [320, 300, 0]}, "a": {"a": 0, "k": [0, 0, 0]}, "s": {"a": 0, "k": [100, 100, 100]}},
             "t": {"d": {"k": [{"s": {"s": 60, "f": "Inter-Bold", "t": "HI", "j": 2, "tr": 0, "lh": 70, "ls": 0, "fc": [1, 1, 1]}, "t": 0}]}, "p": {}, "m": {"g": 1, "a": {"a": 0, "k": [0, 0]}}, "a": []}},
        ],
    }  # fmt: skip
    f = tmp_path_factory.mktemp("lottie") / "box.json"
    f.write_text(json.dumps(d))
    return f


def test_lottie_plays_frame_exact_with_alpha(stage, movie):
    a, = stage.media(movie)
    c = stage.edit({"op": "add", "asset": a})[0]
    assert c["end"] == 2.0
    for n, f in zip((0, 1, 7, 30, 59), stage.frames([i / 30 for i in (0, 1, 7, 30, 59)])):
        assert centre(f, (255, 0, 0))[0] == pytest.approx(20 + 10 * n, abs=0.6)
        assert centre(f, (0, 0, 255))[:2] == pytest.approx((320, 150), abs=0.6)
        assert f[200, 20, 3] == 0


def test_lottie_speed_and_loop(stage, movie):
    a, = stage.media(movie)
    stage.edit({"op": "add", "asset": a, "at": 0, "duration": 5, "loop": True}, {"op": "add", "asset": a, "at": 5, "speed": 0.5})
    assert stage.seq.tracks[0].clips[1].duration == 4.0
    x = [centre(f, (255, 0, 0))[0] for f in stage.frames([59 / 30, 2.0, 61 / 30, 5 + 1 / 30, 5 + 59 / 30])]
    assert x == pytest.approx([610, 20, 30, 25, 315], abs=0.6)  # at half speed every frame of the timeline has its own picture


def test_lottie_words_and_colours(stage, movie, tmp_path):
    f = tmp_path / "two.lottie"
    with zipfile.ZipFile(f, "w") as z:
        z.writestr("manifest.json", '{"animations":[{"id":"one"},{"id":"two"}]}')
        z.write(movie, "animations/one.json")
        z.write(movie, "animations/two.json")
    a, = stage.media(f)
    r = stage.edit({"op": "add", "asset": a}, {"op": "lottie", "clip": "$0", "colors": {"#ff0000": "#00ff00", "Still": "#ff00ff"}, "text": {"Title": "MUCH LONGER"}, "animation": "two"})
    assert r[1]["in_the_file"]["texts"] == {"Title": "HI"} and "#FF0000" in r[1]["in_the_file"]["colors"]
    p, = stage.frames([0.5])
    assert centre(p, (0, 255, 0)) and centre(p, (255, 0, 255)) and not centre(p, (255, 0, 0)) and not centre(p, (0, 0, 255))
    xs = np.nonzero(p[250:300, :, 3] > 128)[1]
    assert xs.max() - xs.min() > 300 and (xs.max() + xs.min()) / 2 == pytest.approx(320, abs=12)
    for bad, says in (({"text": {"Nope": "x"}}, "no text 'Nope'"), ({"colors": {"#123456": "#fff"}}, "#123456"), ({"colors": {"Nix": "#fff"}}, "no layer 'Nix'"), ({"animation": "three"}, "no animation")):
        with pytest.raises(UserError, match=says):
            stage.edit({"op": "lottie", "clip": r[0]["clip"], **bad})


def test_lottie_reads_nothing_but_itself(movie, tmp_path):
    assert lottie.serve(lottie.HOST + "/../../pyproject.toml", b"", []) is None and lottie.serve(lottie.HOST + "/asset/0/x", b"", []) is None
    d = json.loads(movie.read_text())
    d["assets"] = [{"id": "i", "p": "secret.png", "u": "../", "w": 1, "h": 1}]
    (tmp_path / "in").mkdir()
    (tmp_path / "secret.png").write_bytes(b"no")
    (tmp_path / "in" / "a.json").write_text(json.dumps(d))
    assert lottie.load(str(tmp_path / "in" / "a.json"))["assets"][0]["p"] == "secret.png"  # not taken from outside its folder
    (tmp_path / "x.json").write_text('{"hello": 1}')
    assert not lottie.is_lottie(tmp_path / "x.json")


# --------------------------------------------------------------------------- shapes


def outline(t=0.0, **spec):
    s = ShapeSpec.model_validate(spec)
    return shape_outline(s, float(s.w), float(s.h), EvalCtx(t=t, dur=1))[0]


def area(t=0.0, **spec):
    a, _, _, _ = render_shape(ShapeSpec.model_validate(spec), EvalCtx(t=t, dur=1), 1.0)
    return a[..., 3].astype(float).sum() / 255


SQ = {"shape": "rect", "w": 200, "h": 200, "fill": "#FFFFFF"}


def test_merges_cover_the_right_area():
    other = {"shape": "rect", "w": 200, "h": 200}  # moved by half its size: a quarter overlaps
    got = {k: area(**SQ, operators=[{"type": k, "shape": other, "x": 100, "y": 100}]) for k in pathops.MERGE}
    assert got == pytest.approx({"union": 70000, "subtract": 30000, "intersect": 10000, "exclude": 60000}, rel=0.002)
    three = area(**SQ, operators=[{"type": "subtract", "shape": {"shape": "ellipse", "w": 100, "h": 100}}, {"type": "union", "shape": {"shape": "rect", "w": 50, "h": 50}}])
    assert three == pytest.approx(40000 - math.pi * 2500 + 2500, rel=0.002)


def test_offset_and_round_are_measured_in_pixels():
    assert area(**SQ, operators=[{"type": "offset", "amount": 20, "join": "miter"}]) == pytest.approx(240**2, rel=0.002)
    assert area(**SQ, operators=[{"type": "offset", "amount": 20}]) == pytest.approx(200 * 200 + 4 * 200 * 20 + math.pi * 400, rel=0.002)
    assert area(**SQ, operators=[{"type": "offset", "amount": -30}]) == pytest.approx(140**2, rel=0.002)
    assert area(**SQ, operators=[{"type": "round", "amount": 50}]) == pytest.approx(40000 - (4 - math.pi) * 2500, rel=0.002)
    assert area(**SQ, operators=[{"type": "round", "amount": 900}]) == pytest.approx(math.pi * 10000, rel=0.004)  # as round as it gets
    tall = pathops.Ruler(pathops.contours(outline(shape="star", w=200, h=200, operators=[{"type": "round", "amount": 12}]))[0])
    d = np.linspace(0, tall.length, 4000)
    v = np.diff(tall.point(d), axis=0)
    turn = np.abs(np.diff(np.unwrap(np.arctan2(v[:, 1], v[:, 0]))))
    assert turn.max() / (d[1] - d[0]) < 1.25 / 12  # nowhere sharper than the radius


def test_pucker_bloat_zigzag_and_twist():
    box = lambda **o: outline(**SQ, operators=[o]).computeTightBounds()  # noqa: E731
    assert box(type="pucker_bloat", amount=-50).width() == pytest.approx(300, abs=1)
    assert area(**SQ, operators=[{"type": "pucker_bloat", "amount": -50}]) < 40000 < area(**SQ, operators=[{"type": "pucker_bloat", "amount": 40}])
    line = {"shape": "line", "w": 200, "h": 0, "stroke": "#fff", "stroke_width": 2}
    z = outline(**line, operators=[{"type": "zigzag", "amount": 15, "ridges": 9}])
    assert z.computeTightBounds().height() == pytest.approx(30, abs=0.01) and z.countPoints() == 11
    p = pathops.contours(outline(**SQ, operators=[{"type": "twist", "amount": 90}]))[0].c[:, 0] - 100
    r = np.linalg.norm(p, axis=1)
    assert r.max() == pytest.approx(math.hypot(100, 100), abs=0.01) and abs(np.abs(p[r.argmax()]) - 100).max() < 0.01  # the rim stays
    near = p[np.abs(r - 100) < 0.02]  # the middles of the sides
    want = math.radians(90) * (1 - 100 / math.hypot(100, 100))
    off = (np.arctan2(near[:, 1], near[:, 0]) + math.pi / 4) % (math.pi / 2) - math.pi / 4
    assert len(off) >= 4 and off == pytest.approx([want] * len(off), abs=0.025)


def test_morph_meets_both_ends_and_moves_evenly():
    m = lambda k, a=SQ, b=None: area(**a, operators=[{"type": "morph", "shape": b or {"shape": "ellipse"}, "amount": k}])  # noqa: E731
    assert m(0) == pytest.approx(40000, rel=0.001) and m(1) == pytest.approx(math.pi * 10000, rel=0.002)
    steps = [m(k / 10) for k in range(11)]
    assert all(a > b for a, b in zip(steps, steps[1:]))
    ring = {"shape": "ring", "inner": 0.5, "w": 200, "h": 200, "fill": "#fff"}
    assert m(0.5, ring, {"shape": "ellipse"}) == pytest.approx(math.pi * 10000 * (1 - 0.25 / 4), rel=0.01)  # the hole closes


def test_outlines_and_points_as_keyframes(stage):
    a, b = "M0 0 H100 V100 H0 Z", "M0 0 H200 V100 H0 Z"
    path = {"shape": "path", "w": 200, "h": 100, "fill": "#fff", "d": {"kf": [{"t": 0, "v": a}, {"t": 1, "v": b}]}}
    assert [area(t, **path) for t in (0, 0.5, 1)] == pytest.approx([10000, 15000, 20000], rel=0.004)
    tri = {"shape": "path", "w": 100, "h": 100, "fill": "#fff", "points": {"kf": [{"t": 0, "v": [[0, 0], [100, 0], [0, 100]]}, {"t": 1, "v": [[0, 0], [100, 0], [100, 100]]}]}}
    assert area(0.5, **tri) == pytest.approx(5000, rel=0.01)
    c = stage.edit({"op": "add", "shape": "rect", "w": 100, "h": 100, "at": 0, "duration": 2}, {"op": "shape_operator", "clip": "$0", "type": "offset", "join": "miter", "amount": {"from": 0, "to": 50}})[0]["clip"]
    lit = [(f[..., 3] > 128).sum() for f in stage.frames([0, 1, 59 / 30], only={c})]
    assert lit[0] == pytest.approx(100**2, rel=0.01) and lit[1] == pytest.approx(150**2, rel=0.01) and lit[2] > 195**2


def test_shape_clips_merge_where_they_stand(stage):
    r = stage.edit({"op": "add", "shape": "rect", "w": 200, "h": 200, "x": 200, "y": 180, "at": 0, "duration": 2}, {"op": "add", "shape": "rect", "w": 50, "h": 100, "x": 260, "y": 180, "scale": 2, "rotation": 90, "at": 0, "duration": 2})
    a, b = (x["clip"] for x in r)
    p = stage.frames([1], only={a})[0][..., 3] > 128
    q = stage.frames([1], only={b})[0][..., 3] > 128
    stage.edit({"op": "merge_shapes", "clip": a, "others": b, "mode": "subtract"})
    got = stage.frames([1], only={a})[0][..., 3] > 128
    assert (got != (p & ~q)).sum() < 60 and stage.seq.find(b) is None
    with pytest.raises(UserError, match="second shape"):
        stage.edit({"op": "shape_operator", "clip": a, "type": "union"})
        stage.frames([1])


# --------------------------------------------------------------------------- camera


def dot(name, x, z, colour):
    return {"op": "add", "shape": "rect", "w": 40, "h": 40, "x": x, "y": 180, "z": z, "fill": colour, "name": name, "at": 0, "duration": 2}


def test_near_layers_pass_faster_than_far_ones(stage):
    r = stage.edit(dot("far", 320, -1200, "#0000FF"), dot("near", 320, 600, "#FF0000"), {"op": "camera", "x": {"from": 320, "to": 420, "ease": "linear"}, "perspective": 1200})
    f = stage.frames([1.0])[0]  # the camera is 50 px to the right: a layer at z moves by 50 / (1 - z / 1200)
    assert centre(f, (0, 0, 255))[0] == pytest.approx(320 - 25, abs=0.6) and centre(f, (255, 0, 0))[0] == pytest.approx(320 - 100, abs=0.6)
    assert centre(f, (0, 0, 255))[2] == pytest.approx(400, rel=0.05) and centre(f, (255, 0, 0))[2] == pytest.approx(6400, rel=0.03)
    stage.edit({"op": "camera", "depth": False})
    far, near = (centre(stage.frames([1.0], only={q["clip"]})[0], rgb)[0] for q, rgb in zip(r, ((0, 0, 255), (255, 0, 0))))
    assert (far, near) == pytest.approx((270, 270), abs=0.6)  # as before there was depth


def test_a_turned_camera_projects_every_layer(stage):
    stage.edit(dot("left", 120, 0, "#0000FF"), dot("right", 520, 0, "#FF0000"), {"op": "camera", "rotate_y": 30, "perspective": 1000})
    f = stage.frames([1.0])[0]
    for rgb, x in (((0, 0, 255), -200), ((255, 0, 0), 200)):  # turned about the middle, then divided by the distance
        a = math.radians(30)
        assert centre(f, rgb)[0] == pytest.approx(320 + x * math.cos(a) / (1 + x * math.sin(a) / 1000), abs=1.0)
    assert centre(f, (0, 0, 255))[2] > centre(f, (255, 0, 0))[2] * 1.3


def softness(f, box):
    """Width of the edge: share of half-covered pixels against full ones."""
    a = f[box[1] : box[3], box[0] : box[2], 3]
    return ((a > 12) & (a < 243)).sum() / max(1, (a >= 243).sum())


def test_focus_blurs_by_distance(stage):
    w = {"w": 120, "h": 120}
    stage.edit(dot("sharp", 160, 0, "#FF0000") | w, dot("back", 480, -600, "#0000FF") | w, {"op": "camera", "aperture": 60, "focus": 0})
    f = stage.frames([1.0])[0]
    left, right = (0, 0, 320, 360), (320, 0, 640, 360)
    assert softness(f, left) < 0.01 and softness(f, right) > 0.5
    total = f[..., 3][:, 320:].sum() / 255
    assert total == pytest.approx((120 / 1.5) ** 2, rel=0.03)  # blur spreads light, it does not make or lose any
    stage.edit({"op": "focus", "on": "back", "at": 0.5, "duration": 0.5})
    f = stage.frames([1.5])[0]
    assert softness(f, right) < 0.05 and softness(f, left) > 0.2
    small = stage.frames([0.2], width=320)[0]
    big = stage.frames([0.2])[0][::2, ::2]
    assert np.abs(small[..., 3] - big[..., 3]).mean() < 1.5  # the same look at preview size


def test_pinned_tracks_stay_sharp(stage):
    stage.edit(dot("title", 320, -600, "#FF0000") | {"w": 120, "h": 120}, {"op": "camera", "aperture": 60, "rotate_y": 30})
    assert softness(stage.frames([1.0])[0], (0, 0, 640, 360)) > 0.3
    stage.edit({"op": "set_track", "track": stage.seq.tracks[1].id if stage.seq.tracks[1].clips else stage.seq.tracks[0].id, "pinned": True})
    assert softness(stage.frames([1.0])[0], (0, 0, 640, 360)) < 0.02


# --------------------------------------------------------------------------- expressions that read other clips


def test_a_clip_follows_another_by_expression(stage, tmp_path):
    stage.edit(
        dot("lead", 0, 0, "#FF0000") | {"x": {"from": 100, "to": 500, "ease": "linear"}}, dot("tail", 0, 0, "#0000FF") | {"x": {"expr": 'clip("lead").x - 60'}, "y": {"expr": 'clip("lead").y + 100'}},
        dot("turned", 0, 0, "#00FF00") | {"x": {"expr": '640 - clip("tail").x'}, "y": 60, "opacity": {"expr": 'clip("lead").x / 500'}},
    )  # fmt: skip
    for t, f in zip((0, 1, 1.5), stage.frames([0, 1, 1.5])):
        x = 100 + 200 * t
        assert centre(f, (255, 0, 0))[:2] == pytest.approx((x, 180), abs=0.6) and centre(f, (0, 0, 255))[:2] == pytest.approx((x - 60, 280), abs=0.6)
        g = np.nonzero(f[40:80, :, 3])[1] + 0.5
        assert g.mean() == pytest.approx(640 - x + 60, abs=0.6) and f[60, int(g.mean()), 3] == pytest.approx(255 * x / 500, abs=2)
    one = stage.export(tmp_path / "1.mp4")
    stage.edit({"op": "set", "clip": "lead", "name": "lead", "opacity": 0.5})
    assert one["frames_rendered"] == 60 == stage.export(tmp_path / "2.mp4")["frames_rendered"]


def test_a_parent_and_its_animation_count(stage):
    r = stage.edit({"op": "add", "kind": "null", "x": 420, "y": 230, "scale": 2, "at": 0, "duration": 2, "name": "rig"}, dot("kid", 330, 0, "#FF0000"), dot("spy", 0, 0, "#0000FF") | {"x": {"expr": 'clip("kid").x'}, "y": {"expr": 'clip("kid").y + 90'}, "scale": {"expr": 'clip("kid").scale / 2'}})
    stage.edit({"op": "set", "clip": r[1]["clip"], "parent": r[0]["clip"]})
    f = stage.frames([1.0])[0]
    kid, spy = centre(f, (255, 0, 0)), centre(f, (0, 0, 255))
    assert kid[2] == pytest.approx(6400, rel=0.03) and spy[2] == pytest.approx(1600, rel=0.05)
    assert spy[:2] == pytest.approx((kid[0], kid[1] + 90), abs=0.6)


@pytest.mark.parametrize(("expr", "says"), [
    ('clip("b").x', "round in a circle"), ('clip("a").x + 1', "round in a circle"), ('clip("zz").x', "no clip with that name"), ('clip("b").__class__', "used wrongly"),
    ('clip("b").ctx', "used wrongly"), ('clip("b")', "used wrongly"), ('clip(value).x', "used wrongly"), ("(1).real", "not allowed"), ('clip("b").x.real', "not allowed"),
])  # fmt: skip
def test_loops_and_wrong_names_are_explained(stage, expr, says):
    stage.edit(dot("a", 100, 0, "#FF0000"), dot("b", 0, 0, "#0000FF") | {"x": {"expr": 'clip("a").x + 50'}})
    with pytest.raises(UserError, match=says):
        stage.edit({"op": "set", "clip": "a", "x": {"expr": expr}})


# --------------------------------------------------------------------------- particles


def params(**k):
    from framewright.render.particles import SPEC

    return SPEC.defaults() | {"life_random": 0, "speed_random": 0, "spread": 0, "size_random": 0} | k


def test_particles_follow_the_laws_of_motion():
    from framewright.render.particles import state

    go = lambda t, **k: state(params(rate=0, burst=1, speed=400, direction=-45, life=3, **k), 1000, 1000, EvalCtx(t=t, dur=5))  # noqa: E731
    c = 400 * math.sqrt(0.5)
    s = go(1.0, gravity=300, drag=0)
    assert (s["x"][0], s["y"][0]) == pytest.approx((500 + c, 500 - c + 150), abs=0.01)
    s = go(2.0, gravity=300, drag=2)
    e = (1 - math.exp(-4)) / 2
    assert (s["x"][0], s["y"][0]) == pytest.approx((500 + c * e, 500 + (-c - 150) * e + 300), abs=0.01)
    assert len(go(3.1, gravity=0, drag=0)["id"]) == 0


def test_particle_births_and_moving_emitters():
    from framewright.render.particles import state

    s = state(params(rate=100, life=1), 1000, 1000, EvalCtx(t=3, dur=5))
    assert 98 <= len(s["id"]) <= 102
    s = state(params(rate={"expr": "100 if t < 1 else 0"}, life=2), 1000, 1000, EvalCtx(t=2.5, dur=5))
    assert 48 <= len(s["id"]) <= 53  # only what was born between 0.5 and 1 is left
    move = {"kf": [{"t": 0, "v": 0.0}, {"t": 2, "v": 1.0}]}
    s = state(params(rate=200, speed=0, gravity=0, life=1, x=move), 1000, 1000, EvalCtx(t=1.5, dur=2))
    assert s["x"] == pytest.approx((1.5 - s["age"]) * 500, abs=1)  # each stays where the emitter was


def test_the_emitter_draws_the_same_at_any_size_and_in_any_order(stage):
    c = stage.edit({"op": "add", "generator": {"type": "emitter", "params": {"preset": "confetti_cannon", "size": 60}}, "at": 0, "duration": 4})[0]["clip"]
    a = stage.frames([1.0, 2.0, 0.5], only={c})
    b = stage.frames([0.5, 1.0], only={c})
    assert np.array_equal(a[0], b[1]) and np.array_equal(a[2], b[0]) and np.abs(a[0] - a[1]).mean() > 1
    small = stage.frames([1.0], width=320, only={c})[0]
    big = a[0].reshape(180, 2, 320, 2, 4).mean((1, 3))
    assert np.corrcoef(small[..., 3].ravel(), big[..., 3].ravel())[0, 1] > 0.97 and small[..., 3].mean() == pytest.approx(big[..., 3].mean(), rel=0.04)


def test_a_picture_as_particle(stage, tmp_path):
    from PIL import Image

    Image.new("RGBA", (64, 32), (255, 0, 0, 255)).save(tmp_path / "red.png")
    a, = stage.media(tmp_path / "red.png")
    c = stage.edit({"op": "add", "generator": {"type": "emitter", "params": {"rate": 0, "burst": 1, "image": a, "size": 50, "size_random": 0, "size_end": 1, "speed": 0, "gravity": 0, "angle_random": 0, "fade_in": 0, "life": 9}}, "at": 0, "duration": 2})[0]["clip"]
    x, y, n = centre(stage.frames([1.0], only={c})[0], (255, 0, 0))
    assert (x, y) == pytest.approx((320, 180), abs=0.6) and n == pytest.approx(100 * 50, rel=0.05)


# --------------------------------------------------------------------------- burn-ins


def test_timecode_counts_like_a_deck():
    assert [burnin.timecode(n, 29.97, True) for n in (1799, 1800, 17981, 17982, 107892)] == ["00:00:59;29", "00:01:00;02", "00:09:59;29", "00:10:00;00", "01:00:00;00"]
    assert burnin.timecode(90061, 25) == "01:00:02:11" and burnin.timecode(59, 59.94, True) == "00:00:00;59"
    from framewright.interchange.dispatch import parse_tc

    assert all(parse_tc(burnin.timecode(n, 29.97, True), 30) == n for n in range(0, 200000, 997))


def test_burn_in_reads_the_clip_under_it(run, engine, project, tmp_path):
    p, a, b = project
    r = run("edit", project=p, ops=[
        {"op": "add", "asset": a, "src_in": 2, "src_out": 4, "name": "Take 1"}, {"op": "add", "asset": b, "src_in": 1, "src_out": 2},
        {"op": "burn_in", "show": "{timecode}|{frame}|{source_frame}|{source_timecode}|{clip}|{file}", "start": "10:00:00:00"},
    ]).data["results"]  # fmt: skip
    doc = engine.store(p).doc
    c = doc.seq().find(r[2]["clip"])[1]
    say = lambda t: burnin.words(doc, doc.seq(), c, t)  # noqa: E731
    assert say(0.5) == "10:00:00:15|15|75|00:00:02:15|Take 1|v30.mov"
    assert say(2.5) == "10:00:02:15|75|36|00:00:01:12|v24|v24.mov"
    ink = [f[..., :3].astype(int) for f in engine.frames(doc, None, [0.5, 16 / 30], 320, {c.id})]
    assert np.abs(ink[0] - ink[1]).max() > 100  # the digits really change
    one = run("export", project=p, path=str(tmp_path / "1.mp4")).data
    run("edit", project=p, ops=[{"op": "set", "clip": "Take 1", "name": "Take 2"}])
    assert one["frames_rendered"] == 90 and run("export", project=p, path=str(tmp_path / "2.mp4")).data["frames_rendered"] >= 60  # a new name is a new picture
    with pytest.raises(UserError, match="nope"):
        run("edit", project=p, ops=[{"op": "burn_in", "show": "{nope}"}])


def test_every_generator_of_this_file_passes_the_library_check():
    from framewright.dev.sheet import Bench
    from framewright.render.registry import registry

    b = Bench(320, 180)
    for i in ("spectrum_bars", "spectrum_line", "waveform", "oscilloscope", "spectrum_round", "emitter"):
        s = registry().get("generator", i)
        for name in [None, *s.presets]:
            o = b.generator(s, {"preset": name} if name else {}, 0.4)
            assert o[..., :3].std() > 0.5, (i, name)


def test_linked_clips_survive_the_check_and_other_editors(run, tmp_path):
    p = run("project_create", name="linked", format="640x360", fps=30).data["project"]
    run("edit", project=p, ops=[
        {"op": "add", "shape": {"shape": "rect", "w": 60, "h": 60}, "at": 0, "duration": 2, "name": "box", "x": {"from": 100, "to": 300}}, {"op": "add", "color": "#223344", "duration": 2, "track": "v1"},
        {"op": "add", "text": "tag", "size": 40, "at": 0, "duration": 2, "x": {"expr": 'clip("box").x + 1000', "value": 100}},
    ])  # fmt: skip
    said = [i["what"] for i in run("check", project=p).data["issues"]]
    assert any("runs off the canvas" in q for q in said)  # 300 + 1000 is far outside a 640 px picture: the link was followed
    for name in ("a.fcpxml", "a.xml", "a.otio", "a.psd"):
        assert run("interchange", project=p, action="export", path=str(tmp_path / name)).data["path"]
