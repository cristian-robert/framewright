"""Vision and enhancement tools. Tests that load downloaded models run only with FRAMEWRIGHT_MODEL_TESTS=1."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from conftest import frames_of, ticks_of
from framewright.ai import registry as reg
from framewright.ai import tools_enhance, tools_vision  # noqa: F401 - registers
from framewright.ai._vision_io import Sink, Source
from framewright.core.errors import UserError
from framewright.core.paths import REPO
from framewright.media.probe import probe
from framewright.media.shown import bare

heavy = pytest.mark.skipif(not os.environ.get("FRAMEWRIGHT_MODEL_TESTS"), reason="set FRAMEWRIGHT_MODEL_TESTS=1 to load models")
helper = pytest.mark.skipif(not (REPO / "bin" / "fw-vision").exists(), reason="bin/fw-vision is not built")
SAMPLES = REPO / "samples"
footage = pytest.mark.skipif(not (SAMPLES / "tos_a.mov").exists(), reason="sample footage is missing")
W, H = 640, 360


def plain(path: Any) -> Any:
    return bare(probe(path), "a test")


def use(tool: str, path: Any, out: Path, analysis: dict[str, Any] | None = None, transcript: dict[str, Any] | None = None, **p: Any) -> reg.Result:
    t = reg.get(tool)
    r = t.fn(reg.Job(out / tool, analysis=analysis or {}, transcript=transcript), plain(path), reg.check_params(t, p))
    json.dumps([r.data, r.sidecar, r.tracks])  # everything goes into JSON files
    return r


def write(path: Path, frames: list[np.ndarray], fps: int = 24) -> Path:
    import av

    with av.open(str(path), "w") as c:
        v = c.add_stream("libx264", rate=fps)
        cc = v.codec_context
        cc.width, cc.height, cc.pix_fmt = frames[0].shape[1], frames[0].shape[0], "yuv420p"
        cc.options = {"crf": "14"}
        for f in frames:
            for p in v.encode(av.VideoFrame.from_ndarray(np.ascontiguousarray(f), format="bgr24")):
                c.mux(p)
        for p in v.encode(None):
            c.mux(p)
    return path


def texture(w: int, h: int, seed: int = 0) -> np.ndarray:
    """A picture with detail at every scale."""
    import cv2

    rng = np.random.default_rng(seed)
    a = np.zeros((h, w, 3), np.float32)
    for k in (4, 8, 16, 32, 64):
        a += cv2.resize(rng.random((h // k + 2, w // k + 2, 3), np.float32), (w, h), interpolation=cv2.INTER_CUBIC) * k**0.5
    a = (a - a.min()) / (a.max() - a.min())
    return (a * 255).astype(np.uint8)


# --------------------------------------------------------------------------- contract


def test_importing_the_tools_is_light():
    code = "import sys; from framewright.ai import tools_vision, tools_enhance; print([m for m in ('cv2', 'av', 'onnxruntime', 'scipy', 'mlx', 'torch') if m in sys.modules])"
    assert subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout.strip() == "[]"


def test_all_tools_are_registered():
    want = "remove_background segment_object track detect_faces active_speaker reframe_path saliency best_frames stabilize depth interpolate_frames upscale denoise_video motion_blur deflicker deinterlace inpaint ocr find_text index_visual search_visual describe_shots color_stats face_parts detect_cursor"
    have = reg.tools()
    assert [t for t in want.split() if t not in have] == []
    assert all(have[t].desc and have[t].category for t in want.split())


# --------------------------------------------------------------------------- timing


@pytest.mark.parametrize("name", ["v24", "v2997"])
def test_processed_video_keeps_every_frame_and_the_sound(media: dict[str, Path], tmp_path: Path, name: str):
    src = Source(plain(media[name]))
    out = str(tmp_path / "copy.mov")
    with Sink(out, src, audio=True) as s:
        for f in src.frames(fmt="yuv"):
            s.write(f.img, f.pts, f.dur)
    assert frames_of(out) == frames_of(str(media[name]))
    assert Source(plain(out)).times()[:50] == src.times()[:50]
    assert probe(out).duration == pytest.approx(probe(media[name]).duration, abs=0.002)
    assert ticks_of(out) == pytest.approx(ticks_of(str(media[name])), abs=0.003)


def test_matte_of_a_part_has_the_full_length(media: dict[str, Path], tmp_path: Path):
    src = Source(plain(media["v24"]))
    white = np.ones((src.h, src.w), np.float32)
    path = tools_vision.write_matte(reg.Job(tmp_path), src, "m.mov", ((f, white) for f in src.frames(2.0, 3.0, "gray")), 2.0, 3.0)
    got = [(f.t, f.img.mean()) for f in Source(plain(path)).frames(fmt="gray")]
    assert len(got) == len(src.times())
    assert all((v > 250) == (2.0 - 1e-3 <= t < 3.0 - 1e-3) for t, v in got)


def test_backwards_is_the_reverse_of_forwards(media: dict[str, Path]):
    src = Source(plain(media["v24"]))
    a = [f.pts for f in src.frames(1.0, 3.0, "gray", (64, 36))]
    b = [f.pts for f in src.backwards(1.0, 3.0, "gray", (64, 36), chunk=7)]
    assert a == b[::-1] and len(a) == 48


@helper
def test_interpolation_doubles_the_frames(media: dict[str, Path], tmp_path: Path):
    r = use("interpolate_frames", media["v24"], tmp_path, factor=2)
    a = probe(r.assets[0].path)
    assert a.fps == 48 and a.duration == pytest.approx(6, abs=0.03)
    # every original frame is still there, untouched, at its own time
    assert frames_of(r.assets[0].path)[::2] == list(range(144))


# --------------------------------------------------------------------------- cuts


def test_cuts_near_the_ends_count_and_flashes_do_not(tmp_path: Path):
    a, b, c = texture(W, H, 11) // 2, 255 - texture(W, H, 12) // 2, texture(W, H, 13) // 2
    drift = lambda im, i: np.roll(im, i, 1)  # noqa: E731
    flash = 255 - drift(b, 20)
    # 3 frames, a cut, 40 frames with a flash of 1 and one of 4 frames, a cut, 2 last frames
    frames = [drift(a, i) for i in range(3)] + [drift(b, i) for i in range(40)] + [drift(c, i) for i in range(2)]
    frames[18] = flash
    frames[28:32] = [flash] * 4
    v = write(tmp_path / "ends.mov", frames)
    assert use("scene_detect", v, tmp_path).data["cuts"] == [0.125, 1.792]
    # one frame at the very end is a shot too
    v = write(tmp_path / "last.mov", [drift(a, i) for i in range(20)] + [b])
    r = use("scene_detect", v, tmp_path)
    assert r.data == {"cuts": [0.833], "shots": 2}


def test_every_tool_uses_the_same_cuts(tmp_path: Path):
    from framewright.ai._vision_util import CUTS_V, Cuts, cuts_of, shots_of

    v = write(tmp_path / "two.mov", [texture(W, H, 1)] * 5 + [texture(W, H, 2)] * 19)
    a = plain(v)
    old = {"cuts": [0.5], "shots": [{"start": 0, "end": 0.5}, {"start": 0.5, "end": 1}]}
    assert cuts_of(reg.Job(tmp_path, analysis={"scene_detect": old}), a) == pytest.approx([5 / 24])  # from before the fix: not trusted
    assert cuts_of(reg.Job(tmp_path, analysis={"scene_detect": old | {"v": CUTS_V}}), a) == [0.5]
    assert shots_of(reg.Job(tmp_path), a) == [pytest.approx((0, 5 / 24)), pytest.approx((5 / 24, 1))]
    c = Cuts([0.208, 0.5])
    assert [c.push(t / 24) for t in range(14)] == [t in (5, 12) for t in range(14)]
    c = Cuts([0.208, 0.5])
    assert [c.push(t / 24) for t in range(13, 2, -1)] == [t in (11, 4) for t in range(13, 2, -1)]


@footage
@pytest.mark.parametrize(
    ("clip", "cuts"),
    [
        # each of these was checked by eye; the holograms at 22.0 (a) and 26.0-27.2 (b) are effects inside one shot
        ("tos_a.mov", [15.25, 17.083, 20.625, 24.792, 26.125, 28.667, 31.667, 39.458, 44.917]),
        ("tos_b.mov", [0.167, 2.5, 9.0, 10.417, 14.042, 19.083, 21.875, 25.0, 28.792]),
    ],
)
def test_cuts_on_footage(tmp_path: Path, clip: str, cuts: list[float]):
    from framewright.ai._vision_util import shots_of

    r = use("scene_detect", SAMPLES / clip, tmp_path)
    assert r.data["cuts"] == pytest.approx(cuts, abs=0.002)
    assert [s[0] for s in shots_of(reg.Job(tmp_path), plain(SAMPLES / clip))] == pytest.approx([0, *cuts], abs=0.002)


@heavy
@helper
@footage
def test_short_first_shot_reaches_the_other_tools(tmp_path: Path):
    src = Source(plain(SAMPLES / "tos_b.mov"))
    v = write(tmp_path / "start.mov", [f.img for f in src.frames(0, 1, "bgr24")])
    for tool in ("describe_shots", "reframe_path"):
        shots = use(tool, v, tmp_path).sidecar["shots"]
        assert [round(q["start"], 2) for q in shots] == [0, 0.17], tool


# --------------------------------------------------------------------------- speakers


def talking(lines: list[tuple[float, float, str, str]], readable: bool = True) -> tuple[dict[str, Any], dict[str, Any]]:
    """A face analysis and a transcript for lines of (start, end, voice label, face whose lips move)."""
    t = np.arange(0, lines[-1][1] + 0.5, 1 / 12)
    faces = []
    for k in ("face1", "face2"):
        on = np.array([any(a <= x <= b and who == k for a, b, _, who in lines) for x in t])
        lips = np.where(on, 0.17, 0.05) if readable else np.full(len(t), 0.09)
        faces.append({"id": k, "samples": [{"t": float(x), "talk": float(m) * 0.8, "lips_move": float(m), "yaw": 0.0} for x, m in zip(t, lips)]})
    words = [{"t0": a + (b - a) * i / 4, "t1": a + (b - a) * (i + 0.9) / 4, "text": w, "speaker": v} for a, b, v, _ in lines for i, w in enumerate(("one", "two", "three", "four."))]
    return {"faces": faces, "times": t.tolist(), "cuts": []}, {"words": words}


def test_lips_outvote_a_wrong_speaker_label():
    from types import SimpleNamespace

    from framewright.ai._vision_reframe import speakers

    asset: Any = SimpleNamespace(duration=30.0)
    lines = [(0, 3, "S1", "face1"), (3.2, 7, "S2", "face2"), (7.2, 9, "S2", "face1"), (9.5, 12, "S1", "face1"), (12.5, 15, "S2", "face2")]
    side, tx = talking(lines)
    r, voices = speakers(side, asset, tx)
    assert [(round(q["start"], 1), q["face"]) for q in r] == [(a, who) for a, _, _, who in lines]
    assert voices["S1"]["face"] == "face1" and voices["S2"]["face"] == "face2"
    assert all(0.5 < q["confidence"] <= 0.95 for q in r)
    assert r[2]["confidence"] < r[3]["confidence"]  # label and lips disagree: less certain than where they agree


def test_labels_help_where_lips_cannot_be_read():
    from types import SimpleNamespace

    from framewright.ai._vision_reframe import speakers

    asset: Any = SimpleNamespace(duration=30.0)
    lines = [(0, 3, "S1", "face1"), (3.2, 6, "S2", "face2"), (6.5, 9, "S1", "face1"), (9.5, 12, "S2", "face2")]
    side, tx = talking(lines)
    for f in side["faces"]:
        for s in f["samples"]:
            if s["t"] > 9.3:
                s["talk"], s["lips_move"], s["yaw"] = 0.08, 0.1, 1.2
    r, _ = speakers(side, asset, tx)
    assert r[-1]["face"] == "face2" and r[-1]["confidence"] < 0.6 < r[0]["confidence"]
    # nothing to go on at all: no confident claim
    side, tx = talking(lines, readable=False)
    assert max(q["confidence"] for q in speakers(side, asset, tx)[0]) < 0.6


def test_two_voices_do_not_share_a_face_without_need():
    from framewright.ai._vision_reframe import match_voices

    r = match_voices({"S1": ({"a": 5.0, "b": 0.5}, 6.0), "S2": ({"a": 1.6, "b": 1.5}, 3.4)})
    assert (r["S1"]["face"], r["S2"]["face"]) == ("a", "b")
    r = match_voices({"S1": ({"a": 5.0, "b": 0.5}, 6.0), "S2": ({"a": 3.0, "b": 0.2}, 3.4)})  # one person under two labels
    assert (r["S1"]["face"], r["S2"]["face"]) == ("a", "a")


@helper
@footage
def test_faces_come_out_the_same_every_time():
    from framewright.ai import _vision_faces as F

    src = Source(plain(SAMPLES / "tos_b.mov"))
    frames = [f.img for f in src.frames(10.4, 11.4, "bgra", src.fit(1920), 1 / 12)]
    first = [F.look(i) for i in frames]
    assert max(len(q) for q in first) == 2
    for _ in range(2):
        assert [F.look(i) for i in frames] == first


# what the diarizer really returns: "I'm not freaked out" is the man's line, labelled with the woman's voice
SPEECH = [
    (2.27, 5.1, "S1", "You have your robotics and I just want to be awesome in space."),
    (5.41, 9.42, "S2", "Why don't you just admit that you're freaked out by my robot hand?"),
    (9.59, 11.39, "S2", "I- I'm not freaked out by it's..."),
    (12.61, 14.3, "S1", "Alright, fine. I'm freaked out."),
]


@helper
@footage
@pytest.mark.parametrize("label", ["S2", "S1", None])
def test_the_man_speaks_from_9_6_seconds(tmp_path_factory: pytest.TempPathFactory, label: str | None):
    clip = SAMPLES / "tos_a.mov"
    keep = tmp_path_factory.getbasetemp() / "tos_a.faces.json"
    if not keep.exists():
        side = use("detect_faces", clip, keep.parent, identify=False, start=2.2, end=14.5).sidecar
        keep.write_text(json.dumps(side | {"whole": True}))
    side = json.loads(keep.read_text())
    man, woman = (max(side["faces"], key=lambda f: sum(lo < s["box"][0] < hi for s in f["samples"]))["id"] for lo, hi in ((0.25, 0.42), (0.45, 0.68)))
    words = []
    for a, b, v, text in SPEECH:
        ws = text.split()
        spk = None if label is None else label if a == 9.59 else v
        words += [{"t0": a + (b - a) * i / len(ws), "t1": a + (b - a) * (i + 1) / len(ws), "text": w, "speaker": spk} for i, w in enumerate(ws)]
    r = use("active_speaker", clip, keep.parent, {"detect_faces": side}, {"words": words})
    at = lambda t: next((q for q in r.data["ranges"] if q["start"] <= t < q["end"]), None)  # noqa: E731
    for t, who in ((3, man), (4.8, man), (6, woman), (8, woman), (9.2, woman), (9.8, man), (10.5, man), (11.2, man), (13, man)):
        q = at(t)
        assert q and q["face"] == who, (t, q)
    assert all(q["confidence"] < 0.96 for q in r.data["ranges"])
    assert at(10.5)["confidence"] < 0.8  # both in profile
    assert ("label_conflicts" in r.data) == (label == "S2")
    if label == "S2":  # the crop goes by the same decision
        shots = use("reframe_path", clip, keep.parent, {"detect_faces": side}, {"words": words}, subject="speaker").sidecar["shots"]
        by = lambda t: next(q["follows"] for q in shots if q["start"] <= t < q["end"])  # noqa: E731
        assert [by(t) for t in (4, 7, 10.5, 13)] == [man, woman, man, man]


# --------------------------------------------------------------------------- tracking and stabilising


def test_planar_and_point_tracking_are_subpixel(tmp_path: Path):
    import cv2

    bg, card = texture(W, H, 1), texture(240, 160, 2)
    quad0 = np.array([[200, 100], [440, 100], [440, 260], [200, 260]], np.float32)
    frames, truth = [], []
    for i in range(30):
        a = np.radians(8 * np.sin(i / 6))
        s = 1 + 0.01 * i
        c = quad0.mean(0)
        q = (quad0 - c) @ (np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]], np.float32) * s) + c + [2.3 * i - 30, 12 * np.sin(i / 5)]
        q[1] += [0.4 * i, -0.3 * i]
        q = q.astype(np.float32)
        truth.append(q)
        m = cv2.getPerspectiveTransform(np.array([[0, 0], [240, 0], [240, 160], [0, 160]], np.float32), q)
        k = cv2.warpPerspective(np.ones((160, 240), np.float32), m, (W, H))[..., None]
        frames.append((cv2.warpPerspective(card, m, (W, H), flags=cv2.INTER_CUBIC) * k + bg * (1 - k)).astype(np.uint8))
    v = write(tmp_path / "card.mov", frames)
    r = use("track", v, tmp_path, mode="planar", t=0.5, corners=(truth[12] / [W, H]).tolist())
    got = np.array(r.tracks[0]["corners"]) * [W, H]
    assert got.shape == (30, 4, 2) and r.data["lost"] == []
    assert np.linalg.norm(got - np.array(truth), axis=2).mean() < 0.35
    p = truth[12].mean(0)
    r = use("track", v, tmp_path, t=0.5, point=(p / [W, H]).tolist(), size=0.08)
    t = r.tracks[0]
    m = [cv2.perspectiveTransform(np.array([[p]], np.float32), cv2.getPerspectiveTransform(truth[12], q))[0, 0] for q in truth]
    assert len(t["t"]) == 30 and np.linalg.norm(np.stack([np.array(t["x"]) * W, np.array(t["y"]) * H], 1) - m, axis=1).max() < 0.5


def test_tracking_refuses_pixels_and_flat_areas(tmp_path: Path):
    v = write(tmp_path / "flat.mov", [np.full((H, W, 3), 128, np.uint8)] * 6)
    with pytest.raises(UserError, match="0..1"):
        use("track", v, tmp_path, point=[320, 180])
    with pytest.raises(UserError, match="nothing to hold on to"):
        use("track", v, tmp_path, point=[0.5, 0.5])
    with pytest.raises(UserError, match="not a range"):
        use("track", v, tmp_path, point=[0.5, 0.5], start=9)


def test_stabilize_removes_shake(tmp_path: Path):
    from scipy.ndimage import gaussian_filter1d

    from framewright.ai import _vision_stab as st

    big = texture(W + 160, H + 160, 3)
    rng = np.random.default_rng(5)
    dx, dy = (gaussian_filter1d(rng.normal(size=60), 1.5) * 18 for _ in range(2))
    import cv2

    frames = [cv2.warpAffine(big, np.array([[1, 0, -80 + dx[i]], [0, 1, -80 + dy[i]]]), (W, H), flags=cv2.INTER_CUBIC) for i in range(60)]
    v = write(tmp_path / "shaky.mov", frames)

    def shake(path: Any) -> float:
        shots, (w, h) = st.analyse(Source(plain(path)), 0, None, False, [], lambda i: None)
        assert len(shots) == 1
        return st.jitter(np.cumsum(np.array(shots[0].steps), 0), 24, w, h)

    r = use("stabilize", v, tmp_path)
    assert shake(r.assets[0].path) < 0.2 * shake(v)
    assert r.data["max_zoom_used"] <= 1.23 and r.data["frames"] == 60


# --------------------------------------------------------------------------- reframing


def test_camera_plan_rests_and_glides():
    from framewright.ai._vision_reframe import camera, plan

    t = np.arange(0, 10, 0.1)
    still = 0.4 + 0.01 * np.sin(t * 5)
    assert len(plan(t, still, np.ones(len(t)), 0.03, 0.1, 1.5)) == 1
    walk = np.interp(t, [0, 3, 6, 10], [0.3, 0.3, 0.7, 0.7])
    keys = plan(t, walk, np.ones(len(t)), 0.04, 0.4, 1.5)
    assert 2 <= len(keys) <= 6
    cam = camera(t, [[a, x, 0.5, 1.0] for a, x in keys])[:, 0]
    assert np.abs(cam - walk).max() < 0.1 and np.abs(np.diff(cam)).max() / 0.1 < 0.4


def test_reframe_follows_a_given_track(media: dict[str, Path], tmp_path: Path):
    r = use("reframe_path", media["v24"], tmp_path, aspect="1:1", cuts="none", track={"t": [0, 6], "x": [0.3, 0.3], "y": [0.5, 0.5]})
    assert r.data["keyframes"] == [[0.0, 0.3, 0.5, 1.0]]
    with pytest.raises(UserError, match="W:H"):
        use("reframe_path", media["v24"], tmp_path, aspect="tall")


# --------------------------------------------------------------------------- pictures


def test_color_stats_tell_warm_from_cold(tmp_path: Path):
    import cv2

    base = texture(320, 200, 7).astype(np.float32)
    for name, gain in (("warm", (0.8, 1, 1.15)), ("cold", (1.15, 1, 0.8))):
        cv2.imwrite(str(tmp_path / f"{name}.png"), np.clip(base * np.array(gain, np.float32), 0, 255).astype(np.uint8))
    a, b = (use("color_stats", tmp_path / f"{n}.png", tmp_path).data["oklab_mean"] for n in ("warm", "cold"))
    assert a[2] > b[2] + 0.02 and abs(a[0] - b[0]) < 0.05


def test_deflicker_evens_brightness(tmp_path: Path):
    a = texture(W, H, 8).astype(np.float32) * 0.6 + 40
    v = write(tmp_path / "pulse.mov", [np.clip(a + 12 * np.sin(i * 1.9), 0, 255).astype(np.uint8) for i in range(40)])
    r = use("deflicker", v, tmp_path)
    means = [f.img.mean() for f in Source(plain(r.assets[0].path)).frames(fmt="gray")]
    assert np.std(means[4:-4]) < 1.2 and len(means) == 40


@helper
def test_ocr_reads_romanian(tmp_path: Path):
    from PIL import Image, ImageDraw, ImageFont

    im = Image.new("RGB", (900, 260), "white")
    ImageDraw.Draw(im).text((40, 80), "Bună ziua și mulțumesc", fill="black", font=ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial.ttf", 64))
    im.save(tmp_path / "ro.png")
    assert "Bună ziua" in use("ocr", tmp_path / "ro.png", tmp_path, languages=["ro"]).data["text"]
    m = use("find_text", tmp_path / "ro.png", tmp_path, query="multumesc", languages=["ro"]).data["matches"]
    assert m and m[0]["center"][0] > 0.55
    with pytest.raises(UserError, match="Available"):
        use("ocr", tmp_path / "ro.png", tmp_path, languages=["xx"])


@helper
def test_pointer_and_clicks(tmp_path: Path):
    import cv2

    arrow = (np.array([[0, 0], [0, 17], [4, 13], [7, 20], [10, 19], [7, 12], [12, 12]]) * 1.4).astype(np.int32)
    frames = []
    for i in range(75):
        im = np.full((720, 1280, 3), 240, np.uint8)
        cv2.rectangle(im, (100, 100), (400, 180), (200, 120, 40) if i < 50 else (60, 170, 60), -1)
        if i >= 50:
            cv2.rectangle(im, (600, 200), (1100, 600), (255, 255, 255), -1)
        x, y = np.interp(i, [0, 30, 74], [900, 250, 250]), np.interp(i, [0, 30, 74], [600, 140, 140])
        cv2.fillPoly(im, [(arrow + [int(x), int(y)]).astype(np.int32)], (0, 0, 0))
        frames.append(im)
    r = use("detect_cursor", write(tmp_path / "screen.mov", frames, 30), tmp_path)
    assert r.data["count"] == 1 and r.data["clicks"][0]["t"] == pytest.approx(50 / 30, abs=0.08)
    assert abs(r.data["clicks"][0]["x"] * 1280 - 250) < 10


# --------------------------------------------------------------------------- real footage


@helper
@footage
def test_person_matte_on_footage(tmp_path: Path):
    r = use("remove_background", SAMPLES / "tos_b.mov", tmp_path, start=22.0, end=22.4)
    m = Source(plain(r.assets[0].path))
    src = Source(plain(SAMPLES / "tos_b.mov"))
    assert m.times() == src.times() and r.assets[0].role == "matte"
    a = m.one(22.2, "gray") / 255
    assert a[250, 850] > 0.97 and a[60, 1200] < 0.03  # her cheek, the trees
    assert 0.25 < a.mean() < 0.6 and m.one(5.0, "gray").max() < 3


@helper
@footage
def test_faces_on_footage(tmp_path: Path):
    r = use("detect_faces", SAMPLES / "face.jpg", tmp_path)
    f = r.data["faces"][0]
    assert r.data["count"] >= 1 and f["box"][0] < 0.55 < f["box"][2] and f["eyes_open"] > 0.15
    assert {"left_eye", "right_eye", "outer_lips"} <= set(r.sidecar["faces"][0]["landmarks"])


@heavy
@helper
@footage
def test_same_person_after_a_cut(tmp_path: Path):
    r = use("detect_faces", SAMPLES / "tos_b.mov", tmp_path, start=0, end=25, rate=6)
    woman = max(r.sidecar["faces"], key=lambda f: sum(1 for s in f["segments"] if s[0] < 1 or 21.5 < s[0] < 22.5))
    assert any(s[0] < 1 for s in woman["segments"]) and any(21.5 < s[0] < 22.5 for s in woman["segments"])


@heavy
@helper
@footage
def test_segment_and_remove_an_object(tmp_path: Path):
    box = [0.55, 0.13, 0.72, 1.0]
    r = use("segment_object", SAMPLES / "tos_a.mov", tmp_path, t=6, box=box, start=5.8, end=6.2)
    a = Source(plain(r.assets[0].path)).one(6.0, "gray") / 255
    assert a[230, 800] > 0.9 and a[230, 470] < 0.05 and len(r.tracks[0]["t"]) == 10
    v = use("inpaint", SAMPLES / "tos_a.mov", tmp_path, mask=r.assets[0].path, start=5.8, end=6.2)
    x, y = (Source(plain(p)).one(6.0, "gray").astype(float) for p in (SAMPLES / "tos_a.mov", v.assets[0].path))
    assert np.abs(x - y)[:, :500].mean() < 1.0  # untouched apart from encoding
    assert np.abs(x - y)[200:260, 780:830].mean() > 25  # the jacket is gone


@heavy
@helper
@footage
def test_depth_puts_people_in_front(tmp_path: Path):
    r = use("depth", SAMPLES / "tos_a.mov", tmp_path, start=6, end=6.3)
    d = Source(plain(r.assets[0].path)).one(6.1, "gray") / 255
    assert d[200, 460] > d[60, 250] + 0.2 and r.assets[0].role == "depth"


@heavy
@footage
def test_search_by_description(tmp_path: Path):
    idx = use("index_visual", SAMPLES / "tos_a.mov", tmp_path, every=2)
    find = lambda q: use("search_visual", SAMPLES / "tos_a.mov", tmp_path, {"index_visual": idx.sidecar}, query=q).data  # noqa: E731
    d = find("a brain on a plate")
    assert 31 <= d["matches"][0]["best"] <= 39.5 and d["matches"][0]["score"] > 0.6 and "note" not in d
    # other languages rank correctly, but their scores are lower and are flagged
    assert find("doi oameni pe un pod")["matches"][0]["best"] <= 15.5
    assert "note" in find("a cat sleeping on a sofa")


@heavy
@helper
@footage
def test_face_parts_and_upscale(tmp_path: Path):
    import cv2

    r = use("face_parts", SAMPLES / "face.jpg", tmp_path, parts=["skin", "hair"])
    skin, hair = (cv2.imread(a.path, 0) / 255 for a in r.assets)
    assert skin[250, 850] > 0.8 and hair[250, 850] < 0.1 and hair[80, 1020] > 0.6
    small = tmp_path / "small.png"
    cv2.imwrite(str(small), cv2.resize(cv2.imread(str(SAMPLES / "face.jpg")), (320, 134), interpolation=cv2.INTER_AREA))
    a = probe(use("upscale", small, tmp_path, factor=4).assets[0].path)
    assert (a.width, a.height) == (1280, 536)
