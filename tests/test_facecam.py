"""Screen and camera recorded together: two files on one clock, and the operation that lays the camera into a corner. The camera itself is
not used here: macOS would ask the person."""

from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from framewright.capture import mac
from framewright.core.errors import UserError
from framewright.core.paths import ffmpeg
from record_help import pixels


def call(engine, tool, args):
    from framewright.server.tools import call as c

    return c(engine, tool, args)


def grey(path: Path, s: float, w: int = 320, h: int = 180, beep: float | None = None):
    """A film whose brightness is its time: 16 + 40 per second. beep: a short sound at that moment."""
    sound = ["-f", "lavfi", "-i", f"sine=f=1000:d={s}:r=48000", "-af", f"volume='between(t,{beep},{beep + 0.05})':eval=frame", "-c:a", "pcm_s16le"] if beep else []
    subprocess.run([ffmpeg(), "-v", "error", "-y", "-f", "lavfi", "-i", f"color=black:s={w}x{h}:r=30:d={s}", *sound, "-vf", "geq=lum='16+40*T':cb=128:cr=128", "-c:v", "libx264", "-qp", "0", str(path)], check=True)
    return path


class Stub:
    say, stopped = "camera", 0

    def __init__(self, zero, ready=0):
        self.zero, self.ready, self.asked = zero, ready, 0

    def begun(self):
        self.asked += 1
        return self.asked > self.ready

    def stop(self):
        self.stopped += 1


def test_recorders_run_until_all_hold_the_same_stretch(monkeypatch):
    t = [100.0]
    monkeypatch.setattr(mac.time, "clock_gettime", lambda _: t[0])
    monkeypatch.setattr(mac.time, "sleep", lambda s: t.__setitem__(0, t[0] + s))
    recs = [Stub(100.2), Stub(101.7, ready=20)]
    at = mac.together(recs, 2.0, lambda f, m: None, lambda: False)  # type: ignore[arg-type]
    assert at == [1.5, 0.0] and t[0] >= 101.7 + 2.0 + 0.2 and all(r.stopped for r in recs)


def test_both_files_begin_at_the_same_moment(tmp_path):
    """The camera started 0.5 s after the screen: 0.5 s of the screen go, picture and sound alike."""
    raw = grey(tmp_path / "raw.mov", 3, beep=1.5)
    size, length = mac._even(raw, tmp_path / "out.mp4", 30, 2.0, True, lambda f, m: None, 0.5)
    f = pixels(tmp_path / "out.mp4", 2, 2)[:, 0, 0, 0].astype(float)
    full = pixels(raw, 2, 2)[:, 0, 0, 0].astype(float)
    assert size == (320, 180) and length == 2.0 and len(f) == 60 and np.abs(f - full[15:75]).max() <= 2
    subprocess.run([ffmpeg(), "-v", "error", "-i", str(tmp_path / "out.mp4"), str(tmp_path / "s.wav")], check=True)
    x, sr = sf.read(tmp_path / "s.wav")
    x = x if x.ndim == 1 else x.mean(1)
    assert abs(np.argmax(np.abs(x) > 0.02) / sr - 1.0) < 0.03 and abs(len(x) / sr - 2.0) < 0.05


@pytest.fixture
def pair(engine, tmp_path):
    p = call(engine, "project_create", {"name": "face", "format": "16:9", "fps": 30}).data["project"]
    files = [grey(tmp_path / "screen.mp4", 4), grey(tmp_path / "camera.mov", 4, 240, 180, beep=1.0)]
    a, b = (q.split()[0] if isinstance(q, str) else q["id"] for q in call(engine, "media_import", {"project": p, "paths": [str(f) for f in files]}).data["assets"])
    with engine.store(p).edit("pair") as doc:
        doc.assets[a].info["beside"] = b
    return p, a, b


def test_the_camera_lies_in_a_corner_and_keeps_step_after_cuts(engine, pair):
    p, a, b = pair
    call(engine, "edit", {"project": p, "ops": [{"op": "add", "asset": a, "src_in": 0.5, "src_out": 1.5}, {"op": "add", "asset": a, "src_in": 2.5, "src_out": 3.5}]})
    r = call(engine, "edit", {"project": p, "ops": [{"op": "facecam", "screen": a, "border": 0}]}).data
    seq = engine.store(p).doc.seq(None)
    cams = [c for t in seq.tracks for c in t.clips if c.asset == b]
    assert [(c.start, c.src_in, c.duration) for c in cams] == [(0.0, 0.5, 1.0), (1.0, 2.5, 1.0)], r
    x, y, w, h = 1920 - 54 - 324, 1080 - 54 - 324, 324, 324
    im = engine.frames(engine.store(p).doc, seq.id, [0.5, 1.5], 1920)
    for f, t in zip(im, (1.0, 3.0), strict=True):
        middle, screen = f[y + h // 2, x + w // 2, :3].astype(int), f[300, 300, :3].astype(int)
        assert np.abs(middle - screen).max() <= 3 and abs(int(screen[0]) - (40 * t) * 255 / 219) < 6  # the same moment in both
    assert np.abs(im[0][y + 3, x + 3, :3].astype(int) - im[0][300, 300, :3]).max() < 40  # round: its corner shows the screen
    assert cams[0].group and cams[0].group == next(c for t in seq.tracks for c in t.clips if c.asset == a).group
    call(engine, "edit", {"project": p, "ops": [{"op": "facecam", "screen": a, "position": "top_left", "shape": "rounded", "size": 0.4, "mirror": True}]})
    again = [c for t in engine.store(p).doc.seq(None).tracks for c in t.clips if c.asset == b]
    assert len(again) == 2 and all(c.transform.flip_h for c in again)  # placed anew, not twice


def test_one_operation_on_an_empty_timeline(engine, pair):
    p, a, b = pair
    call(engine, "edit", {"project": p, "ops": [{"op": "facecam", "screen": a}]})
    seq = engine.store(p).doc.seq(None)
    assert [[c.asset for c in t.clips] for t in seq.tracks if t.type == "video" and t.clips] == [[a], [b]]
    with pytest.raises(UserError, match="No camera"):
        call(engine, "edit", {"project": p, "ops": [{"op": "facecam", "screen": b, "at": 5}]})
