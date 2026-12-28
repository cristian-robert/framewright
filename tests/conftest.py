import atexit
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pytest

_home = tempfile.mkdtemp(prefix="fw-test-")
if not os.environ.get("FRAMEWRIGHT_TEST_KEEP"):  # to look at what a test made
    atexit.register(shutil.rmtree, _home, ignore_errors=True)
os.environ["FRAMEWRIGHT_HOME"] = os.environ.get("FRAMEWRIGHT_TEST_HOME", _home)
os.environ.setdefault("FRAMEWRIGHT_MODELS", str(Path("~/Framewright/models").expanduser()))

# no test reaches ElevenLabs or the Keychain, whatever it does
os.environ.pop("ELEVENLABS_API_KEY", None)
os.environ["ELEVENLABS_BASE_URL"] = "http://127.0.0.1:9"

from framewright.core import keys  # noqa: E402
from framewright.core.paths import ffmpeg  # noqa: E402

keys.SECURITY = "/nowhere/security"

W, H, BITS = 320, 180, 12


def barcode(n: int) -> np.ndarray:
    """A frame that carries its own number as 12 black/white blocks."""
    a = np.full((H, W, 3), 90, np.uint8)
    bw = W // BITS
    for b in range(BITS):
        a[40:140, b * bw : (b + 1) * bw] = 235 if (n >> b) & 1 else 20
    return a


def read_barcode(a: np.ndarray) -> int:
    h, w = a.shape[:2]
    g = a[int(h * 0.35) : int(h * 0.65)].astype(np.float32)
    g = g.mean(2) if g.ndim == 3 else g
    bw = w / BITS
    return sum(int(g[:, int((b + 0.3) * bw) : int((b + 0.7) * bw)].mean() > 128) << b for b in range(BITS))


def make_video(path: Path, fps: str, seconds: float, codec: list[str] | None = None) -> Path:
    num = eval(fps)  # noqa: S307 - literal rate from the test
    n = round(seconds * num)
    sr = 48000
    t = np.arange(int(n / num * sr)) / sr
    x = np.zeros_like(t, np.float32)
    for s in range(int(seconds)):  # a 1 kHz tick at every whole second, 20 ms long
        i = int(s * sr)
        x[i : i + 960] = 0.7 * np.sin(2 * np.pi * 1000 * t[:960])
    wav = path.with_suffix(".f32")
    x.tofile(wav)
    p = subprocess.Popen(
        [ffmpeg(), "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", fps, "-i", "-", "-f", "f32le", "-ar", str(sr), "-ac", "1", "-i", str(wav), *(codec or ["-c:v", "libx264", "-g", "40", "-bf", "2", "-crf", "12", "-pix_fmt", "yuv420p"]), "-c:a", "pcm_s16le" if path.suffix == ".mov" else "aac", "-b:a", "192k", str(path)],
        stdin=subprocess.PIPE,
    )  # fmt: skip
    assert p.stdin
    for i in range(n):
        p.stdin.write(barcode(i).tobytes())
    p.stdin.close()
    assert p.wait() == 0
    wav.unlink()
    return path


@pytest.fixture(scope="session")
def media(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    d = tmp_path_factory.mktemp("media")
    return {"v30": make_video(d / "v30.mov", "30", 10), "v24": make_video(d / "v24.mov", "24", 6), "v2997": make_video(d / "v2997.mp4", "30000/1001", 6)}


@pytest.fixture(scope="session")
def engine():
    from framewright.server.engine import Engine

    return Engine()


@pytest.fixture
def run(engine):
    from framewright.server.tools import call

    def go(tool_: str, /, **args):
        return call(engine, tool_, args)

    return go


@pytest.fixture
def project(run, media, request):
    p = run("project_create", name=request.node.name[:40], format=f"{W}x{H}", fps=30).data["project"]
    ids = run("media_import", project=p, paths=[str(media["v30"]), str(media["v24"])]).data["assets"]
    return p, ids[0].split()[0], ids[1].split()[0]


@pytest.fixture
def keychain(tmp_path, monkeypatch):
    """An empty stand-in Keychain; the folder holds what is in it and how it was called."""
    from standin_eleven import keychain as make

    d = tmp_path / "keychain"
    d.mkdir()
    monkeypatch.setattr(keys, "SECURITY", str(make(d)))
    (keys.home() / "keys.json").unlink(missing_ok=True)
    yield d
    (keys.home() / "keys.json").unlink(missing_ok=True)


@pytest.fixture
def eleven(keychain, monkeypatch):
    """A stand-in ElevenLabs with one stored account, an empty shelf of paid voices, and nobody who listens."""
    import shutil

    from framewright.ai import _speech_eleven as el
    from framewright.ai import _speech_voice as vo
    from framewright.core.paths import cache_dir
    from standin_eleven import KEY, StandIn

    s = StandIn()
    monkeypatch.setenv("ELEVENLABS_BASE_URL", s.url)
    monkeypatch.setattr(el, "WAITS", (0.01, 0.01, 0.01))
    monkeypatch.setattr(vo, "_load_ears", lambda lang, progress: [])
    for d in (el._folder(), cache_dir("elevenlabs"), cache_dir("voice-check"), cache_dir("voice-over")):
        shutil.rmtree(d, ignore_errors=True)
    keys.add("elevenlabs", "main", KEY)
    yield s
    s.close()


def frames_of(path: str) -> list[int]:
    raw = subprocess.run([ffmpeg(), "-v", "error", "-i", path, "-f", "rawvideo", "-pix_fmt", "gray", "-"], capture_output=True, check=True).stdout
    from framewright.media.probe import probe

    a = probe(path)
    fr = np.frombuffer(raw, np.uint8).reshape(-1, a.height, a.width)
    return [read_barcode(f) for f in fr]


def ticks_of(path: str) -> list[float]:
    raw = subprocess.run([ffmpeg(), "-v", "error", "-i", path, "-f", "f32le", "-ac", "1", "-ar", "48000", "-"], capture_output=True, check=True).stdout
    x = np.abs(np.frombuffer(raw, np.float32))
    hot = np.flatnonzero(x > max(0.05, x.max() * 0.3))
    out = []
    last = -1e9
    for i in hot:
        if i - last > 4800:
            out.append(i / 48000)
        last = i
    return out
