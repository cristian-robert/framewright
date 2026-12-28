"""What the recording tests share: a small site on this Mac and a way to look at every frame of a film."""

from __future__ import annotations

import http.server
import subprocess
import threading
from functools import partial
from pathlib import Path

import numpy as np

from framewright.core.paths import ffmpeg

PAGES = Path(__file__).parent / "pages"
RED, GREEN = (210, 43, 43), (24, 160, 88)


def serve():
    """The address of the demo page. localhost and 127.0.0.1 are different sites to Chrome, drawn by different processes."""

    class Quiet(http.server.SimpleHTTPRequestHandler):
        def log_message(self, *a):
            pass

    s = http.server.ThreadingHTTPServer(("127.0.0.1", 0), partial(Quiet, directory=str(PAGES)))
    threading.Thread(target=s.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{s.server_port}/demo.html"
    s.shutdown()


def pixels(path, w, h, vf=""):
    """Every frame as RGB, small enough to keep."""
    raw = subprocess.run([ffmpeg(), "-v", "error", "-i", path, "-vf", f"{vf}scale={w}:{h}:flags=area:in_color_matrix=bt709:in_range=tv,format=rgb24", "-f", "rawvideo", "-"], capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, h, w, 3)


def near(px, want):
    return np.abs(px.astype(int) - want).max(-1) < 40
