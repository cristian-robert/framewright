"""The 3:4 tile of the Instagram profile grid: as a guide, and as a warning for cover text that it cuts off."""

from __future__ import annotations

import io

import numpy as np
import pytest

from framewright.core.errors import UserError
from framewright.server.visual import guides, tile


def test_the_tile_is_the_middle_three_quarters():
    assert tile(1080, 1920) == (0, 240, 1080, 1680)
    assert tile(1080, 1350) == pytest.approx((33.75, 0, 1046.25, 1350))  # a 4:5 post loses its sides: 1012 px stay
    assert tile(1080, 1440) == pytest.approx((0, 0, 1080, 1440))
    a = np.full((960, 540, 4), 200, np.uint8)
    a[..., 3] = 255
    g = guides(a, ["reel_cover"]).astype(int)
    assert g[60, 300, 0] < 110 and g[900, 300, 0] < 110 and g[480, 300, 0] == 200  # what the grid hides is darkened
    edge = np.flatnonzero((g[:, 270, 0] > 230) & (g[:, 270, 2] < 120))
    assert edge.min() == pytest.approx(120, abs=2) and edge.max() == pytest.approx(840, abs=2)


@pytest.fixture
def cover(run):
    p = run("project_create", name="cover", format="1080x1920", fps=30).data["project"]
    run("edit", project=p, ops=[{"op": "add", "color": "#203060", "duration": 3}])
    return p


def cuts(run, p, **k):
    return [q for q in run("check", project=p, **k).data["issues"] if "profile grid" in q["what"]]


def test_text_in_the_cut_off_band_is_named(run, cover):
    run("edit", project=cover, ops=[{"op": "add", "text": "Cinci idei", "at": 0, "duration": 3, "size": 110, "y": 235}, {"op": "add", "text": "pentru casa ta", "at": 0, "duration": 3, "size": 90, "y": 900}])
    got = cuts(run, cover, platform="reels")
    assert len(got) == 1 and got[0]["level"] == "warning" and "Cinci idei" in got[0]["what"] and "at the top" in got[0]["what"] and "casa" not in got[0]["what"]
    assert cuts(run, cover)[0]["level"] == "info" and not cuts(run, cover, platform="tiktok")
    run("edit", project=cover, ops=[{"op": "set", "clip": "kind:text,at:0", "y": 420}])
    assert not cuts(run, cover, platform="reels")


def test_the_marker_says_which_frame_is_the_cover(run, cover):
    run("edit", project=cover, ops=[{"op": "add", "text": "Low words", "at": 1, "duration": 1.5, "size": 100, "y": 1740}])
    assert not cuts(run, cover, platform="reels")  # nothing is written on the first frame
    run("edit", project=cover, ops=[{"op": "marker", "at": 1.5, "name": "cover"}])
    got = cuts(run, cover, platform="reels")
    assert len(got) == 1 and "at the bottom" in got[0]["what"] and got[0]["at"] == "0:01.50"


def test_export_still_shows_the_tile_but_keeps_the_file_clean(run, engine, cover, tmp_path):
    from PIL import Image

    run("edit", project=cover, ops=[{"op": "add", "text": "Titlu", "at": 0, "duration": 3, "size": 160}])
    r = run("export_still", project=cover, path=str(tmp_path / "c.png"), guides=["reel_cover"])
    assert len(r.images) == 2
    big, small = (np.asarray(Image.open(io.BytesIO(b))).astype(int) for b, _ in r.images)
    assert small.shape[1] / small.shape[0] == pytest.approx(3 / 4, abs=0.01)
    assert big[20, 250].sum() < 0.7 * big[big.shape[0] // 4, 40].sum()
    a = np.asarray(Image.open(tmp_path / "c.png").convert("RGB")).astype(int)
    assert a.shape == (1920, 1080, 3) and np.abs(a[30] - [0x20, 0x30, 0x60]).max() <= 2 and np.abs(a[240] - [0x20, 0x30, 0x60]).max() <= 2
    assert len(run("view", project=cover, times=[0], guides=["reel_cover"]).images) == 1
    with pytest.raises(UserError, match="Unknown guide"):
        run("view", project=cover, times=[0], guides=["nonsense"])
