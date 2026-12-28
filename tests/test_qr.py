"""QR codes: every one is read back from the rendered frame and from the exported file by real decoders."""

from __future__ import annotations

import numpy as np
import pytest

from framewright.core.errors import UserError
from framewright.ops.qr import read

URL = "https://example.com/anunturi/fotoliu-din-catifea?ref=reel"


@pytest.fixture
def tall(run, request):
    p = run("project_create", name=request.node.name[:40], format="1080x1920", fps=30).data["project"]
    run("edit", project=p, ops=[{"op": "add", "gradient": {"colors": ["#1B1035", "#5B2EA6", "#0B3B5B"], "angle": 60}, "duration": 5}])
    return p


def iphone(img: np.ndarray) -> list[str]:
    """A second, independent decoder: the one behind the iPhone camera."""
    import cv2
    import Vision
    from Foundation import NSData

    r = Vision.VNDetectBarcodesRequest.alloc().init()
    r.setSymbologies_([Vision.VNBarcodeSymbologyQR])
    b = cv2.imencode(".png", img[..., ::-1])[1].tobytes()
    Vision.VNImageRequestHandler.alloc().initWithData_options_(NSData.dataWithBytes_length_(b, len(b)), None).performRequests_error_([r], None)
    return [str(q.payloadStringValue()) for q in r.results()]


def shot(engine, p, t=2.0, width=None):
    return np.ascontiguousarray(engine.frames(engine.store(p).doc, None, [t], width)[0][..., :3])


@pytest.fixture(scope="module")
def mark(tmp_path_factory):
    import cv2

    im = np.zeros((300, 400, 4), np.uint8)
    cv2.ellipse(im, (200, 150), (190, 140), 0, 0, 360, (40, 40, 230, 255), -1)
    f = tmp_path_factory.mktemp("logo") / "logo.png"
    cv2.imwrite(str(f), im)
    return str(f)


LOOKS = {
    "plain": {},
    "round": {"rounding": 1.0, "color": "#3B1A8F", "background": "#FFF7E8", "corner": 3},
    "half": {"rounding": 0.5, "color": "#0B5D3B", "eye_color": "#B00030"},
    "dots": {"dots": True, "color": "#101828"},
    "small": {"size": 240, "quiet": 2},
}


@pytest.mark.parametrize("look", LOOKS)
def test_two_decoders_read_the_rendered_frame(run, engine, tall, look):
    r = run("edit", project=tall, ops=[{"op": "qr_code", "data": URL, **LOOKS[look]}]).data["results"]
    assert r["read_back"] == "ok"
    f = shot(engine, tall)
    assert read(f) == [URL] and iphone(f) == [URL]


def test_it_scans_after_a_vertical_h264_export(run, engine, tall, mark, tmp_path):
    import cv2

    logo = run("media_import", project=tall, paths=[mark]).data["assets"][0].split()[0]
    r = run("edit", project=tall, ops=[
        {"op": "qr_code", "data": URL, "at": 0, "duration": 2.5, "rounding": 1, "logo": logo, "size": 620, "color": "#2B0F6B"},
        {"op": "qr_code", "data": "Bună ziua! Țuică, șnur, împărat", "at": 2.5, "duration": 2.5, "dots": True, "size": 420, "x": 300, "y": 400},
    ]).data  # fmt: skip
    assert r["results"][0]["error_correction"] == "H" and len(r["warnings"]) == 1 and "4 s" in r["warnings"][0]
    out = run("export", project=tall, preset="tiktok", path=str(tmp_path / "qr.mp4"), wait=200).data
    assert "1080x1920" in out["video"] and "h264" in out["video"]
    cap, seen = cv2.VideoCapture(out["path"]), []
    while True:
        ok, im = cap.read()
        if not ok:
            break
        seen.append(im)
    got = [read(im[..., ::-1]) for im in seen[::10]]
    assert iphone(seen[40][..., ::-1]) == [URL] and iphone(seen[100][..., ::-1]) == ["Bună ziua! Țuică, șnur, împărat"]
    assert len(seen) == 150 and got == [[URL]] * 8 + [["Bună ziua! Țuică, șnur, împărat"]] * 7
    # a phone sees it smaller, softer and at an angle
    im = seen[30]
    h, w = im.shape[:2]
    m = cv2.getPerspectiveTransform(np.float32([[0, 0], [w, 0], [w, h], [0, h]]), np.float32([[40, 30], [470, 60], [440, 800], [70, 850]]))
    assert read(cv2.GaussianBlur(cv2.warpPerspective(im, m, (500, 900)), (0, 0), 1.2)) == [URL]


def soft_edges(engine, p, t, side):
    """Grey pixels per edge on a line through the middle of a row of modules (41 of them with the border)."""
    g = shot(engine, p, t).astype(int).mean(2)
    row = g[int(960 - side / 2 + side * 12.5 / 41), int(540 - side / 2) + 6 : int(540 + side / 2) - 6]
    edges = (np.diff((row > 127).astype(int)) != 0).sum()
    assert edges > 10
    return ((row > 60) & (row < 195)).sum() / edges


def test_sharp_at_any_size(run, engine, tall):
    c = run("edit", project=tall, ops=[{"op": "qr_code", "data": URL, "size": 300}]).data["results"]["clip"]
    for scale in (0.7, 1.0, 3.4):
        run("edit", project=tall, ops=[{"op": "set", "clip": c, "scale": scale}])
        assert soft_edges(engine, tall, 1.0, 300 * scale) <= 1.05, scale  # one at most, where an edge falls inside a pixel
        assert read(shot(engine, tall, 1.0)) == [URL]
    run("edit", project=tall, ops=[{"op": "set", "clip": c, "scale": {"kf": [[0, 1], [4, 3.4]]}}])
    assert soft_edges(engine, tall, 4.0, 1020) <= 1.05


@pytest.mark.parametrize(("color", "background", "why"), [
    ("#FFFFFF", "#101010", "not darker"), ("#FFD60A", "#FFFFFF", "too little contrast"), ("#8A8A8A", "#B9B9B9", "too little contrast"), ("#000000", "#FFFFFF80", "see-through"),
    ("#00000000", "#FFFFFF", "see-through"), ("#1D4ED8", "#0B0B2A", "not darker"),
])  # fmt: skip
def test_colours_that_cannot_be_scanned_are_refused(run, engine, tall, color, background, why):
    n = len(engine.store(tall).doc.assets)
    with pytest.raises(UserError, match=why) as e:
        run("edit", project=tall, ops=[{"op": "qr_code", "data": URL, "color": color, "background": background}])
    assert e.value.hint and len(engine.store(tall).doc.assets) == n


def test_eyes_are_checked_too(run, tall):
    with pytest.raises(UserError, match="eye_color"):
        run("edit", project=tall, ops=[{"op": "qr_code", "data": URL, "eye_color": "#FFE066"}])


def test_the_logo_is_really_there_and_correction_matches(run, engine, tall, mark):
    logo = run("media_import", project=tall, paths=[mark]).data["assets"][0].split()[0]
    r = run("edit", project=tall, ops=[{"op": "qr_code", "data": URL, "logo": logo, "logo_size": 0.28, "size": 800}]).data["results"]
    f = shot(engine, tall)
    assert r["error_correction"] == "H" and read(f) == [URL]
    red = (f[..., 0] > 200) & (f[..., 1] < 70)
    ys, xs = np.nonzero(red)
    assert xs.mean() == pytest.approx(540, abs=2) and ys.mean() == pytest.approx(960, abs=2)
    n = r["modules"]
    assert np.ptp(xs) == pytest.approx(0.28 * n / (n + 8) * 800 * 0.95, rel=0.03) and np.ptp(xs) / np.ptp(ys) == pytest.approx(380 / 280, rel=0.03)
    with pytest.raises(UserError, match="logo_size"):
        run("edit", project=tall, ops=[{"op": "qr_code", "data": URL, "logo": logo, "logo_size": 0.5}])
    with pytest.raises(UserError, match="cannot replace"):
        run("edit", project=tall, ops=[{"op": "qr_code", "data": URL, "logo": logo, "error": "L"}])


def test_changing_a_code_keeps_its_place(run, engine, tall):
    c = run("edit", project=tall, ops=[{"op": "qr_code", "data": URL, "x": 400, "y": 700, "rounding": 1, "color": "#4B0082", "at": 1}]).data["results"]["clip"]
    run("edit", project=tall, ops=[{"op": "qr_code", "clip": c, "data": "https://example.com/2", "size": 700}])
    q = engine.store(tall).doc.seq().find(c)[1]
    look = engine.store(tall).doc.asset(q.asset).info["qr"]
    assert (q.transform.x, q.transform.y, q.start, q.size) == (400, 700, 1, [700, 700]) and look["color"] == "#4B0082" and look["rounding"] == 1
    assert read(shot(engine, tall)) == ["https://example.com/2"]
    with pytest.raises(UserError, match="not a QR code"):
        run("edit", project=tall, ops=[{"op": "qr_code", "clip": engine.store(tall).doc.seq().tracks[0].clips[0].id, "data": "x"}])


def test_too_small_and_too_much_text_are_named(run, tall):
    r = run("edit", project=tall, ops=[{"op": "qr_code", "data": URL + "x" * 300, "size": 300}]).data
    assert any("module" in w for w in r["warnings"])
    with pytest.raises(UserError, match="do not fit"):
        run("edit", project=tall, ops=[{"op": "qr_code", "data": "x" * 4000}])
    with pytest.raises(UserError, match="needs data"):
        run("edit", project=tall, ops=[{"op": "qr_code"}])


def test_the_quiet_zone_is_there(run, engine, tall):
    r = run("edit", project=tall, ops=[{"op": "qr_code", "data": URL, "size": 660, "corner": 0, "color": "#000000", "background": "#FFFFFF"}]).data["results"]
    f = shot(engine, tall).astype(int).mean(2)
    box = f[960 - 330 : 960 + 330, 540 - 330 : 540 + 330]
    dark = np.nonzero((box < 60).any(0))[0]
    assert box[2:20].min() > 250 and dark[0] == pytest.approx(4 * r["module_px"], abs=2)


def test_pictures_inside_an_svg_are_drawn(tmp_path):
    """Skia leaves them out, which also hit logos exported from drawing programs."""
    import base64

    import cv2

    from framewright.render.shapes import render_svg

    b = base64.b64encode(cv2.imencode(".png", np.full((20, 40, 3), (0, 0, 255), np.uint8))[1].tobytes()).decode()
    pic = f'<image x="25" y="25" width="50" height="50" href="data:image/png;base64,{b}"/>'
    top, below = '<rect width="100" height="100" fill="#ffffff"/>', '<rect x="40" y="40" width="20" height="20" fill="#0000ff"/>'
    for name, body, mid, side in (("over", top + pic, 0, 0), ("under", pic + below, 2, 0)):
        f = tmp_path / f"{name}.svg"
        f.write_text(f'<svg xmlns="http://www.w3.org/2000/svg" width="100" height="100" viewBox="0 0 100 100">{body}</svg>')
        a = render_svg(str(f), 300, 300)
        assert a[150, 150, mid] == 255 and a[150, 150, 1] == 0 and a[150, 90, side] == 255 and a[150, 90, 1] == 0
        assert a[90, 150].tolist() == ([255] * 4 if name == "over" else [0] * 4)  # its shape is kept: 2 to 1


NS = 'xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" width="100" height="100" viewBox="0 0 100 100"'
SQUARE = '<rect width="40" height="40" fill="#00ff00"/>'


def _picture(cut: int = 0) -> str:
    import base64

    import cv2

    b = base64.b64encode(cv2.imencode(".png", np.full((8, 8, 3), (0, 0, 255), np.uint8))[1].tobytes()).decode()
    return f'<image x="50" y="0" width="50" height="50" xlink:href="data:image/png;base64,{b[: len(b) - cut]}"/>'


def test_an_illustrator_svg_with_named_namespaces_and_a_picture(tmp_path):
    from framewright.render.shapes import render_svg

    f = tmp_path / "logo.svg"
    f.write_text(f"""<?xml version="1.0" encoding="utf-8"?>
<!-- Generator: Adobe Illustrator 27.0.0, SVG Export Plug-In -->
<!DOCTYPE svg PUBLIC "-//W3C//DTD SVG 1.1//EN" "http://www.w3.org/Graphics/SVG/1.1/DTD/svg11.dtd" [
	<!ENTITY ns_svg "http://www.w3.org/2000/svg">
	<!ENTITY ns_xlink "http://www.w3.org/1999/xlink">
	<!ENTITY ns_extend "http://ns.adobe.com/Extensibility/1.0/">
]>
<svg version="1.1" xmlns:x="&ns_extend;" xmlns="&ns_svg;" xmlns:xlink="&ns_xlink;" x="0px" y="0px" width="100px" height="100px" viewBox="0 0 100 100" xml:space="preserve">{SQUARE}{_picture()}</svg>""")
    a = render_svg(str(f), 100, 100)
    assert a[20, 20].tolist() == [0, 255, 0, 255] and a[25, 75].tolist() == [255, 0, 0, 255] and a[80, 80, 3] == 0


def test_a_broken_picture_in_an_svg_is_left_out(tmp_path):
    from framewright.render.shapes import render_svg

    for cut in (1, 3, 40):
        f = tmp_path / f"broken{cut}.svg"
        f.write_text(f"<svg {NS}>{SQUARE}{_picture(cut)}</svg>")
        assert render_svg(str(f), 100, 100)[20, 20].tolist() == [0, 255, 0, 255]


def test_a_cut_off_svg_and_one_made_to_blow_up_are_refused_at_once(tmp_path):
    import time

    from framewright.render.shapes import _embedded, render_svg

    nested = "".join(f'<!ENTITY l{i} "{f"&l{i - 1};" * 10}">' for i in range(1, 10))
    files = {
        "cut off": f"<svg {NS}>{SQUARE}{_picture()}<g><rect wid",
        "nested": f'<!DOCTYPE svg [<!ENTITY l0 "lollollol">{nested}]><svg {NS}>{SQUARE}{_picture()}<text>&l9;</text></svg>',
        "long": f'<!DOCTYPE svg [<!ENTITY a "{"A" * 100_000}">]><svg {NS}>{SQUARE}{_picture()}<text>{"&a;" * 20_000}</text></svg>',
        "many": f'<!DOCTYPE svg [<!ENTITY a "{"A" * 200}">]><svg {NS}>{SQUARE}{_picture()}<text>{"&a;" * 200_000}</text></svg>',
    }
    for name, text in files.items():
        f = tmp_path / f"{name}.svg"
        f.write_text(text)
        t = time.process_time()
        with pytest.raises(UserError, match="Cannot parse SVG"):
            render_svg(str(f), 100, 100)
        assert _embedded(str(f), 0.0) == ([], []), name
        assert time.process_time() - t < 2, name
