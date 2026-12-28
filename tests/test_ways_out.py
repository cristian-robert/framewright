"""Every way in which a picture or a file leaves Framewright, with covered media. Two sets of media are the same but for an address that stands
below a cover: whatever comes out of one must be the same as what comes out of the other, to the pixel. The same media without covers must come
out differently, or the way would prove nothing."""

import io
import json
import subprocess
import zipfile
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFont

from framewright.core.model import Cover
from framewright.core.paths import ffmpeg
from framewright.media.probe import probe

W, H, FPS, N = 480, 320, 30, 18
SAYS = {"a": "marilena@exemplu.ro", "b": "zorbek.h@posta.com"}
BOX = (0.25, 0.30, 0.75, 0.55)  # of the cover; the address stands well inside
ANGLE = {"turned": 90}


def page(who: str, i: int = 0, w: int = W, h: int = H, clear: bool = False) -> np.ndarray:
    """A page with an address on it, and something that moves beside it."""
    im = Image.new("RGBA", (w, h), (0, 0, 0, 0) if clear else (236, 238, 244, 255))
    d = ImageDraw.Draw(im)
    d.rectangle((0.03 * w, 0.05 * h, 0.6 * w, 0.14 * h), fill=(40, 60, 120, 255))
    d.ellipse((0.1 * w + 5 * i, 0.7 * h, 0.1 * w + 5 * i + 0.2 * h, 0.9 * h), fill=(220, 90, 30, 255))
    for k in range(12):
        d.line((0.62 * w + k * 9, 0.62 * h, 0.7 * w + k * 9, 0.95 * h), fill=(20 * k, 120, 90, 255), width=2)
    x0, y0, x1, y1 = BOX[0] * w + 12, BOX[1] * h + 12, BOX[2] * w - 12, BOX[3] * h - 12
    d.rectangle((x0, y0, x1, y1), fill=(255, 240, 200, 255) if who == "a" else (30, 40, 160, 255))
    d.text((x0 + 6, y0 + 8), SAYS[who], fill=(10, 10, 10, 255) if who == "a" else (255, 255, 0, 255), font=ImageFont.load_default(20))
    return np.asarray(im)


def film(path: Path, who: str, turned: bool = False, clear: bool = False) -> None:
    fr = [page(who, i, clear=clear) for i in range(N)]
    fr = [np.rot90(f, 1) for f in fr] if turned else fr
    h, w = fr[0].shape[:2]
    codec = ["-c:v", "qtrle", "-pix_fmt", "argb"] if clear else ["-c:v", "libx264", "-qp", "0", "-g", "6", "-pix_fmt", "yuv420p"]
    raw = path.with_name("raw.mov") if turned else path
    subprocess.run([ffmpeg(), "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgba", "-s", f"{w}x{h}", "-r", str(FPS), "-i", "-", "-f", "lavfi", "-i", "sine=330:r=48000", "-shortest", *codec, "-c:a", "pcm_s16le", str(raw)], input=b"".join(np.ascontiguousarray(f).tobytes() for f in fr), check=True)
    if turned:
        subprocess.run([ffmpeg(), "-y", "-v", "error", "-display_rotation:v:0", "270", "-i", str(raw), "-c", "copy", str(path)], check=True)
        raw.unlink()


@dataclass
class Kit:
    """One project with the media of one of the two."""

    run: Callable
    engine: object
    id: str
    ids: dict[str, str]
    folder: Path
    who: str
    kept: dict = field(default_factory=dict)

    @property
    def st(self):
        return self.engine.store(self.id)

    def edit(self, *ops: dict) -> dict:
        return self.run("edit", project=self.id, ops=list(ops)).data

    def alone(self, *ops: dict, t: float = 0.3, size: str = "480x320") -> list[np.ndarray]:
        """Frames of a sequence that holds only this."""
        w, h = map(int, size.split("x"))
        self.kept["n"] = n = self.kept.get("n", 0) + 1
        self.edit({"op": "add_sequence", "name": f"s{n}", "id": f"s{n}", "width": w, "height": h})
        self.run("edit", project=self.id, sequence=f"s{n}", ops=list(ops))
        return [np.asarray(self.engine.frames(self.st.doc, f"s{n}", [q], w)[0]) for q in ([t] if isinstance(t, float) else t)]

    def out(self, name: str) -> Path:
        f = self.folder / "out" / name
        f.parent.mkdir(exist_ok=True, parents=True)
        return f

    def tool(self, id: str, what: str = "film", **params) -> list[np.ndarray]:
        """The files a media tool makes, and their use on a timeline."""
        r = self.run("media_tool", project=self.id, tool=id, asset=self.ids[what], params=params)
        made = [q["asset"] for q in r.data.get("new_assets", [])]
        assert made, r.data
        shown = [f for i in made for f in frames(self.st.doc.assets[i].path)[:: N // 3]]
        return [*shown, *pics(r), *(f for i in made[:1] for f in self.alone({"op": "add", "asset": i, "duration": 0.4}))]


def pics(r) -> list[np.ndarray]:
    return [np.asarray(Image.open(io.BytesIO(b)).convert("RGBA")) for b, _ in r.images]


def frames(path: str | Path) -> list[np.ndarray]:
    p = Path(path)
    if p.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp"):
        return [np.asarray(Image.open(p).convert("RGBA"))]
    a = probe(p)
    w, h = (a.width, a.height)
    raw = subprocess.run([ffmpeg(), "-v", "error", "-i", str(p), "-map", "0:v:0", "-f", "rawvideo", "-pix_fmt", "rgba", "-"], capture_output=True, check=True).stdout
    return list(np.frombuffer(raw, np.uint8).reshape(-1, h, w, 4))


def pdf(path: Path) -> list[np.ndarray]:
    import Quartz

    d = Quartz.CGPDFDocumentCreateWithURL(Quartz.CFURLCreateWithFileSystemPath(None, str(path), 0, False))
    out = []
    for n in range(1, Quartz.CGPDFDocumentGetNumberOfPages(d) + 1):
        a = np.full((H, W, 4), 255, np.uint8)
        c = Quartz.CGBitmapContextCreate(a, W, H, 8, W * 4, Quartz.CGColorSpaceCreateDeviceRGB(), Quartz.kCGImageAlphaPremultipliedLast)
        q = Quartz.CGPDFDocumentGetPage(d, n)
        Quartz.CGContextConcatCTM(c, Quartz.CGPDFPageGetDrawingTransform(q, Quartz.kCGPDFMediaBox, Quartz.CGRectMake(0, 0, W, H), 0, True))
        Quartz.CGContextDrawPDFPage(c, q)
        out.append(a)
    return out


# --------------------------------------------------------------------------- the ways


def view(k: Kit) -> list[np.ndarray]:
    k.edit(*({"op": "add", "asset": k.ids[q], "duration": 0.5} for q in ("page", "clear", "film", "turned", "ghost", "mark")))
    return pics(k.run("view", project=k.id, count=6))


def media_view(k: Kit) -> list[np.ndarray]:
    one = [q for n in ("page", "clear", "film", "turned", "ghost", "mark") for q in pics(k.run("media_view", project=k.id, assets=[k.ids[n]]))]
    return [*one, *pics(k.run("media_view", project=k.id, assets=[k.ids["film"], k.ids["turned"], k.ids["mark"]])), *pics(k.run("media_view", project=k.id, assets=[k.ids["turned"]], times=[0.1, 0.4]))]


def thumbnails(k: Kit) -> list[np.ndarray]:
    from starlette.testclient import TestClient

    from framewright.server.daemon import create_app

    c = TestClient(create_app(k.engine), base_url="http://127.0.0.1:4756")
    out = []
    for n in ("page", "film", "turned", "mark"):
        r = c.get(f"/api/projects/{k.id}/thumb/{k.ids[n]}")
        assert r.status_code == 200, (r.status_code, r.text[:200])
        assert "max-age" not in r.headers["cache-control"]
        assert c.get(f"/api/projects/{k.id}/thumb/{k.ids[n]}", headers={"If-None-Match": r.headers["etag"]}).status_code == 304
        out.append(np.asarray(Image.open(io.BytesIO(r.content)).convert("RGBA")))
    assert SAYS[k.who] not in c.get(f"/api/projects/{k.id}").text
    return out


def stills(k: Kit) -> list[np.ndarray]:
    k.alone({"op": "add", "asset": k.ids["turned"]})
    s = f"s{k.kept['n']}"
    r = k.run("export_still", project=k.id, sequence=s, time=0.2, path=str(k.out("still.png")))
    k.run("export_still", project=k.id, pictures=[k.ids["page"], k.ids["clear"], k.ids["mark"]], path=str(k.out("pages.pdf")))
    return [*frames(k.out("still.png")), *pics(r), *pdf(k.out("pages.pdf"))]


def export(k: Kit) -> list[np.ndarray]:
    k.alone({"op": "add", "asset": k.ids["film"]}, {"op": "add", "asset": k.ids["turned"], "duration": 0.2})
    k.run("export", project=k.id, sequence=f"s{k.kept['n']}", path=str(k.out("film.mov")), preset="prores")
    return frames(k.out("film.mov"))[::6]


def speeds(k: Kit) -> list[np.ndarray]:
    film = {"op": "add", "asset": k.ids["film"], "name": "f"}
    ts = [0.05, 0.21, 0.4]
    return [
        *k.alone(film, {"op": "speed", "clip": "f", "speed": 0.4, "smooth": "flow"}, t=ts), *k.alone(film, {"op": "speed", "clip": "f", "speed": 0.4, "smooth": "blend"}, t=ts), *k.alone(film, {"op": "reverse", "clip": "f"}, t=ts),
        *k.alone(film, {"op": "speed_ramp", "clip": "f", "points": [[0, 0.5], [0.3, 2.5], [0.6, 0.4]]}, t=ts), *k.alone(film, {"op": "freeze_frame", "clip": "f", "at": 0.2, "duration": 0.5}, t=ts),
    ]  # fmt: skip


def on_the_timeline(k: Kit) -> list[np.ndarray]:
    i = k.ids
    add = lambda n, **q: {"op": "add", "asset": i[n], "duration": 0.6, **q}  # noqa: E731
    letters = lambda n: {"op": "add", "kind": "text", "text": {"text": "WIDE", "size": 200, "weight": 900, "texture": i[n]}, "duration": 0.6}  # noqa: E731
    return [
        *k.alone(letters("turned")), *k.alone(letters("page")), *k.alone(letters("film")),
        *k.alone({"op": "before_after", "before": i["page"], "after": i["clear"], "duration": 0.6}), *k.alone({"op": "before_after", "before": i["film"], "after": i["turned"], "style": "side", "duration": 0.6}),
        *k.alone({"op": "add", "shape": "rect", "w": 480, "h": 320, "fill": "#2060FF", "duration": 0.6, "name": "r"}, {"op": "add_mask", "clip": "r", "mask": {"type": "asset", "asset": i["page"]}}),
        *k.alone(add("page", name="p"), {"op": "device", "clip": "p", "size": "large"}, size="640x360"), *k.alone(add("film", name="p"), {"op": "zoom", "clip": "p", "to": 2.5, "start": 0, "end": 0.6, "focus": [0.5, 0.45]}),
        *k.alone({"op": "facecam", "screen": i["page"], "camera": i["film"]}, size="640x360"), *k.alone({"op": "qr_code", "data": "https://example.com", "logo": i["mark"], "duration": 0.6}),
    ]  # fmt: skip


def pages_and_scenes(k: Kit) -> list[np.ndarray]:
    a = k.st.doc.assets[k.ids["page"]]
    html = lambda src: {"op": "add", "html": f"<body style='margin:0;background:#fff'><img src='{src}' width=400></body>", "duration": 0.4}  # noqa: E731
    box = {"op": "scene3d", "objects": [{"shape": "box", "size": [2.2, 1.5, 0.4], "image": k.ids["page"]}], "duration": 0.4}
    return [*k.alone(html(Path(a.path).as_uri())), *k.alone({"op": "add", "kind": "html", "html": {"path": str(Path(a.path).with_name("site.html"))}, "duration": 0.4}), *k.alone(box)]


def shop(k: Kit) -> list[np.ndarray]:
    r = k.run("store", what="screenshots", project=k.id, screens=[{"shot": k.ids["phone"], "title": {"en": "Your *week*"}}], sizes=["1242x2688"], output=str(k.out("shop")))
    k.run("store", what="icons", project=k.id, mark=k.ids["mark"], output=str(k.out("icons")))
    return [q for f in sorted([*k.out("shop").rglob("*.png"), *k.out("shop").rglob("*.jpg"), *k.out("icons").rglob("*1024*.png")]) for q in frames(f)][:8] + pics(r)


def template(k: Kit) -> list[np.ndarray]:
    k.alone({"op": "add", "asset": k.ids["page"], "duration": 0.5, "name": "keep"}, {"op": "add", "asset": k.ids["film"], "duration": 0.5})
    s = f"s{k.kept['n']}"
    k.run("edit", project=k.id, sequence=s, ops=[{"op": "save_template", "name": f"covers {k.who}{k.kept['open']}", "keep": ["all"]}])
    q = k.run("project_create", name="other", format=f"{W}x{H}", fps=30).data["project"]
    k.run("edit", project=q, ops=[{"op": "apply_template", "name": f"covers {k.who}{k.kept['open']}"}])
    doc = k.engine.store(q).doc
    sid = next(n for n, x in doc.sequences.items() if x.tracks and any(t.clips for t in x.tracks))
    return [np.asarray(f) for f in k.engine.frames(doc, sid, [0.2, 0.7], W)]


def other_editors(k: Kit) -> list[np.ndarray]:
    k.alone({"op": "add", "asset": k.ids["film"]}, {"op": "add", "asset": k.ids["page"], "duration": 0.2}, {"op": "add", "asset": k.ids["turned"], "duration": 0.3, "name": "off"}, {"op": "set", "clip": "off", "enabled": False})
    s, out = f"s{k.kept['n']}", []
    raw = [k.st.doc.assets[k.ids[n]].path for n in ("film", "page", "turned")]
    for ext in ("fcpxml", "otio"):  # .xml and .edl come out of the same _export
        f = k.out(f"{ext}/x.{ext}")
        f.parent.mkdir(exist_ok=True)
        r = k.run("interchange", project=k.id, action="export", sequence=s, path=str(f)).data
        if not k.kept["open"]:
            assert not any(q in f.read_text() for q in raw), ext
            out += [q for m in r["flattened"] for q in frames(m["file"])[::9]]
    if k.kept["open"]:
        return [q for p in raw for q in frames(p)[::9]]
    return out


def layers(k: Kit) -> list[np.ndarray]:
    from psd_tools import PSDImage

    k.alone({"op": "add", "asset": k.ids["turned"]}, {"op": "add", "asset": k.ids["clear"], "track": "v2", "at": 0, "duration": 0.5})
    k.run("interchange", project=k.id, action="export", sequence=f"s{k.kept['n']}", path=str(k.out("x.psd")))
    return [np.asarray(q.topil().convert("RGBA")) for q in list(PSDImage.open(k.out("x.psd")).descendants())[1:] if q.topil()]


def numbers(k: Kit) -> list[np.ndarray]:
    said = [k.run("media_tool", project=k.id, tool=t, asset=k.ids["turned"], params={}).data for t in ("color_stats", "saliency")]
    return [np.frombuffer(json.dumps({a: b for a, b in q.items() if a != "seconds"}, sort_keys=True).encode(), np.uint8)[None] for q in said]


def bundle(k: Kit) -> list[np.ndarray]:
    k.alone({"op": "add", "asset": k.ids["film"]}, {"op": "add", "asset": k.ids["page"], "duration": 0.2}, {"op": "add", "asset": k.ids["turned"], "duration": 0.2}, {"op": "add", "asset": k.ids["mark"], "duration": 0.2})
    f = k.out("all.zip")
    k.run("interchange", project=k.id, action="export", path=str(f), options={"all_media": True})
    out = []
    with zipfile.ZipFile(f) as z:
        for n in sorted(z.namelist()):
            if Path(n).suffix in (".png", ".mov", ".mp4"):
                p = k.out(f"zip/{Path(n).name}")
                p.parent.mkdir(exist_ok=True)
                p.write_bytes(z.read(n))
                out += frames(p)[::9]
            elif n.endswith((".json", ".svg")) and not k.kept["open"]:
                assert SAYS[k.who] not in z.read(n).decode(), n
    if not k.kept["open"]:
        q = k.run("interchange", project=k.id, action="import", path=str(f)).data
        doc = k.engine.store(q["project"]).doc
        out += [np.asarray(x) for x in k.engine.frames(doc, f"s{k.kept['n']}", [0.3, 0.7, 0.9], W)]
    return out


def guide(k: Kit) -> list[np.ndarray]:
    from framewright.capture import log

    with k.st.edit("log") as doc:
        log.save(k.st.folder, doc, doc.assets[k.ids["film"]], {"pointer": "touch", "size": [W, H], "clicks": [{"t": 0.2, "x": 0.5, "y": 0.4, "label": SAYS[k.who]}], "actions": [{"t": 0.2, "do": "tap", "label": SAYS[k.who], "x": 0.5, "y": 0.4}]}, {"what": "web"})
    r = k.run("record", project=k.id, what="guide", asset=k.ids["film"], name=f"guide {k.kept['open']}")
    folder = Path(r.data["folder"])
    if not k.kept["open"]:
        assert not any(SAYS[k.who] in f.read_text() for f in folder.rglob("*") if f.suffix in (".html", ".md", ".json"))
    return [*(q for f in sorted(folder.rglob("*.jpg")) for q in frames(f)), *pics(r)]


def one_photo(k: Kit) -> list[np.ndarray]:
    src = k.folder / "page.png"
    hide = [] if k.kept["open"] else [{"do": "hide_private", "boxes": [list(BOX)], "style": "bar", "color": "#808080"}]
    edits = [*hide, {"do": "adjust", "contrast": 10}]
    a = k.run("photo", input=str(src), output=str(k.out("p1.png")), edits=[*edits, {"do": "crop", "box": [0, 0, 0.9, 0.9]}])
    k.run("photo", input=str(src), output=str(k.out("p2.png")), edits=[*edits, {"do": "before_after"}])
    return [*frames(k.out("p1.png")), *frames(k.out("p2.png")), *pics(a)]


MASK = {"boxes": [[0.05, 0.05, 0.2, 0.15]]}
WAYS: dict[str, Callable[[Kit], list[np.ndarray]]] = {
    "view": view, "media_view": media_view, "thumbnails": thumbnails, "stills": stills, "export": export, "speeds": speeds, "on_the_timeline": on_the_timeline, "pages_and_scenes": pages_and_scenes, "shop": shop, "template": template,
    "other_editors": other_editors, "layers": layers, "numbers": numbers, "bundle": bundle, "guide": guide, "one_photo": one_photo,
    "interpolate_frames": lambda k: k.tool("interpolate_frames", factor=2), "motion_blur": lambda k: k.tool("motion_blur"), "denoise_video": lambda k: k.tool("denoise_video"), "deflicker": lambda k: k.tool("deflicker"),
    "deinterlace": lambda k: k.tool("deinterlace"), "stabilize": lambda k: k.tool("stabilize"), "best_frames": lambda k: k.tool("best_frames", "turned", save=True, count=2),
}  # fmt: skip


@pytest.fixture(scope="module")
def media(tmp_path_factory):
    d = tmp_path_factory.mktemp("ways")
    for who in SAYS:
        f = d / who
        f.mkdir()
        Image.fromarray(page(who)).convert("RGB").save(f / "page.png")
        Image.fromarray(page(who, clear=True)).save(f / "clear.png")
        Image.fromarray(page(who, w=1242, h=2688)).convert("RGB").save(f / "phone.png")
        (f / "site.html").write_text("<body style='margin:0;background:#fff'><img src='page.png' width=400><div style='width:200px;height:120px;background:url(clear.png)'></div></body>")
        film(f / "film.mov", who)
        film(f / "turned.mov", who, turned=True)
        film(f / "ghost.mov", who, clear=True)
        color = "#ff0000" if who == "a" else "#00ff88"
        (f / "mark.svg").write_text(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 480 320" width="480" height="320"><rect width="480" height="320" fill="#eeeeee"/><circle cx="60" cy="250" r="40" fill="#224488"/><rect x="140" y="112" width="190" height="44" fill="{color}"/></svg>')
    return d


@pytest.fixture(scope="module")
def kits(media, engine):
    """The same project three times: with the one address, with the other, and with the first one and no covers."""
    from framewright.server.tools import call

    run = lambda t, /, **a: call(engine, t, a)  # noqa: E731
    out = {}
    for name, who, covered in (("a", "a", True), ("b", "b", True), ("open", "a", False)):
        p = run("project_create", name=f"ways {name}", format=f"{W}x{H}", fps=30).data["project"]
        names = ["page.png", "clear.png", "phone.png", "film.mov", "turned.mov", "ghost.mov", "mark.svg"]
        got = run("media_import", project=p, paths=[str(media / who / n) for n in names]).data["assets"]
        ids = {Path(n).stem: f"a_{Path(n).stem}" for n in names}  # the same in every project, because pictures name them
        st = engine.store(p)
        with st.edit("names") as doc:
            old = [doc.assets.pop(q.split()[0]) for q in got]
            assert [q.name for q in old] == names
            doc.assets |= {i: q.model_copy(update={"id": i}) for i, q in zip(ids.values(), old, strict=True)}
        if covered:
            with st.edit("covers") as doc:
                for q in ids.values():
                    doc.assets[q].covers = [Cover(id="pv_1", what="email", hint="m…@e….ro", paths=[[[-1.0, *BOX], [9e4, *BOX]]])]
                    doc.assets[q].private = {"range": [0.0, doc.assets[q].duration], "words": [SAYS[who]]}
        folder = media / who
        k = Kit(run, engine, p, ids, folder, who, {"open": not covered})
        k.out = (lambda base: lambda n: (base / n, (base / n).parent.mkdir(parents=True, exist_ok=True))[0])(media / f"out-{name}")  # type: ignore[method-assign]
        out[name] = k
    return out


@pytest.fixture(autouse=True)
def exact_encoder(monkeypatch):
    """The encoder of the Mac gives other pixels now and then for the very same pictures when it is busy. x264 without loss does not, and so
    it also shows a trace that the other one would have rounded away."""
    from framewright.ai._vision_io import Sink

    def lossless(self, quality):
        v = self.out.add_stream("libx264", rate=self.rate)
        v.codec_context.pix_fmt = "yuv420p10le" if self.deep else "yuv420p"
        v.codec_context.options = {"qp": "0", "preset": "ultrafast", "bf": "0"}
        return v

    monkeypatch.setattr(Sink, "_picture", lossless)


@pytest.mark.parametrize("way", WAYS)
def test_nothing_below_a_cover_comes_out(kits, way):
    one, two, uncovered = (WAYS[way](kits[k]) for k in ("a", "b", "open"))
    assert len(one) == len(two) > 0
    for n, (x, y) in enumerate(zip(one, two, strict=True)):
        assert x.shape == y.shape and not (d := np.abs(x.astype(int) - y)).any(), (way, n, int(d.max()), np.argwhere(d.max(-1) > 0)[:3].tolist())
    same = [x.shape == y.shape and np.array_equal(x, y) for x, y in zip(one, uncovered, strict=False)]
    assert not any(same), f"{way}: picture {[n for n, q in enumerate(same) if q]} shows no covered media at all, so it proves nothing"


@pytest.mark.parametrize("degrees", [0, 90, 180, 270])
def test_a_phone_film_stands_upright(engine, tmp_path, degrees):
    """The renderer turns a film as FFmpeg and every player do."""
    from framewright.core.model import Clip, Project, Sequence, Track

    im = np.zeros((90, 160, 3), np.uint8)
    im[:45, :80], im[:45, 80:], im[45:, :80] = (255, 0, 0), (0, 255, 0), (0, 0, 255)
    raw, f = tmp_path / "raw.mov", tmp_path / "phone.mov"
    subprocess.run([ffmpeg(), "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "160x90", "-r", "30", "-i", "-", "-c:v", "libx264", "-qp", "0", "-pix_fmt", "yuv420p", str(raw)], input=im.tobytes() * 4, check=True)
    subprocess.run([ffmpeg(), "-y", "-v", "error", "-display_rotation:v:0", str(degrees), "-i", str(raw), "-c", "copy", str(f)], check=True)
    a = probe(f)
    doc = Project(id="p", name="p", assets={a.id: a}, sequences={"main": Sequence(id="main", width=a.width, height=a.height, fps=30, tracks=[Track(id="v1", clips=[Clip(kind="video", asset=a.id, duration=0.1)])])})
    got = np.asarray(engine.frames(doc, "main", [0.0], a.width)[0])[..., :3].astype(int)
    assert np.abs(got - np.rot90(im, degrees // 90)).mean() < 6


MODELS = {"upscale", "inpaint", "remove_text", "remove_background", "segment_object", "face_parts", "depth"}  # make files, but need a model: like the others they read through Source and picture, which take only what came through shown()
TEXTS = {"ocr", "find_text", "burned_text", "index_visual", "search_visual", "describe_shots", "detect_cursor", "screen_activity"}  # answers in words and numbers, read from the same covered frames


def test_every_tool_is_in_the_table():
    from framewright.ai.registry import tools
    from test_ways_in import TOOLS as WITHOUT

    silent = {t.id for t in tools().values() if "audio" in t.kind or t.kind == "none"}
    left = set(tools()) - silent - set(WITHOUT) - MODELS - TEXTS - {"color_stats", "saliency"} - set(WAYS)
    assert not left, f"{left} read pictures: put them into WAYS"


def test_every_reply_and_route_is_in_the_table():
    from framewright.server.tools import TOOLS

    seen = {"view", "media_view", "export", "export_still", "store", "interchange", "record", "media_tool", "photo", "edit"}  # each one in WAYS
    by_path = {"quick"}  # works on a file somebody names, without a project; says so when a project covers something in it
    sound = {"listen", "dub", "media_transcribe", "transcript_edit", "transcript_get"}
    words = {"catalog", "check", "help", "jobs", "media_import", "media_search", "project_create", "project_get", "project_history", "project_list", "viewer"}  # viewer: frames of the timeline
    assert set(TOOLS) == seen | by_path | sound | words
