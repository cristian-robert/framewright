"""Exchange with other editors: what is written, what comes back, and that nothing drifts by a frame."""

import csv
import json
import os
import shutil
import subprocess
import xml.etree.ElementTree as ET
from fractions import Fraction
from pathlib import Path

import pytest

from framewright.core.errors import UserError
from framewright.core.model import AnimPreset, Clip, Effect, Marker, Mask, Sequence, Track
from framewright.core.retime import source_time
from framewright.interchange import dispatch as dx
from framewright.media.probe import probe

RATES = [23.976, 24, 25, 29.97, 30, 60]
DTDS = [os.environ.get("FCPXML_DTD", ""), "/Applications/Final Cut Pro.app/Contents/Frameworks/Interchange.framework/Versions/A/Resources/FCPXMLv1_11.dtd"]


def C(**k) -> Clip:
    return Clip.model_validate(k)


@pytest.fixture(scope="module")
def shots(media, tmp_path_factory) -> dict[str, Path]:
    """The same files under names that need escaping."""
    d = tmp_path_factory.mktemp("Clips & tést #1 100% [a]")
    out = {}
    for k, name in (("v30", "shot 'A' <1>.mov"), ("v24", "naïve; b+c=d.mov"), ("v2997", "日本語 clip?.mp4")):
        out[k] = d / name
        shutil.copy(media[k], out[k])
    from PIL import Image

    out["img"] = d / "still & life.png"
    Image.new("RGB", (400, 300), (200, 60, 20)).save(out["img"])
    return out


@pytest.fixture
def rich(engine, shots, request):
    """A sequence with every kind of clip and timing, at any frame rate."""

    def make(fps: float, w: int = 1280, h: int = 720):
        st = engine.library.create(f'R&D "{request.node.name[:24]}" <x>', w, h, fps)
        F = lambda n: round(n / fps, 6)
        with st.edit("fill") as doc:
            for k, p in shots.items():
                a = probe(p)
                a.id = f"as_{k}"
                doc.assets[a.id] = a
            nest = Sequence(id="nest", name="Nested 'one'", width=640, height=360, fps=fps)
            nest.tracks = [
                Track(id="v1", clips=[C(id="n1", kind="video", asset="as_v24", start=0, duration=F(60), src_in=1.0)]),
                Track(id="v2", clips=[C(id="n2", kind="text", start=F(10), duration=F(30), text={"text": "Inside"})]),
            ]
            doc.sequences["nest"] = nest
            m = doc.sequences["main"]
            v1, v2, a1 = m.tracks
            v1.clips = [
                C(id="c1", kind="video", asset="as_v30", start=0, duration=F(40), src_in=1.0),
                C(id="c2", kind="video", asset="as_v24", start=F(40), duration=F(30), src_in=round(37 / 24, 6), transition_in={"type": "crossfade", "duration": F(12)}, audio={"gain_db": -6}),
                C(id="c3", kind="video", asset="as_v30", start=F(70), duration=F(30), src_in=2.0, retime={"speed": 2.0}),
                C(id="c4", kind="video", asset="as_v2997", start=F(110), duration=F(40), src_in=1.0, retime={"speed": 0.5, "reverse": True}),
                C(id="c5", kind="video", asset="as_v30", start=F(150), duration=F(20), src_in=3.0, retime={"freeze": 4.5}),
                C(id="c6", kind="video", asset="as_v30", start=F(170), duration=F(40), src_in=2.0, retime={"ramp": [[0, 1.0], [F(20), 4.0], [F(40), 1.0]]}),
                C(id="c7", kind="sequence", sequence="nest", start=F(210), duration=F(30), src_in=F(7)),
                C(id="c8", kind="solid", color="#336699", start=F(240), duration=F(15)),
                C(id="c9", kind="video", asset="as_v2997", start=F(260), duration=F(20), src_in=round(33 * 1001 / 30000, 6), enabled=False, note="off & out"),
            ]
            v2.clips = [
                C(id="o1", kind="image", asset="as_img", start=F(12), duration=F(25), transform={"x": 300, "y": 200, "scale": 0.5, "rotation": 15}, opacity=0.8, crop={"left": 0.1}),
                C(id="o2", kind="text", start=F(50), duration=F(40), text={"text": "Hello <World> & \"co\"", "size": 60, "color": "#FFCC00"}, transform={"y": 600}),
                C(id="o3", kind="video", asset="as_v24", start=F(100), duration=F(20), src_in=0.5, transition_in={"type": "crossfade", "duration": F(6)}, audio={"mute": True}),
                C(id="o4", kind="video", asset="as_v24", start=F(120), duration=F(20), src_in=3.0, transition_in={"type": "crossfade", "duration": F(6)}),
            ]
            a1.clips = [C(id="m1", kind="audio", asset="as_v30", start=F(5), duration=F(100), src_in=0.5, audio={"gain_db": {"kf": [{"t": 0, "v": 0}, {"t": F(30), "v": -12}]}, "fade_in": 0.5})]
            m.markers = [Marker(t=F(45), name="Mk & 1", note="n"), Marker(t=F(80), name="Ch", kind="chapter"), Marker(t=F(120), duration=F(20), name="fix <this>", kind="todo")]
        return st

    return make


def line(doc, seq, kinds=("video", "audio", "sequence", "image", "text")) -> list[tuple]:
    """Each clip as (what, first frame, last frame, on/off, source time at its first, middle and last frame)."""
    out = []
    g = dx.Grid(seq.fps)
    for tr in seq.tracks:
        for c in tr.clips:
            if c.kind not in kinds:
                continue
            a = doc.assets.get(c.asset or "")
            what = Path(a.path).name if a else doc.seq(c.sequence).name.split(" 2")[0] if c.kind == "sequence" else c.kind
            f0, f1 = g.f(c.start), g.f(c.end)
            src = [source_time(c, i / seq.fps, None, 0.0) for i in (0, (f1 - f0) // 2, f1 - f0 - 1)] if c.kind in ("video", "audio", "sequence") else []
            out.append((c.kind, what, f0, f1, c.enabled, src, (a.fps if a and a.fps else seq.fps)))
    return sorted(out, key=lambda x: (x[0], x[2], x[1]))


def same(one: list[tuple], two: list[tuple], slack: float = 0.6) -> None:
    assert [x[:5] for x in one] == [x[:5] for x in two]
    for a, b in zip(one, two):
        for p, q in zip(a[5], b[5]):
            assert abs(p - q) <= slack / min(a[6], 60), (a, b)


def go(engine, st, path, action="export", **options):
    return dx.run(engine, st.doc.id, action, str(path), None, options)


def back(engine, st, path, **options):
    r = go(engine, st, path, "import", **options)
    return r, st.doc.seq(r["sequence"])


# --------------------------------------------------------------------------- numbers


def test_exact_rates():
    assert [dx.rate_of(x) for x in (23.976, 23.98, 24, 29.97, 30, 59.94, 59.9401, 12.5)] == [Fraction(24000, 1001), Fraction(24000, 1001), 24, Fraction(30000, 1001), 30, Fraction(60000, 1001), Fraction(60000, 1001), Fraction(25, 2)]
    assert dx.parse_tc("01:00:00:00", 30) == 108000
    assert dx.parse_tc("01:00:00;00", 30) == 107892  # one hour of drop-frame timecode
    assert dx.parse_tc("00:01:00;02", 30) == 1800
    g = dx.Grid(29.97)
    assert g.s(30000) == 1001


@pytest.mark.parametrize("fps", RATES)
@pytest.mark.parametrize("ext", ["fcpxml", "xml", "otio"])
def test_round_trip(engine, rich, tmp_path, fps, ext):
    st = rich(fps)
    before = line(st.doc, st.doc.seq())
    f = tmp_path / f"cut & <{fps}> é.{ext}"
    r = go(engine, st, f)
    assert Path(r["path"]) == f and f.exists()
    r, seq = back(engine, st, f)
    assert not r.get("missing_media"), r
    assert dx.rate_of(seq.fps) == dx.rate_of(fps) and (seq.width, seq.height) == (1280, 720)
    after = line(st.doc, seq)
    solid = [x for x in after if x[0] == "image" and x[1].startswith("solid")]  # FCPXML carries colours as pictures
    same(before, [x for x in after if x not in solid])
    g = dx.Grid(fps)
    assert [(g.f(m.t), m.name) for m in seq.markers] == [(45, "Mk & 1"), (80, "Ch"), (120, "fix <this>")]
    mixes = [(g.f(c.start), g.f(c.transition_in.duration), c.transition_in.align) for t in seq.tracks for c in t.clips if c.transition_in and t.type == "video"]
    assert sorted(mixes) == [(40, 12, 0.5), (100, 6, 0.5), (120, 6, 0.5)]
    # importing is one undoable step
    n = len(st.doc.sequences)
    st.undo()
    assert len(st.doc.sequences) < n


@pytest.mark.parametrize("fps", RATES)
def test_round_trip_edl(engine, rich, tmp_path, fps):
    st = rich(fps)
    r = go(engine, st, tmp_path / "cut.edl")
    assert set(r["files"]) == {"v1", "v2", "a1"}
    want = [x for x in line(st.doc, st.doc.seq(), ("video",)) if x[4]]
    got = []
    for t in ("v1", "v2"):
        _, seq = back(engine, st, r["files"][t], fps=fps)
        got += line(st.doc, seq, ("video",))
    ramp = [x for x in want if x[2] == 170]
    same([x for x in want if x not in ramp], [x for x in sorted(got, key=lambda x: (x[0], x[2], x[1])) if x[2] != 170], slack=1.1)
    text = Path(r["files"]["v1"]).read_bytes().decode()
    assert "\r\n" in text and "* * FREEZE FRAME" in text and "D    012" in text


# --------------------------------------------------------------------------- FCPXML


def fcp(engine, st, tmp_path, name="x.fcpxml"):
    go(engine, st, tmp_path / name)
    return ET.parse(tmp_path / name).getroot()


@pytest.mark.skipif(not any(p and Path(p).exists() for p in DTDS), reason="Apple's FCPXML DTD is not on this machine (set FCPXML_DTD)")
@pytest.mark.parametrize("fps", RATES)
def test_fcpxml_is_valid(engine, rich, tmp_path, fps):
    st = rich(fps)
    go(engine, st, tmp_path / "x.fcpxml")
    dtd = next(p for p in DTDS if p and Path(p).exists())
    r = subprocess.run(["xmllint", "--noout", "--dtdvalid", dtd, str(tmp_path / "x.fcpxml")], capture_output=True, text=True, check=False)
    assert r.returncode == 0, r.stderr[:2000]


@pytest.mark.parametrize("fps", [23.976, 29.97, 25])
def test_fcpxml_times_sit_on_frames(engine, rich, tmp_path, fps):
    st = rich(fps)
    root = fcp(engine, st, tmp_path)
    rate = dx.rate_of(fps)
    for sp in root.iter("spine"):
        at = Fraction(0)
        for e in sp:
            off, dur = (Fraction(e.get(k).rstrip("s")) for k in ("offset", "duration"))
            assert (off * rate).denominator == 1 and (dur * rate).denominator == 1
            if e.tag != "transition":  # storylines have no holes and no overlaps
                assert off == at
                at += dur
    for t in (x for e in root.iter() for x in e.attrib.values() if x.endswith("s") and "/" in x and x[0].isdigit()):
        assert Fraction(t.rstrip("s")).denominator < 2**31


def test_fcpxml_units(engine, rich, tmp_path):
    st = rich(30)
    root = fcp(engine, st, tmp_path)
    img = next(e for e in root.iter("video") if e.get("name") == "still & life.png")
    t = img.find("adjust-transform")
    # 300,200 on a 1280x720 canvas: 340 px left of and 160 px above the centre, in percent of the height
    assert [round(float(x), 3) for x in t.get("position").split()] == [-47.222, 22.222]
    assert t.get("rotation") == "-15" and t.get("scale") == "0.5 0.5"  # counter-clockwise is positive
    assert img.find("adjust-blend").get("amount") == "0.8"
    assert float(img.find("adjust-crop/trim-rect").get("left")) == pytest.approx(400 * 0.1 / 300 * 100, abs=0.01)
    fast = next(e for e in root.iter("asset-clip") if e.find("timeMap") is not None)
    a, b = fast.findall("timeMap/timept")
    assert (a.get("time"), a.get("value")) == ("0s", "0s") and Fraction(b.get("value").rstrip("s")) == 2 * Fraction(b.get("time").rstrip("s"))
    assert fast.get("start") == "1s"  # source second 2 at double speed
    srcs = [e.get("src") for e in root.iter("media-rep")]
    assert all(s.startswith("file:///") and " " not in s and "#" not in s for s in srcs)
    assert {dx.path_from(s) for s in srcs} >= {a.path for a in st.doc.assets.values()}
    off = next(e for e in root.iter("asset-clip") if e.get("enabled") == "0")
    assert off.findtext("note") == "off & out"
    assert root.find(".//chapter-marker").get("value") == "Ch" and root.find(".//marker[@completed]").get("value") == "fix <this>"


def test_fcpxml_ramp_follows_the_curve(engine, rich, tmp_path):
    st = rich(30)
    fcp(engine, st, tmp_path)
    _, seq = back(engine, st, tmp_path / "x.fcpxml")
    old = st.doc.seq().find("c6")[1]
    new = next(c for t in seq.tracks for c in t.clips if c.retime.remap is not None)
    for i in range(40):
        assert source_time(new, i / 30, None, 0.0) == pytest.approx(source_time(old, i / 30, None, 0.0), abs=0.25 / 30)


def test_fcpxml_text_and_sound_survive(engine, rich, tmp_path):
    st = rich(30)
    go(engine, st, tmp_path / "x.fcpxmld")  # the bundle form Final Cut itself exports
    assert (tmp_path / "x.fcpxmld" / "Info.fcpxml").exists()
    _, seq = back(engine, st, tmp_path / "x.fcpxmld")
    every = [c for t in seq.tracks for c in t.clips]
    t = next(c for c in every if c.kind == "text")
    assert t.text.text == 'Hello <World> & "co"' and t.text.color.upper() == "#FFCC00" and t.text.size == pytest.approx(60, abs=0.5) and t.text.weight == 700
    assert t.transform.y == pytest.approx(600, abs=0.5)
    m = next(c for c in every if c.kind == "audio")
    assert m.audio.fade_in == 0.5 and m.audio.gain_db["kf"][0]["v"] == 0 and m.audio.gain_db["kf"][-1]["v"] == -12
    assert next(t.bus for t in seq.tracks if m in t.clips) == "music"
    img = next(c for c in every if c.kind == "image" and not c.name.startswith("Solid"))
    assert img.transform.rotation == 15 and img.transform.scale == 0.5 and img.transform.x == pytest.approx(300, abs=0.1) and img.opacity == 0.8
    assert img.crop.left == pytest.approx(0.1, abs=1e-4)


APPLE = """<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE fcpxml>
<fcpxml version="1.10">
 <resources>
  <format id="r1" name="FFVideoFormat1080p2398" frameDuration="1001/24000s" width="1920" height="1080"/>
  <format id="r5" name="FFVideoFormat720p24" frameDuration="100/2400s" width="1280" height="720"/>
  <effect id="r9" name="Basic Title" uid=".../Titles.localized/Bumper:Opener.localized/Basic Title.localized/Basic Title.moti"/>
  <asset id="r2" name="A" start="3600s" duration="6s" hasVideo="1" hasAudio="1" format="r5" audioSources="1" audioChannels="2" audioRate="48000"><media-rep kind="original-media" src="{A}"/></asset>
  <asset id="r3" name="gone" start="0s" duration="10s" hasVideo="1" format="r5"><media-rep kind="original-media" src="file:///Volumes/Nowhere/gone%20clip.mov"/></asset>
 </resources>
 <library><event name="E"><project name="P">
  <sequence format="r1" tcStart="3600s" tcFormat="NDF"><spine>
   <asset-clip ref="r2" offset="3600s" start="3601s" duration="24024/24000s" format="r5" audioRole="dialogue">
    <conform-rate srcFrameRate="24"/>
    <adjust-transform position="-10 10"><param name="position"><keyframeAnimation><keyframe time="3601s" value="-5 10"/><keyframe time="3602s" value="10 20"/></keyframeAnimation></param></adjust-transform>
    <adjust-volume amount="-3dB"/>
    <title ref="r9" lane="1" offset="86436012/24000s" start="3600s" duration="12012/24000s"><text><text-style ref="ts1">Big</text-style><text-style ref="ts2"> small</text-style></text>
     <text-style-def id="ts1"><text-style font="Helvetica" fontSize="72" fontFace="Bold Italic" fontColor="1 0 0 1" alignment="center"/></text-style-def>
     <text-style-def id="ts2"><text-style font="Helvetica" fontSize="36" fontFace="Regular" fontColor="0 0 1 1" alignment="center"/></text-style-def></title>
    <marker start="86436012/24000s" duration="1001/24000s" value="M" completed="1"/>
    <marker start="3700s" duration="1001/24000s" value="hidden"/>
   </asset-clip>
   <transition name="Cross Dissolve" offset="86418018/24000s" duration="12012/24000s"/>
   <gap name="Gap" offset="86424024/24000s" start="3600s" duration="24024/24000s">
    <asset-clip ref="r2" lane="-1" offset="86406006/24000s" start="3600s" duration="12012/24000s" srcEnable="audio" audioRole="music.music-1"/>
   </gap>
   <clip name="slow" offset="86448048/24000s" start="7202s" duration="24024/24000s"><timeMap><timept time="7200s" value="3600s" interp="smooth2"/><timept time="7212s" value="3606s" interp="smooth2"/></timeMap>
    <video ref="r2" offset="3600s" start="3600s" duration="6s"/></clip>
   <asset-clip ref="r3" offset="86472072/24000s" start="2s" duration="24024/24000s"/>
  </spine></sequence>
 </project></event></library>
</fcpxml>"""


def test_fcpxml_from_final_cut(engine, rich, shots, tmp_path):
    """Timecode origins, rate conforming, anchored clips, wrapped clips and offline media, as Final Cut writes them."""
    st = rich(24)
    f = tmp_path / "fromfcp.fcpxml"
    f.write_text(APPLE.replace("{A}", shots["v24"].as_uri()))
    r, seq = back(engine, st, f)
    g = dx.Grid(seq.fps)
    clips = {(c.kind, g.f(c.start)): (t, c) for t in seq.tracks for c in t.clips}
    assert set(clips) == {("video", 0), ("text", 12), ("audio", 30), ("video", 48), ("video", 72)}
    a = clips["video", 0][1]
    assert a.src_in == 1.0 and a.duration == pytest.approx(1.001, abs=1e-3)
    assert a.retime.speed == pytest.approx(1000 / 1001, abs=1e-5)  # 24 conformed to 23.976
    assert a.audio.gain_db == -3 and a.transform.x["kf"][0] == {"t": 0.0, "v": 960 - 54.0} and a.transform.y["kf"][1]["v"] == 540 - 216.0
    assert a.transition_out.duration == pytest.approx(0.5, abs=0.01)
    t = clips["text", 12][1]
    assert t.text.text == "Big small" and t.text.color == "#0000FF" and t.text.spans[0].size == 2 and t.text.spans[0].italic
    slow = clips["video", 48][1]
    assert slow.retime.speed == 0.5 and slow.src_in == pytest.approx(1.0, abs=1e-6) and slow.audio.mute
    assert [m.name for m in seq.markers] == ["M"] and seq.markers[0].kind == "todo"
    assert next(t.bus for t in seq.tracks if t.type == "audio") == "music"
    assert r["missing_media"][0]["name"] == "gone clip.mov"
    assert st.doc.asset(clips["video", 72][1].asset).path == "/Volumes/Nowhere/gone clip.mov"


def test_missing_media_is_found_by_name_and_length(engine, rich, shots, tmp_path):
    st = rich(24)
    d = tmp_path / "archive" / "deep"
    d.mkdir(parents=True)
    f = tmp_path / "x.fcpxml"
    f.write_text(APPLE.replace("{A}", "file:///Volumes/Nowhere/wanted.mov"))
    shutil.copy(shots["v30"], d / "wanted.mov")  # right name, wrong length
    r, _ = back(engine, st, f, media_folders=[str(tmp_path / "archive")])
    assert any(m["name"] == "wanted.mov" and "rejected" in m for m in r["missing_media"])
    st.undo()
    shutil.copy(shots["v24"], d / "wanted.mov")
    r, _ = back(engine, st, f, media_folders=[str(tmp_path / "archive")])
    assert r["relinked"] == [{"name": "wanted.mov", "path": str(d / "wanted.mov")}]


# --------------------------------------------------------------------------- Premiere XML


def test_xmeml_matches_premiere_conventions(engine, rich, tmp_path):
    st = rich(29.97)
    go(engine, st, tmp_path / "x.xml")
    root = ET.parse(tmp_path / "x.xml").getroot()
    seq = root.find("sequence")
    assert root.get("version") == "5" and seq.findtext("rate/timebase") == "30" and seq.findtext("rate/ntsc") == "TRUE"
    kids = list(seq.find("media/video/track"))
    tn = next(k for k in kids if k.tag == "transitionitem")
    i = kids.index(tn)
    a, b = kids[i - 1], kids[i + 1]
    val = lambda e, t: int(e.findtext(t))
    # Around a transition the edges are -1, and in/out reach to the far side of it
    assert val(a, "end") == val(b, "start") == -1
    assert val(a, "start") + val(a, "out") - val(a, "in") == val(tn, "end") and val(b, "end") - (val(b, "out") - val(b, "in")) == val(tn, "start")
    urls = [e.text for e in root.iter("pathurl")]
    assert urls and all(u.startswith("file://localhost/") and " " not in u for u in urls)
    assert {dx.path_from(u) for u in urls} >= {str(p) for p in (Path(st.doc.asset("as_v30").path), Path(st.doc.asset("as_img").path))}
    ids = {e.get("id"): e for e in root.iter("clipitem")}
    linked = [ids[ln.findtext("linkclipref")] for ln in a.iter("link")]
    assert [e.get("premiereChannelType") for e in linked] == [None, "mono"]
    with st.edit("stereo") as doc:
        doc.assets["as_v30"].info["audio"][0]["channels"] = 2
    go(engine, st, tmp_path / "stereo.xml")
    two = ET.parse(tmp_path / "stereo.xml").getroot()
    ids = {e.get("id"): e for e in two.iter("clipitem")}
    linked = [ids[ln.findtext("linkclipref")] for ln in next(two.iter("clipitem")).iter("link")]
    assert [(e.get("premiereChannelType"), e.findtext("sourcetrack/trackindex")) for e in linked] == [(None, None), ("stereo", "1"), ("stereo", "2")]
    img = next(e for e in root.iter("clipitem") if e.findtext("name") == "still & life.png")
    basic = next(e for e in img.iter("effect") if e.findtext("effectid") == "basic")
    p = {x.findtext("parameterid"): x for x in basic.findall("parameter")}
    assert float(p["scale"].findtext("value")) == pytest.approx(0.5 * 720 / 300 * 100)  # percent of the picture's own pixels
    assert float(p["rotation"].findtext("value")) == 15
    assert float(p["center"].findtext("value/horiz")) == pytest.approx((300 - 640) / 400) and float(p["center"].findtext("value/vert")) == pytest.approx((200 - 360) / 300)


def test_xmeml_speed_as_premiere_reads_it(engine, rich, tmp_path):
    st = rich(30)
    go(engine, st, tmp_path / "x.xml")
    root = ET.parse(tmp_path / "x.xml").getroot()
    ids = {e.get("id"): e for e in root.iter("clipitem")}
    fast = next(e for e in ids.values() if any(x.findtext("effectid") == "timeremap" for x in e.iter("effect")))
    # two seconds in at double speed: thirty retimed frames, with the ticks still in real source time
    assert [fast.findtext(k) for k in ("in", "out", "duration")] == ["30", "60", "150"]
    assert [int(fast.findtext(k)) for k in ("pproTicksIn", "pproTicksOut")] == [2 * 254016000000, 4 * 254016000000]
    graph = next(p for p in fast.iter("parameter") if p.findtext("parameterid") == "graphdict")
    assert [(k.findtext("when"), k.findtext("value")) for k in graph.findall("keyframe")] == [("0", "0"), ("30", "60"), ("60", "120"), ("150", "300")]
    for ln in fast.iter("link"):  # links point at the right place on the right track, counting transitions
        kind, track, spot = ln.findtext("mediatype"), int(ln.findtext("trackindex")), int(ln.findtext("clipindex"))
        items = [k for k in root.findall(f"sequence/media/{kind}/track")[track - 1] if k.tag in ("clipitem", "generatoritem", "transitionitem")]
        assert items[spot - 1].get("id") == ln.findtext("linkclipref")
    sound = next(ids[ln.findtext("linkclipref")] for ln in fast.iter("link") if ln.findtext("mediatype") == "audio")
    assert next(e for e in sound.iter("effect") if e.findtext("effectid") == "timeremap").findtext("mediatype") == "audio"
    assert next(e for e in root.iter("file") if e.find("pathurl") is not None).findtext("pathurl").count("&") == 1  # & stays bare: Premiere does not decode %26


def test_xmeml_items_at_their_own_rate(engine, rich, shots, tmp_path):
    """A dissolve between items that count in/out at 15 fps on a 30 fps sequence, with Premiere's cut position."""
    st = rich(30)
    r15, r30 = (f"<rate><timebase>{n}</timebase><ntsc>FALSE</ntsc></rate>" for n in (15, 30))
    file = f'<file id="f1"><name>v</name><pathurl>file://localhost{shots["v30"]}</pathurl>{r30}<duration>300</duration><media><video/></media></file>'.replace("&", "&amp;").replace("'A' <1>", "'A' &lt;1&gt;")
    (tmp_path / "r.xml").write_text(
        f"<xmeml version='4'><sequence id='s'><name>S</name>{r30}<media><video><track>"
        f"<clipitem id='a'>{r15}<start>0</start><end>-1</end><in>15</in><out>47</out>{file}</clipitem>"
        f"<transitionitem><start>40</start><end>64</end><alignment>center</alignment>{r30}<effect><name>Cross Dissolve</name></effect></transitionitem>"
        f"<clipitem id='b'>{r15}<start>-1</start><end>100</end><in>30</in><out>60</out><file id='f1'/></clipitem></track></video></media></sequence></xmeml>"
    )
    _, seq = back(engine, st, tmp_path / "r.xml")
    a, b = seq.tracks[0].clips
    assert (a.src_in, round(a.end * 30), round(b.start * 30), round(b.end * 30)) == (1.0, 52, 52, 100)
    assert b.src_in == pytest.approx(2 + 12 / 30, abs=1e-5) and round(b.transition_in.duration * 30) == 24 and b.transition_in.align == 0.5


def test_xmeml_keeps_picture_and_sound_together(engine, rich, tmp_path):
    st = rich(25)
    go(engine, st, tmp_path / "x.xml")
    _, seq = back(engine, st, tmp_path / "x.xml")
    every = [c for t in seq.tracks for c in t.clips]
    assert sum(c.kind == "audio" for c in every) == 1  # linked sound went back to its picture, only the music is separate
    c2 = next(c for c in every if c.transition_in and c.audio.gain_db)
    assert c2.audio.gain_db == pytest.approx(-6, abs=0.01) and not c2.audio.mute
    img = next(c for c in every if c.kind == "image")
    assert img.transform.x == pytest.approx(300, abs=0.05) and img.transform.scale * 300 == pytest.approx(360, abs=0.1)


# --------------------------------------------------------------------------- OTIO, EDL and the small ones


def test_otio_loses_nothing(engine, rich, tmp_path):
    st = rich(29.97)
    with st.edit("more") as doc:
        c = doc.seq().find("c1")[1]
        c.effects = [Effect(type="gaussian_blur", params={"radius": 4})]
        c.anim_in = AnimPreset(type="fade")
        doc.seq().tracks[1].opacity = 0.5
        doc.seq().tracks[2].duck = {"under": ["v1"], "amount_db": -9}
    go(engine, st, tmp_path / "x.otio")
    _, seq = back(engine, st, tmp_path / "x.otio")
    old = st.doc.seq().model_dump(mode="json", exclude={"id", "name"})
    new = seq.model_dump(mode="json", exclude={"id", "name"})
    for s in (old, new):
        for t in s["tracks"]:
            for c in t["clips"]:
                c["sequence"] = bool(c["sequence"])
    assert new == old
    otio = pytest.importorskip("opentimelineio")
    tl = otio.adapters.read_from_file(str(tmp_path / "x.otio"))
    assert tl.tracks[0].range_of_child_at_index(0).duration.value == 40
    first = next(iter(tl.tracks[0].find_clips()))
    assert first.media_reference.available_range.duration.rate == 30 and first.source_range.start_time.to_seconds() == 1.0
    assert tl.duration().value == 280


def test_otio_changed_elsewhere(engine, rich, tmp_path):
    otio = pytest.importorskip("opentimelineio")
    st = rich(30)
    go(engine, st, tmp_path / "x.otio")
    tl = otio.adapters.read_from_file(str(tmp_path / "x.otio"))
    c = next(iter(tl.tracks[0].find_clips()))  # trim ten frames off the first clip's head
    r = c.source_range
    c.source_range = otio.opentime.TimeRange(r.start_time + otio.opentime.RationalTime(10, 30), r.duration - otio.opentime.RationalTime(10, 30))
    otio.adapters.write_to_file(tl, str(tmp_path / "y.otio"))
    _, seq = back(engine, st, tmp_path / "y.otio")
    a, b = seq.tracks[0].clips[:2]
    assert round(a.duration * 30) == 30 and a.src_in == pytest.approx(1 + 10 / 30, abs=1e-5) and round(b.start * 30) == 30


def test_otio_from_another_program(engine, rich, shots, tmp_path):
    st = rich(24)
    rt = lambda v, r=24: {"OTIO_SCHEMA": "RationalTime.1", "rate": r, "value": v}
    rng = lambda a, n: {"OTIO_SCHEMA": "TimeRange.1", "start_time": rt(a), "duration": rt(n)}
    ref = {"OTIO_SCHEMA": "ExternalReference.1", "target_url": str(shots["v24"]), "available_range": rng(86400, 144), "metadata": {}, "name": None}
    clip = lambda a, n, fx=(): {"OTIO_SCHEMA": "Clip.1", "name": "s", "source_range": rng(a, n), "effects": list(fx), "markers": [], "media_reference": ref, "metadata": {}}
    kids = [
        clip(86424, 24), {"OTIO_SCHEMA": "Transition.1", "name": "", "transition_type": "SMPTE_Dissolve", "in_offset": rt(4), "out_offset": rt(4), "metadata": {}},
        clip(86400, 24, [{"OTIO_SCHEMA": "LinearTimeWarp.1", "time_scalar": 2.0, "effect_name": "", "name": "", "metadata": {}}]),
        {"OTIO_SCHEMA": "Gap.1", "source_range": rng(0, 12), "metadata": {}, "effects": [], "markers": [], "name": ""}, clip(86448, 12),
    ]  # fmt: skip
    top = {"OTIO_SCHEMA": "Timeline.1", "name": "T", "metadata": {}, "tracks": {"OTIO_SCHEMA": "Stack.1", "name": "tracks", "children": [{"OTIO_SCHEMA": "Track.1", "kind": "Video", "name": "V1", "children": kids, "metadata": {}}], "metadata": {}}}
    (tmp_path / "o.otio").write_text(json.dumps(top))
    _, seq = back(engine, st, tmp_path / "o.otio")
    a, b, c = seq.tracks[0].clips
    assert (a.src_in, b.src_in, c.src_in) == (1.0, 0.0, 2.0) and b.retime.speed == 2 and seq.fps == 24
    assert b.transition_in.align == 0.5 and round(b.transition_in.duration * 24) == 8 and round(c.start * 24) == 60


def test_edl_lines(engine, rich, tmp_path):
    st = rich(24)
    go(engine, st, tmp_path / "x.edl", track="v1")
    rows = (tmp_path / "x.edl").read_text().splitlines()
    ev = [r for r in rows if r[:3].isdigit()]
    assert ev[0] == "001  SHOTA1   AA/V  C        00:00:01:00 00:00:02:10 01:00:00:00 01:00:01:10"
    # the dissolve starts six frames before the cut: outgoing half without length, then the incoming clip
    assert ev[1].endswith("C        00:00:02:10 00:00:02:10 01:00:01:10 01:00:01:10")
    assert ev[2].split()[3:5] == ["D", "012"] and ev[2].endswith("00:00:01:07 00:00:02:19 01:00:01:10 01:00:02:22")
    m2 = [r for r in rows if r.startswith("M2")]
    assert m2[0].split()[1:] == ["SHOTA1", "048.0", "00:00:02:00"] and m2[1].split()[2] == "-012.0" and m2[2].split()[2] == "000.0"


def test_edl_from_elsewhere(engine, rich, tmp_path):
    st = rich(24)
    (tmp_path / "e.edl").write_text(
        "TITLE: reel one\nFCM: NON-DROP FRAME\n\n001  AX V     C        00:00:01:00 00:00:02:00 01:00:00:00 01:00:01:00\n* FROM CLIP NAME:  naïve; b+c=d.mov\n"
        "002  AX V     C        00:00:02:00 00:00:02:00 01:00:01:00 01:00:01:00\n002  BX V     D    010 00:00:03:00 00:00:04:00 01:00:01:00 01:00:02:00\n* TO CLIP NAME:  lost.mov\n"
    )
    r, seq = back(engine, st, tmp_path / "e.edl")
    a, b = seq.tracks[0].clips
    assert seq.fps == 24 and a.asset == "as_v24" and a.src_in == 1.0 and a.duration == 1.0
    assert b.transition_in.align == 0 and round(b.transition_in.duration * 24) == 10 and r["missing_media"][0]["name"] == "lost.mov"


def test_csv_srt_cube(engine, rich, tmp_path):
    st = rich(25)
    go(engine, st, tmp_path / "m.csv")
    rows = list(csv.DictReader((tmp_path / "m.csv").open(encoding="utf-8-sig")))
    assert [r["timecode"] for r in rows] == ["00:00:01:20", "00:00:03:05", "00:00:04:20"] and rows[1]["kind"] == "chapter"
    r = go(engine, st, tmp_path / "s.csv", list="shots")
    assert r["rows"] == 14
    go(engine, st, tmp_path / "look.cube", look="teal_and_orange", size=17)
    assert "LUT_3D_SIZE 17" in (tmp_path / "look.cube").read_text()[:200]
    (tmp_path / "c.srt").write_text("1\n00:00:01,000 --> 00:00:02,000\nHello\n\n2\n00:00:02,500 --> 00:00:03,000\nthere\n")
    r = go(engine, st, tmp_path / "c.srt", "import")
    c = st.doc.seq().find(r["clip"])[1]
    assert c.kind == "captions" and [w.text for w in c.captions.cues] == ["Hello", "there"]
    r = go(engine, st, tmp_path / "out.vtt")
    assert "00:00:01.000 --> 00:00:02.000\nHello" in (tmp_path / "out.vtt").read_text()


KINDS = {
    "adjustment": {"effects": [{"type": "gaussian_blur"}]}, "gradient": {"gradient": {"colors": ["#FF0000", "#0000FF"]}}, "generator": {"generator": {"type": "noise"}}, "html": {"html": {"html": "<b>x</b>"}},
    "shape": {}, "null": {}, "solid": {"color": "#10203080"}, "text": {"text": {"text": "A\u0007 long title that has to wrap somewhere", "max_width": 300}}, "svg": {}, "video": {"asset": "as_v30"},
    "image": {"asset": "as_img"}, "sequence": {"sequence": "nest"}, "captions": {"captions": {"source": "cues", "cues": [{"t0": 0, "t1": 1, "text": "Hi there"}]}},
}  # fmt: skip


@pytest.mark.parametrize("ext", ["fcpxml", "xml", "otio", "edl"])
def test_every_kind_of_clip(run, engine, rich, tmp_path, ext):
    """Through the tool itself: each kind is either in the file or named as left out."""
    st = rich(30)
    with st.edit("kinds") as doc:
        m = doc.seq()
        m.tracks[1].clips = []
        m.tracks[0].clips = [C(id=f"k_{k}", kind=k, start=i, duration=1, **v) for i, (k, v) in enumerate(KINDS.items())]
    r = run("interchange", project=st.doc.id, action="export", path=str(tmp_path / f"k.{ext}")).data
    lost = {i for x in r["not_carried_over"] for i in x["clips"]}
    r = run("interchange", project=st.doc.id, action="import", path=str(tmp_path / f"k.{ext}"), options={"fps": 30} if ext == "edl" else {}).data
    seq = st.doc.seq(r["sequence"])
    there = {round(c.start) for t in seq.tracks for c in t.clips if t.type == "video"}
    for i, k in enumerate(KINDS):
        assert i in there or f"k_{k}" in lost or k == "null", k
    if ext in ("fcpxml", "xml"):
        text = next(c.text.text for t in seq.tracks for c in t.clips if c.kind == "text" and c.start == 7)
        assert "\n" in text and text.replace("\n", " ") == "A long title that has to wrap somewhere"


def test_mistakes_are_explained(engine, rich, tmp_path):
    st = rich(25)
    for path, action, options, msg in (
        ("x.docx", "export", {}, "Cannot export .docx"), ("x.csv", "import", {}, "Cannot import .csv"), ("x.edl", "export", {"flaten": True}, "Unknown option 'flaten'"),
        ("no.fcpxml", "import", {}, "File not found"), ("x.cube", "export", {}, "options.look"), ("x.fcpxml", "export", {"flatten": ["nope"]}, "Cannot flatten nope"),
    ):  # fmt: skip
        with pytest.raises(UserError, match=msg.replace(".", r"\.")):
            go(engine, st, tmp_path / path, action, **options)
    before = st.dump()
    for name, text, msg in (("a.fcpxml", "<xmeml/>", "not an FCPXML"), ("b.xml", "<a><b></a>", "well-formed"), ("c.otio", "{", "not valid OTIO"), ("d.edl", "hello", "no edit events"), ("e.fcpxml", '<!DOCTYPE a [<!ENTITY x "y">]><fcpxml/>', "entities")):
        (tmp_path / name).write_text(text)
        with pytest.raises(UserError, match=msg):
            go(engine, st, tmp_path / name, "import")
    assert st.dump() == before


def test_losses_are_named(engine, rich, tmp_path):
    st = rich(30)
    with st.edit("extras") as doc:
        m = doc.seq()
        m.find("c1")[1].effects = [Effect(type="gaussian_blur")]
        m.find("c3")[1].masks = [Mask(type="ellipse")]
        m.find("o1")[1].blend = "hue"
        m.tracks[1].clips.append(C(id="sh", kind="shape", start=20, duration=1))
    for ext in ("fcpxml", "xml", "edl", "otio"):
        lost = {x["what"]: x["clips"] for x in go(engine, st, tmp_path / f"x.{ext}")["not_carried_over"]}
        text = json.dumps(lost)
        assert "c1" in next(v for k, v in lost.items() if "gaussian_blur" in k)
        assert "c3" in next(v for k, v in lost.items() if "masks" in k)
        assert "hue" in text and any("shape" in k and "sh" in v for k, v in lost.items())


# --------------------------------------------------------------------------- rendering and bundles


def test_flatten(engine, rich, tmp_path):
    from conftest import frames_of

    st = rich(30, 320, 180)
    with st.edit("extras") as doc:
        m = doc.seq()
        m.tracks[1].clips = [
            C(id="cap", kind="captions", start=0, duration=0.5, captions={"source": "cues", "cues": [{"t0": 0, "t1": 0.5, "text": "Hi"}]}),
            C(id="fx", kind="video", asset="as_v30", start=1, duration=0.5, src_in=2, effects=[{"type": "gaussian_blur", "params": {"radius": 0}}], transition_out={"type": "crossfade", "duration": 0.2}),
        ]
        doc.sequences["nest"].tracks = doc.sequences["nest"].tracks[:1]
    r = go(engine, st, tmp_path / "f.fcpxml", flatten=True)
    assert {x["clip"] for x in r["flattened"]} == {"cap", "fx"} and not r["not_carried_over"]
    root = ET.parse(tmp_path / "f.fcpxml").getroot()
    refs = {dx.path_from(e.get("src")) for e in root.iter("media-rep")}
    for x in r["flattened"]:
        assert x["file"] in refs and Path(x["file"]).parent == tmp_path / "f media"
        a = probe(x["file"])
        assert a.has_alpha and a.info["codec"] == "prores" and a.duration == pytest.approx(0.5, abs=0.001)
    fx = next(x["file"] for x in r["flattened"] if x["clip"] == "fx")
    assert frames_of(fx) == list(range(60, 75))
    assert st.doc.seq().find("fx")[1].asset == "as_v30"  # the project itself is untouched


def test_bundle(engine, rich, shots, tmp_path):
    from conftest import frames_of
    from framewright.core import transcript as tx

    st = rich(30, 320, 180)
    with st.edit("short") as doc:
        m = doc.seq()
        m.tracks[0].clips = [C(id="c1", kind="video", asset="as_v30", start=0, duration=1, src_in=6.5), C(id="c2", kind="video", asset="as_v30", start=1, duration=0.5, src_in=7.0, retime={"speed": 0.5})]
        m.tracks[1].clips = [C(id="o1", kind="image", asset="as_img", start=0, duration=0.2, transform={"scale": 0.1, "x": 5, "y": 5})]
        m.tracks[2].clips = []
    tx.save(st.doc, "as_v30", {"lang": "en", "words": [{"t0": 0.5, "t1": 0.9, "text": "early"}, {"t0": 6.6, "t1": 6.9, "text": "kept"}]})
    whole = go(engine, st, tmp_path / "whole.zip")
    assert whole["media_files"] == 3 and whole["unused_media_left_out"] == [shots["v2997"].name]
    small = go(engine, st, tmp_path / "small.zip", trim=True, handles=0.5)
    assert small["mb"] <= whole["mb"] and small["trimmed"]
    from framewright.render.export import export

    want = frames_of(export(st.doc, "main", str(tmp_path / "a.mp4"), "h264_fast", {"no_audio": True})["path"])
    for f in ("whole.zip", "small.zip"):
        r = dx.run(engine, "ignored", "import", str(tmp_path / f), None, {"name": f"Copy of {f}"})
        n = engine.store(r["project"])
        assert n.doc.id != st.doc.id and all(Path(a.path).is_relative_to(n.folder) and Path(a.path).exists() for a in n.doc.assets.values())
        assert frames_of(export(n.doc, "main", str(tmp_path / f"{f}.mp4"), "h264_fast", {"no_audio": True})["path"]) == want
        words = [w.text for w in tx.timeline_words(n.doc, n.doc.seq())]
        assert words == ["kept"]


def test_bundle_refuses_strange_zips(engine, tmp_path):
    import zipfile

    with zipfile.ZipFile(tmp_path / "x.zip", "w") as z:
        z.writestr("hello.txt", "x")
    with pytest.raises(UserError, match="not a Framewright project"):
        dx.run(engine, "p", "import", str(tmp_path / "x.zip"))
    with zipfile.ZipFile(tmp_path / "y.zip", "w") as z:
        z.writestr("project.json", json.dumps({"id": "evil", "name": "evil zip", "sequences": {"main": {"id": "main"}}, "active": "main"}))
        z.writestr("media/../../../escaped.txt", "x")
    r = dx.run(engine, "p", "import", str(tmp_path / "y.zip"))
    assert not list(engine.library.root.parent.rglob("escaped.txt")) and r["media_files"] == 0


def test_new_features_are_named_as_lost(run, tmp_path):
    """Nothing disappears silently on the way to another editor."""
    p = run("project_create", name="lost", format="320x180", fps=30).data["project"]
    run("edit", project=p, ops=[
        {"op": "add", "shape": {"shape": "star", "w": 90, "h": 90}, "at": 0, "duration": 2, "name": "star"}, {"op": "shape_operator", "clip": "star", "type": "twist", "amount": 40},
        {"op": "add", "text": "Follows", "at": 0, "duration": 2, "x": {"expr": 'clip("star").x + 20', "value": 100}}, {"op": "burn_in", "show": "timecode"}, {"op": "camera", "rotate_y": 10},
        {"op": "sound", "name": "mouse_click", "at": 0.5}, {"op": "set_bus", "name": "room", "fx": ["reverb"]},
    ])  # fmt: skip
    tr = "fx1"
    run("edit", project=p, ops=[{"op": "set_track", "track": tr, "sends": {"room": -9}, "surround": {"x": 1, "y": 0}}])
    said = str(run("interchange", project=p, action="export", path=str(tmp_path / "x.fcpxml")).data["not_carried_over"])
    for words in ("shape operators", "links to other clips", "updates itself", "tilt, orbit", "sends of track", "surround position"):
        assert words in said, words
