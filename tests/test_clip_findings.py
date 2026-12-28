"""What spoiled a real clip on 28 December 2026. Each one stays fixed."""

from __future__ import annotations

import json
import subprocess

import pytest

from framewright.core import transcript as tx
from framewright.core.paths import ffmpeg
from framewright.server.visual import SAFE

SAID = ["Guys", "dacă", "sunteți", "creatori", "de", "conținut", "ascultați", "puțin", "există", "o", "platformă", "nouă"]


@pytest.fixture
def talk(run, engine, project):
    """Ten seconds of footage with words, cut in two, and captions."""
    p, a, _ = project
    doc = engine.store(p).doc
    tx.save(doc, a, {"lang": "ro", "words": [{"t0": 0.2 + i * 0.4, "t1": 0.5 + i * 0.4, "text": w} for i, w in enumerate(SAID)], "text": " ".join(SAID)})
    tx.save(doc, a, {"lang": "en", "words": [{"t0": 0.2, "t1": 0.5, "text": "Guys"}]}, "en")
    run("edit", project=p, ops=[{"op": "add", "asset": a, "src_out": 3}, {"op": "add", "asset": a, "src_in": 3, "src_out": 5}, {"op": "captions", "style": "clean", "keywords": ["conținut"]}])
    return p, a


def captions(engine, p):
    return sorted((c for t in engine.store(p).doc.seq().tracks for c in t.clips if c.kind == "captions"), key=lambda c: c.start)


def shown(engine, p):
    from framewright.library.captions import pages_for

    d = engine.store(p).doc
    return " ".join(w.text for c in captions(engine, p) for q in pages_for(d, d.seq(), c)[0] for w in q.words)


def copy_of(run, p, src, dest, *how):
    subprocess.run([ffmpeg(), "-y", "-v", "error", "-i", str(src), *how, str(dest)], check=True)
    return run("media_import", project=p, paths=[str(dest)]).data["assets"][0].split()[0]


# ---- a file put in place of the footage


def test_an_enlarged_copy_brings_the_words_along(run, engine, talk, media, tmp_path):
    p, a = talk
    run("transcript_edit", project=p, asset=a, replace={"nouă": "nouă!"})
    was = shown(engine, p)
    big = copy_of(run, p, media["v30"], tmp_path / "hd.mp4", "-vf", "scale=640:360", "-c:v", "libx264", "-crf", "20", "-c:a", "aac", "-b:a", "128k")
    r = run("edit", project=p, ops=[{"op": "replace", "clip": f"asset:{a}", "asset": big}]).data
    assert "nouă!" in was and shown(engine, p) == was and "warnings" not in r
    assert r["results"]["words"].startswith("carried over")
    doc = engine.store(p).doc
    assert tx.load(doc, big)["words"] == tx.load(doc, a)["words"] and tx.load(doc, big, "en")["words"][0]["text"] == "Guys"


def test_other_footage_of_the_same_length_says_that_the_captions_are_empty(run, engine, talk, media, tmp_path):
    p, a = talk
    other = copy_of(run, p, media["v30"], tmp_path / "other.mp4", "-af", "areverse,asetrate=40000,aresample=48000,atempo=1.2", "-t", "10", "-c:v", "libx264", "-c:a", "aac")
    r = run("edit", project=p, ops=[{"op": "replace", "clip": f"asset:{a}", "asset": other}]).data
    assert shown(engine, p) == "" and "empty now" in str(r["warnings"]) and "media_transcribe" in str(r["warnings"])
    assert not tx.path_for(engine.store(p).doc, other).exists()


def test_captions_that_lose_a_part_of_their_words_are_named(run, engine, talk, media, tmp_path):
    p, a = talk
    other = copy_of(run, p, media["v24"], tmp_path / "short.mp4", "-c:v", "libx264", "-an")
    second = next(c for t in engine.store(p).doc.seq().tracks for c in t.clips if c.asset == a and c.start == 3)
    r = run("edit", project=p, ops=[{"op": "replace", "clip": second.id, "asset": other}]).data
    assert "no words from 0:03" in str(r["warnings"]) and "empty now" not in str(r["warnings"])


def test_a_dry_run_leaves_no_transcript_behind(run, engine, talk, media, tmp_path):
    p, a = talk
    big = copy_of(run, p, media["v30"], tmp_path / "hd.mp4", "-c:v", "libx264", "-c:a", "aac")
    run("edit", project=p, dry_run=True, ops=[{"op": "replace", "clip": f"asset:{a}", "asset": big}])
    assert not tx.path_for(engine.store(p).doc, big).exists()


def test_a_followed_face_stays_followed_on_the_copy(run, engine, talk, media, tmp_path):
    p, a = talk
    with engine.store(p).edit("track") as doc:
        doc.tracks_data["mt_1"] = {"asset": a, "t": [0, 10], "x": [0.2, 0.2], "y": [0.3, 0.3], "ref_t": 0}
    run("edit", project=p, ops=[{"op": "add", "text": "Ana", "at": 0, "duration": 2, "name": "label", "size": 30, "follow": {"track": "mt_1", "offset": [0, 0]}}])
    see = lambda: engine.frames(engine.store(p).doc, None, [1.0], 320, {c.id for t in engine.store(p).doc.seq().tracks for c in t.clips if c.name == "label"}, transparent=True)[0][..., 3]
    was = see()
    big = copy_of(run, p, media["v30"], tmp_path / "hd.mp4", "-vf", "scale=640:360", "-c:v", "libx264", "-c:a", "aac")
    run("edit", project=p, ops=[{"op": "replace", "clip": f"asset:{a}", "asset": big}])
    assert was.any() and abs(was.astype(int) - see()).max() <= 2


# ---- what an export says


def test_export_names_the_errors_that_check_finds(run, engine, talk, media, tmp_path):
    p, a = talk
    out = lambda **k: run("export", project=p, preset="h264_fast", wait=300, **k).data
    assert "errors" not in out(path=str(tmp_path / "good.mp4"))
    tx.path_for(engine.store(p).doc, a).unlink()
    r = out(path=str(tmp_path / "bad.mp4"))
    assert "Caption clip shows nothing" in r["errors"][0]["what"] and "export again" in r["note"] and (tmp_path / "bad.mp4").exists()
    both = out(path=str(tmp_path / "many"), versions=[{"sequence": "main"}, {"sequence": "main", "path": str(tmp_path / "2.mp4")}])
    assert all("Caption clip" in str(f["errors"]) for f in both["files"])
    run("edit", project=p, ops=[{"op": "trim", "clip": "kind:captions", "start": 2, "ripple": False}])
    assert "errors" not in out(path=str(tmp_path / "part.mp4"), range=[0, 1.5])  # the fault lies outside of this part


# ---- one set of captions


def test_captions_with_a_range_never_lie_on_the_first_set(run, engine, talk):
    p, _ = talk
    first = captions(engine, p)[0].id
    r = run("edit", project=p, ops=[{"op": "captions", "style": "hormozi", "start": 0, "end": 5}]).data["results"]
    (c,) = captions(engine, p)
    assert c.id == first and r["restyled"] == [first] and c.captions.style == "hormozi" and c.captions.keywords == ["conținut"]


def test_a_part_of_the_captions_gets_its_own_look(run, engine, talk):
    p, _ = talk
    r = run("edit", project=p, ops=[{"op": "captions", "style": "hormozi", "start": 1, "end": 3}]).data["results"]
    cs = captions(engine, p)
    assert [(c.start, c.end, c.captions.style) for c in cs] == [(0, 1, "clean"), (1, 3, "hormozi"), (3, 5, "clean")]
    assert len({c.id for c in cs}) == 3 and len(r["kept_their_style"]) == 2
    run("edit", project=p, ops=[{"op": "captions", "style": "netflix", "start": 0, "end": "end"}])
    assert [(c.start, c.end, c.captions.style) for c in captions(engine, p)] == [(0, 5, "netflix")]


def test_a_second_set_needs_a_track(run, engine, talk):
    p, _ = talk
    run("edit", project=p, ops=[{"op": "captions", "style": "clean", "start": 0, "end": 5, "lang": "en", "track": "English"}])
    assert len(captions(engine, p)) == 2


def test_written_captions_keep_their_times_when_a_part_changes(run, engine, project):
    p, a, _ = project
    run("edit", project=p, ops=[{"op": "add", "asset": a, "src_out": 6}, {"op": "captions", "cues": [[0, 1.8, "one"], [2, 3.8, "two"], [4, 5.8, "three"]], "style": "clean"}])
    run("edit", project=p, ops=[{"op": "captions", "cues": [[2, 3.8, "zwei"]], "style": "hormozi", "start": 2, "end": 4}])
    from framewright.library.captions import words_for

    d = engine.store(p).doc
    assert [(w.text, w.t0) for c in captions(engine, p) for w in words_for(d, d.seq(), c) if c.start <= w.t0 < c.end] == [("one", 0), ("zwei", 2), ("three", 4)]


# ---- where an app covers the picture


def test_a_post_leaves_more_room_than_an_ad():
    ad, post = SAFE["tiktok_ad"], SAFE["tiktok"]
    assert (ad.top, ad.bottom, ad.left, ad.right, ad.column, ad.below) == (240, 660, 120, 120, 300, 840)  # read from TikTok's own template
    line = (120, 1330, 860, 1435)  # captions at 0.72 of the height
    assert post.over(*line)[0] <= 0 and ad.over(*line)[0] > 100 and "bottom" in ad.over(*line)[1]
    assert ad.over(200, 700, 950, 830)[0] <= 0 and "buttons" in ad.over(200, 700, 950, 900)[1]  # the column begins lower
    for k in ("top", "bottom", "left", "right", "column"):
        assert getattr(SAFE["organic"], k) == max(getattr(SAFE[q], k) for q in ("tiktok", "reels", "shorts"))
        assert getattr(SAFE["ads"], k) >= max(getattr(SAFE[q], k) for q in ("tiktok_ad", "reels_ad", "shorts_ad"))


@pytest.mark.parametrize("style", ["hormozi", "clean", "tiktok"])
def test_captions_where_they_are_by_default_are_fine_for_a_post_and_named_for_an_ad(run, engine, media, style):
    p = run("project_create", name="tall", format="1080x1920").data["project"]
    a = run("media_import", project=p, paths=[str(media["v30"])]).data["assets"][0].split()[0]
    tx.save(engine.store(p).doc, a, {"lang": "ro", "words": [{"t0": 0.1 + i * 0.4, "t1": 0.4 + i * 0.4, "text": w} for i, w in enumerate(SAID)]})
    run("edit", project=p, ops=[{"op": "add", "asset": a, "src_out": 5, "fit": "cover"}, {"op": "captions", "style": style}])
    said = lambda where: [i["what"] for i in run("check", project=p, platform=where).data["issues"] if "Captions reach" in i["what"]]
    assert not said("tiktok") and not said(None)
    assert "an ad on TikTok" in said("tiktok_ad")[0]


def test_the_guide_draws_both_areas(run, engine, project):
    p, a, _ = project
    run("edit", project=p, ops=[{"op": "add", "asset": a, "src_out": 2}])
    post, ad = (run("view", project=p, times=[0], guides=[g]).images[0][0] for g in ("tiktok", "tiktok_ad"))
    assert post != ad


def test_descriptions_say_what_harms_a_face():
    from framewright.ai.registry import get
    from framewright.server import guide

    for t in ("upscale", "interpolate_frames"):
        d = json.dumps(get(t).detail(), ensure_ascii=False)
        assert "SeedVR2" in d or "invent" in d
        assert "face" in d
    assert "SeedVR2" in guide.START and "interpolate_frames with fps=30 first" not in guide.START

