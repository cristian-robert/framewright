"""Text that was burned into a video or photo: find it with its look, and take it out. Op replace_text sets the new words."""

from __future__ import annotations

import re
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import numpy as np

from ..core.errors import UserError
from ..core.model import Asset
from ..media.shown import bare
from . import _vision_textswap as ts
from ._vision_util import cuts_of
from .registry import Job, NewAsset, P, Result, check_params, get, tool
from .tools_vision import RANGE, bgra8, like, ocr, squash


def _read(img: np.ndarray, langs: list[str]) -> list[dict[str, Any]]:
    from ._vision_apple import apple

    return apple().call("vision", img=np.ascontiguousarray(img), do=["text"], langs=langs, min_height=0.0, words=True)["text"]


def _translate(blocks: list[ts.Block], to: str, source: str | None, job: Job) -> tuple[list[str], str]:
    from . import _speech_translate as tr
    from ._speech_text import guess_language

    dst = tr.code(to)
    texts = [" ".join(b.text.split()) for b in blocks]
    src = tr.code(source or guess_language(" ".join(texts))[0])
    if src.split("-")[0] == dst.split("-")[0]:
        raise UserError(f"The text already seems to be {tr.LANGS[dst]}", "Set source to its language, or leave 'to' empty and give the new words to op replace_text")
    # captions that follow each other in one place are read as one text; a title beside them is not part of the sentence
    chain: list[int] = []
    for i, b in enumerate(blocks):
        tall = (b.box[3] - b.box[1]) / max(1, len(b.lines))
        last = next((j for j in range(i - 1, -1, -1) if -0.1 < b.start - blocks[j].end < 1.0 and abs(b.box[3] - blocks[j].box[3]) < 0.4 * tall and abs(b.box[0] + b.box[2] - blocks[j].box[0] - blocks[j].box[2]) < 1.2 * tall and abs(b.look["size"] / blocks[j].look["size"] - 1) < 0.15), None)
        chain.append(chain[last] if last is not None else i)
    order = sorted((i for i, t in enumerate(texts) if re.search(r"[^\W\d_]{2}", t)), key=lambda i: (chain[i], i))  # figures stay as they are
    segs = [{"text": texts[i].capitalize() if texts[i].isupper() else texts[i], "t0": blocks[i].start, "t1": blocks[i].end, "speaker": str(chain[i])} for i in order]
    out = list(texts)
    for i, t in zip(order, tr.translate(segs, src, dst, lambda f, m: job.progress(0.9 + 0.1 * f, m)) if segs else [], strict=True):
        out[i] = t
    return out, src


@tool(
    "burned_text", "video,image", "Text that is part of the picture (burned-in captions, titles, labels): what it says, when, where, and how it is set, ready to be replaced",
    {
        "to": P(None, desc="Also translate it into this language, offline: code or English name, e.g. ro, en"),
        "source": P(None, desc="Language it is in; empty = guess"),
        "min_height": P(0.018, 0, 1, "Ignore lines smaller than this share of the frame height"),
        "every": P(0.25, 0.05, 5, "Video: seconds between looks; quick captions need 0.2"),
        **RANGE,
    },
    returns="numbered texts with time, box, font, size, colour, outline, plate, and how hard the background is to rebuild", category="search", models=("translategemma-4b",),
)  # fmt: skip
def burned_text(job: Job, asset: Asset, p: dict[str, Any]) -> Result:
    langs: list[str] = []
    if p["source"]:
        from . import _speech_translate as tr
        from ._vision_apple import apple

        c = tr.code(p["source"]).split("-")[0]
        langs = [k for k in apple().call("langs")["langs"] if k.split("-")[0] == c][:1]
    still = asset.kind == "image"
    quick = Job(out=job.out, on_progress=lambda f, m: job.on_progress(0.45 * f, m), is_cancelled=job.is_cancelled)
    found = ocr(quick, asset, check_params(get("ocr"), {"languages": langs or None, "min_height": p["min_height"], "words": True, **({} if still else {"every": p["every"], "start": p["start"], "end": p["end"]})})).sidecar["items"]
    found = [q for q in found if q["conf"] >= 0.4 and len(squash(q["text"])) > 1 and q["box"][3] - q["box"][1] >= p["min_height"]]
    if not found:
        raise UserError(f"No text found in {asset.name}", "Lower min_height for small text; media_tool ocr shows everything that can be read")
    bs: list[ts.Block]
    if still:
        img = bgra8(asset)[0][..., :3]
        H, W = img.shape[:2]
        bs = ts.blocks([{**q, "start": 0.0, "end": 0.0, "path": [[0.0, *q["box"]]]} for q in found], W, H)
        for b in bs:
            ts.study(b, [img], False)
            b.track = [[0.0, 0.0, 0.0, 1.0, 1.0, 1.0]]
            b.look["background"] = ts.difficulty(b, [img], 0.0)
    else:
        bs, W, H = _in_video(job, asset, found, p, langs)
    said: list[str] = []
    src = None
    if p["to"]:
        said, src = _translate(bs, p["to"], p["source"], job)
    rows, side, tracks = [], [], []
    for n, b in enumerate(bs, 1):
        k = b.look
        moves = len({(round(q[1], 1), round(q[2], 1), round(q[3], 3)) for q in b.track}) > 1
        side_align = ts.align(b, W)
        rows.append({
            "n": n, "text": b.text, **({"translated": said[n - 1]} if said else {}), **({} if still else {"start": round(b.start, 3), "end": round(b.end, 3)}), "box": [round(v, 4) for v in (b.box[0] / W, b.box[1] / H, b.box[2] / W, b.box[3] / H)],
            "font": f"{k['font']} {k['weight']}" + ("" if k["match"] >= 0.6 else " (nearest)"), "size_px": k["size"], "color": k["color"], **({"outline": k["stroke"]["color"]} if k["stroke"] else {}), **({"plate": k["plate"]["color"]} if k["plate"] else {}),
            "align": side_align, **({"moves": True} if moves else {}), "background": f"{k['background'][0]}: {k['background'][1]}",
        })  # fmt: skip
        side.append({**rows[-1], "look": k, "align": side_align, "moves": moves, "px": [round(v, 2) for v in b.box], "win": list(b.win), "hole": ts.png64(b.hole), "ink": ts.png64(b.ink), "track": [[round(v, 4) for v in q[:6]] for q in b.track], "lines": [q["text"] for q in b.lines], "ref_t": b.ref_t, "rects": [[q["box"][0] * W, q["box"][1] * H, q["box"][2] * W, q["box"][3] * H] for q in b.lines]})
        if moves:
            tracks.append({"name": f"{asset.name} text {n}", "kind": "point", "ref_t": round(b.ref_t, 4), "t": [q[0] for q in b.track], "x": [round(((b.box[0] + b.box[2]) / 2 + q[1]) / W, 5) for q in b.track], "y": [round(((b.box[1] + b.box[3]) / 2 + q[2]) / H, 5) for q in b.track], "scale": [round(q[3], 4) for q in b.track], "rotation": [0.0] * len(b.track)})
    odd = [r["n"] for r in rows if r.get("moves") and side[r["n"] - 1]["look"]["match"] < 0.5]
    data: dict[str, Any] = {"texts": rows[:60], "count": len(rows), **({"translated_from": src} if src else {})}
    if odd:
        data["maybe_scenery"] = f"Text {', '.join(map(str, odd[:20]))} moves and looks like no font: probably a sign or screen that was filmed. Leave those out of items."
    hard = [r["n"] for r in rows if r["background"].startswith("hard")]
    if hard:
        data["too_hard"] = f"Text {', '.join(map(str, hard[:20]))}: what is behind it can only be guessed (see background). It can be taken out, but look closely at the result; a plate under the new words (op replace_text plate=\"#...\") hides it."
    return Result(data=data, sidecar={"texts": side, "size": [W, H], "start": float(p["start"] or 0), "end": p["end"]}, tracks=tracks, use="Next: media_tool remove_text(params={'items': [numbers]}) takes them out, then op replace_text sets the new words.")


def _in_video(job: Job, asset: Asset, found: list[dict[str, Any]], p: dict[str, Any], langs: list[str]) -> tuple[list[ts.Block], int, int]:
    import cv2

    from ._vision_io import Source, span

    a, b = span(asset, p)
    src = Source(asset)
    W, H = src.size
    bs = ts.blocks([q for q in found if q["end"] - q["start"] > 0.2 or len(q["path"]) > 1], W, H)
    if not bs:
        raise UserError(f"No text stays long enough on screen in {asset.name}", "Set every=0.1 for very quick captions")
    seen: dict[float, np.ndarray] = {}

    def shot(t: float) -> np.ndarray:
        t = round(t, 4)
        if t not in seen:
            if len(seen) > 12:
                seen.pop(next(iter(seen)))
            seen[t] = src.one(t, "bgr24", (W, H))
        return seen[t]

    cuts = cuts_of(job, asset, a, b)
    stop = b if b is not None else asset.duration
    for i, q in enumerate(bs):
        job.progress(0.45 + 0.25 * i / len(bs), f"text {i + 1} of {len(bs)}")
        # a caption changes soon after it was last read, so stay a little inside
        inside = [r for r in q.path if q.start + 0.02 <= r[0] <= max(q.start, q.end - 0.5 * float(p["every"]))] or q.path
        if len(inside) == 1 and q.end - q.start > 0.6:  # stands still: one entry stands for the whole time
            inside = [[q.start + (q.end - q.start) * f, *inside[0][1:]] for f in (0.1, 0.3, 0.5, 0.7)]
        tall = float(np.median([(o["box"][3] - o["box"][1]) * H for o in q.lines]))
        mid = np.array([[(r[1] + r[3]) / 2, (r[2] + r[4]) / 2] for r in inside])
        rest = [np.flatnonzero(np.abs(mid - m).max(1) < 0.18 * tall) for m in mid]  # looks at which it stood in the same place
        most = max(rest, key=len)
        pick = [inside[j] for j in sorted({int(most[round(v)]) for v in np.linspace(0, len(most) - 1, min(5, len(most)))})]
        ref = pick[len(pick) // 2]
        q.ref_t = float(ref[0])
        for line in _read(cv2.cvtColor(shot(q.ref_t), cv2.COLOR_BGR2BGRA), langs):  # exact places of the lines and words in this very frame
            own = max(q.lines, key=lambda o: like(squash(o["text"]), squash(line["text"])))
            if like(squash(own["text"]), squash(line["text"])) > 0.75 and abs(line["box"][1] - own["box"][1]) < 0.25:
                own.update(box=line["box"], words=line.get("words") or own.get("words"), **({"text": line["text"]} if line["conf"] >= own["conf"] else {}))
        bx = [o["box"] for o in q.lines]
        q.box = (min(v[0] for v in bx) * W, min(v[1] for v in bx) * H, max(v[2] for v in bx) * W, max(v[3] for v in bx) * H)
        order = [pick.index(ref), *[j for j in range(len(pick)) if pick[j] is not ref]]
        ts.study(q, [shot(pick[j][0]) for j in order], True)
    ts.follow(src, bs, a, b, float(p["every"]) + 0.6, lambda t: job.progress(0.7 + 0.18 * (t - a) / max(0.01, stop - a), f"following the text, {t:.1f} s"))
    bs = ts.once(bs)
    edges = [a, *cuts, stop]
    step = 1 / src.fps
    for q in bs:
        lo, hi = max(e for e in edges if e <= q.ref_t + 1e-6), min(e for e in edges if e > q.ref_t)
        lo, hi = max(lo, q.start - 6), min(hi, q.end + 6)
        grid = np.arange(lo, hi, max(step, (hi - lo) / 40))
        cover = np.zeros((H // 4, W // 4), np.float32)
        home = ts.place(q, q.ref_t, W, H, step)
        for t in grid:
            for r in bs:
                if (m := ts.place(r, float(t), W, H, step)) is not None:
                    cover += cv2.resize(m.astype(np.uint8), (W // 4, H // 4), interpolation=cv2.INTER_NEAREST)
        small = cv2.resize(home.astype(np.uint8), (W // 4, H // 4), interpolation=cv2.INTER_NEAREST) > 0 if home is not None else cover < 0
        bare = float((cover[small] < 0.93 * len(grid)).mean()) if small.any() else 0.0
        slides, restless = _behind(shot(max(q.start, q.ref_t - 0.35)), shot(min(q.end - step, q.ref_t + 0.35)), q)
        q.look["background"] = ts.difficulty(q, [shot(q.ref_t)], max(bare, slides), restless)
        q.look["restless"] = restless
    return sorted(bs, key=lambda q: (q.start, q.box[1])), W, H


def _behind(p: np.ndarray, q: np.ndarray, b: ts.Block) -> tuple[float, bool]:
    """How far the picture behind the text moves (1 = far enough to see every part of it beside the letters), and whether it also changes by itself."""
    import cv2

    from ._vision_stab import corners, matched

    tall = (b.box[3] - b.box[1]) / max(1, len(b.lines))
    x0, y0, x1, y1 = b.win
    pad = round(tall)
    g = [ts.framed(cv2.cvtColor(v[..., :3], cv2.COLOR_BGR2GRAY), x0 - pad, y0 - pad, x1 - x0 + 2 * pad, y1 - y0 + 2 * pad) for v in (p, q)]
    text = cv2.dilate(np.pad(b.hole, pad).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    moves = any(abs(r[1]) > 1 or abs(r[2]) > 1 for r in b.track)
    c = corners(g[0], np.where(text, 0, 255).astype(np.uint8))
    u, v = matched(g[0], g[1], c) if len(c) >= 6 else (np.zeros((0, 2)), np.zeros((0, 2)))
    far, m = 0.0, np.eye(2, 3)
    if len(u) >= 6:
        u, v = np.asarray(u, np.float32).reshape(-1, 2), np.asarray(v, np.float32).reshape(-1, 2)
        far = float(np.median(np.linalg.norm(u - v, axis=1)))
        got, _ = cv2.estimateAffinePartial2D(u, v, method=cv2.RANSAC, ransacReprojThreshold=2.0)
        m = got if got is not None else m
    ok = cv2.warpAffine(np.full(g[0].shape, 255, np.uint8), m, (g[0].shape[1], g[0].shape[0])) > 250
    ok &= ~text & ~(cv2.warpAffine(text.astype(np.uint8), m, (g[0].shape[1], g[0].shape[0])) > 0)
    d = np.abs(cv2.GaussianBlur(cv2.warpAffine(g[0], m, (g[0].shape[1], g[0].shape[0])), (0, 0), 1.5).astype(np.float32) - cv2.GaussianBlur(g[1], (0, 0), 1.5))
    restless = bool(ok.any() and float((d[ok] > 22).mean()) > 0.35)
    return (1.0 if moves or far > (0.35 if not b.look["plate"] else 3) * tall else 0.0), restless


@tool(
    "remove_text", "video,image", "Take burned-in text out and rebuild the picture behind it; run burned_text first",
    {"items": P(None, desc="Numbers from burned_text, e.g. [1, 3]; empty = all of them"), **RANGE},
    returns="a copy without the text, and any text that can still be read in it", category="enhance", models=("lama",),
)  # fmt: skip
def remove_text(job: Job, asset: Asset, p: dict[str, Any]) -> Result:
    import cv2

    side = job.analysis.get("burned_text")
    if not side:
        raise UserError(f"The text in {asset.name} is not known yet", f"Run media_tool(tool='burned_text', asset='{asset.id}') first")
    every = side["texts"]
    want = p["items"]
    want = [int(v) for v in (want if isinstance(want, list) else [want])] if want not in (None, "", []) else [q["n"] for q in every]
    if bad := [n for n in want if not 1 <= n <= len(every)]:
        raise UserError(f"There is no text {bad[0]}", f"burned_text found 1 to {len(every)}")
    W, H = side["size"]
    bs = []
    for q in every:
        if q["n"] in want:
            b = ts.Block([{"text": t} for t in q["lines"]], q.get("start", 0.0), q.get("end", 0.0), tuple(q["px"]), q["ref_t"], [])  # type: ignore[arg-type]
            b.hole, b.ink, b.win, b.track = ts.unpng64(q["hole"]), ts.unpng64(q["ink"]), tuple(q["win"]), q["track"]
            b.look = {"n": q["n"], "rects": q["rects"], "background": q["background"], "restless": q["look"].get("restless", False)}
            bs.append(b)
    out, left, faint = _clean(job, asset, p, bs, W, H, "a", 0.0)
    if left or faint:
        for b in bs:
            tall = float(np.median([r[3] - r[1] for r in b.look["rects"]]))
            if b.look["n"] in left:  # letters that were not told apart from the picture: take their whole lines
                pad = round(0.2 * tall)
                for x0, y0, x1, y1 in b.look["rects"]:
                    b.hole[max(0, int(y0 - b.win[1]) - pad) : int(y1 - b.win[1]) + pad, max(0, int(x0 - b.win[0]) - pad) : int(x1 - b.win[0]) + pad] = True
            elif b.look["n"] in faint:
                k = 2 * max(4, round(0.08 * tall)) + 1
                b.hole = cv2.dilate(b.hole.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))) > 0
        out, left, faint = _clean(job, asset, p, bs, W, H, "b", 0.5)
    hard = [b.look["n"] for b in bs if b.look["background"].startswith("hard")]
    data: dict[str, Any] = {"removed": [b.look["n"] for b in bs if b.look["n"] not in left], **({"still_readable": left} if left else {}), **({"traces": faint} if faint else {})}
    if hard:
        data["look_at"] = f"Text {', '.join(map(str, hard))} stood in front of something that is never seen without it: the picture there is made up. Judge it with media_view, or cover it with a plate."
    new = out.assets[0]
    new.name = f"{asset.name.rsplit('.', 1)[0]} without text"
    return Result(data=data, assets=[new], sidecar={"items": want, "left": left, "path": new.path}, use="op replace_text(clip, texts={'1': 'new words'}) puts this copy in place and sets the new words in the same look.")


def _clean(job: Job, asset: Asset, p: dict[str, Any], bs: list[ts.Block], W: int, H: int, name: str, done: float) -> tuple[Result, list[int], list[int]]:
    """One removal: (the result of inpaint, numbers of texts that can still be read, numbers whose outline still shows)."""
    import cv2

    from ..media.images import load_image
    from .tools_vision import write_matte

    sub = Job(out=job.out / name, on_progress=lambda f, m: job.on_progress(min(0.99, done + (1 - done) * (0.06 + 0.9 * f)), m), is_cancelled=job.is_cancelled, analysis=job.analysis)
    mask = ""
    if asset.kind == "image":
        m = np.zeros((H, W), bool)
        for b in bs:
            if (h := ts.place(b, 0.0, W, H, 1.0)) is not None:
                m |= h
        mask = sub.file("mask.png")
        cv2.imwrite(mask, m.astype(np.uint8) * 255)
        out = get("inpaint").fn(sub, asset, check_params(get("inpaint"), {"mask": mask, "grow": 0.0}))
        view = (np.clip(load_image(out.assets[0].path)[..., [2, 1, 0]], 0, 1) * 255).astype(np.uint8)
        looks = {b.look["n"]: [(0.0, bgra8(asset)[0][..., :3], view)] for b in bs}
    else:
        from ..media.probe import probe
        from ._vision_io import Source, span

        a, e = span(asset, p)
        src = Source(asset)
        step = 1 / src.fps

        def holes(some: list[ts.Block], t: float) -> np.ndarray | None:
            m = None
            for b in some:
                if (h := ts.place(b, t, W, H, step)) is not None:
                    m = h if m is None else m | h
            return m

        wild, calm = [b for b in bs if b.look["restless"]], [b for b in bs if not b.look["restless"]]
        base = asset
        out = Result()
        if wild:
            path = sub.file("each.mov")
            _frame_by_frame(sub, src, path, a, e, lambda t: holes(wild, t), 0.5 if calm else 1.0)
            base = bare(probe(path), "made here from covered frames")
            base.name = asset.name
            out = Result(assets=[NewAsset(path, asset.name, same=True)])
        if calm:

            def frames() -> Iterator[tuple[Any, np.ndarray]]:
                none = np.zeros((H, W), np.float32)
                for f in src.frames(a, e, "gray", (64, 64)):
                    m = holes(calm, f.t)
                    yield f, none if m is None else m.astype(np.float32)

            mask = write_matte(sub, src, "mask.mov", frames(), a, e)
            out = get("inpaint").fn(sub, base, check_params(get("inpaint"), {"mask": mask, "grow": 0.0, "start": p["start"], "end": p["end"]}))
            if wild:
                Path(base.path).unlink()
        clean = Source(bare(probe(out.assets[0].path), "made here from covered frames"))
        stop = e if e is not None else asset.duration
        looks = {b.look["n"]: [(t, src.one(t, "bgr24", (W, H)), clean.one(t, "bgr24", (W, H))) for t in (b.start + f * (b.end - b.start) for f in (0.25, 0.5, 0.8)) if a <= t < stop] for b in bs}
    left, faint = [], []
    for b in bs:
        for t, was, img in looks[b.look["n"]]:
            got = _read(cv2.cvtColor(img, cv2.COLOR_BGR2BGRA), [])
            near = [q["text"] for q in got if q["conf"] >= 0.4 and q["box"][3] * H > b.win[1] and q["box"][1] * H < b.win[3]]
            if any(like(squash(v), squash(line["text"])) > 0.5 for v in near for line in b.lines):
                left.append(b.look["n"])
                break
            if ts.ghost(b, was, img, t, W, H):
                faint.append(b.look["n"])
                break
    if mask:
        Path(mask).unlink(missing_ok=True)
    return out, left, faint


def _frame_by_frame(job: Job, src: Any, path: str, a: float, b: float | None, hole_at: Callable[[float], np.ndarray | None], share: float) -> None:
    """Every frame filled from its own surroundings, for pictures that change by themselves. The fill before is carried on as far as the surroundings stayed."""
    import cv2

    from . import _vision_fill as FL
    from ._vision_frames import to_bgr, to_planes, write_picture

    stop = b if b is not None else src.duration
    last: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None

    def items() -> Iterator[tuple[int, int, Any]]:
        nonlocal last
        for f in src.frames(a, b, "yuv"):
            job.progress(share * (f.t - a) / max(0.01, stop - a), f"rebuilding {f.t:.1f} s, frame by frame")
            hole = hole_at(f.t)
            if hole is None:
                last = None
                yield f.pts, f.dur, f.img
                continue
            img = to_bgr(f.img, src)
            fill = FL.still(img, hole, lambda x, m: job.progress(0.02, m))
            if last is not None:
                same = last[1] & hole
                ring = cv2.dilate(hole.astype(np.uint8), np.ones((15, 15), np.uint8)).astype(bool) & ~hole & ~last[1]
                k = float(np.clip(0.6 - np.abs(img.astype(np.float32) - last[2])[ring].mean() / 25, 0, 0.6)) if ring.any() else 0.0
                fill[same] = (1 - k) * fill[same] + k * last[0][same]
            last = (fill, hole, img)
            al = FL.soft_edge(hole, 2)
            fy, fuv = to_planes(np.clip(fill, 0, 255), src) if src.deep else to_planes(np.clip(fill + 0.5, 0, 255).astype(np.uint8), src)
            y, uv = (q.copy() for q in f.img)
            ac = cv2.resize(al, (uv.shape[1], uv.shape[0]), interpolation=cv2.INTER_AREA)[..., None]
            for dst, new, w in ((y, fy, al), (uv, fuv, ac)):
                on = (w if w.ndim == 2 else w[..., 0]) > 0
                dst[on] = (dst.astype(np.float32) * (1 - w) + new.astype(np.float32) * w + 0.5).astype(dst.dtype)[on]
            yield f.pts, f.dur, (y, uv)

    write_picture(path, src, items(), a, b)
