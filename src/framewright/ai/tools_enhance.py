"""Repair and improve video: stabilise, slow motion, upscale, noise, blur, flicker, object removal. New files keep the source's timing and sound."""

from __future__ import annotations

from collections.abc import Iterator
from fractions import Fraction
from typing import Any

import numpy as np

from ..core.errors import UserError
from ..core.model import Asset
from ..media.shown import bare, file, picture
from . import _vision_models  # noqa: F401  (registers the model files)
from ._vision_util import cuts_of
from .registry import Job, NewAsset, P, Result, tool

RANGE = {
    "start": P(0.0, 0, None, "Only process from here, seconds in the source; the rest of the new file is black so times stay the same"),
    "end": P(None, desc="Only process up to here; empty = to the end"),
}
SWAP = "Put it in place of the original with the edit op replace: timing and sound are the same."


def new_video(job: Job, asset: Asset, name: str) -> tuple[str, str]:
    stem = asset.name.rsplit(".", 1)[0]
    return job.file(f"{name}.mov"), f"{stem} {name}"


# --------------------------------------------------------------------------- frame rate


@tool(
    "interpolate_frames", "video", "Make in-between frames for smooth slow motion or a higher frame rate. They are invented: a face that talks or moves fast tears, so leave people at their own rate (help(\"enlarge\")), and never run it on an enlarged clip",
    {
        "factor": P(2.0, 1.1, 16, "Frames per source frame: 2 = half speed stays smooth, 4 = quarter speed"),
        "fps": P(None, desc="Exact output frame rate instead of factor"),
        "quality": P("best", options=["best", "fast"]),
        **RANGE,
    },
    returns="a video with more frames and the same duration", category="enhance",
)  # fmt: skip
def interpolate_frames(job: Job, asset: Asset, p: dict[str, Any]) -> Result:
    from ._vision_apple import HelperError
    from ._vision_frames import VT, Between, with_cuts, write_picture
    from ._vision_io import Source, frame_total, span

    a0, b0 = span(asset, p)
    src = Source(asset)
    rate = Fraction(float(p["fps"])).limit_denominator(1001) if p["fps"] else (src.rate * Fraction(float(p["factor"])).limit_denominator(100)).limit_denominator(60000)
    if p["fps"] and abs(float(p["fps"]) * 1.001 - round(float(p["fps"]))) < 0.011 and float(p["fps"]) % 1:
        rate = Fraction(round(float(p["fps"])) * 1000, 1001)  # 23.976, 29.97, 59.94
    if not 1 < float(rate) <= 480:
        raise UserError(f"{float(rate):g} frames per second is outside 1 to 480")
    tb = Fraction(1, rate.numerator)
    step = float(1 / rate)
    total = frame_total(src, a0, b0)
    try:
        vt: Any = VT("frc", src, best=p["quality"] == "best")
        engine = "VTFrameRateConversion"
    except HelperError:
        vt, engine = None, "optical flow"
    slow = Between()
    cut_times = cuts_of(job, asset, a0, b0)
    made = 0

    def items() -> Iterator[tuple[int, int, Any]]:
        nonlocal made
        k = int(np.ceil(a0 / step - 1e-6)) if a0 else 0
        prev: Any = None
        for f, cut in with_cuts(src.frames(a0, b0, "yuv"), cut_times):
            if prev is None:
                k = max(k, int(np.ceil(f.t / step - 1e-3)))
                if vt:
                    vt.push(f.img, f.t, phases=[])
                prev = f
                continue
            span_ = f.t - prev.t
            xs: list[tuple[int, float]] = []
            while k * step < f.t - 1e-4 * step:
                xs.append((k, max(0.0, (k * step - prev.t) / span_)))
                k += 1
            gap = span_ > 2.6 / src.fps  # a hole in the file is not motion
            want = [] if cut or gap else [x for _, x in xs if 0.004 < x < 0.996]
            mid = vt.push(f.img, f.t, cut=cut or gap, phases=want) if vt else [slow(prev.img, f.img, x) for x in want]
            made += len(want)
            it = iter(mid)
            for n, x in xs:
                yield n * rate.denominator, rate.denominator, next(it) if want and 0.004 < x < 0.996 else (f.img if x >= 0.996 and not cut else prev.img)
            prev = f
            job.progress(f.i / total, f"in-between frames, {f.i + 1}/{total}")
        if prev is not None:
            end = prev.t + 1 / src.fps
            while k * step < end - 0.5 * step or k == 0:
                yield k * rate.denominator, rate.denominator, prev.img
                k += 1

    grid = [k * rate.denominator for k in range(round(src.duration / step))] if a0 or b0 is not None else []
    path, name = new_video(job, asset, f"{float(rate):g}fps")
    try:
        n = write_picture(path, src, items(), a0, b0, rate=rate, tb=tb, grid=grid)
    finally:
        if vt:
            vt.__exit__()
    late = {"note": "Made from an enlarged video: where something moves fast, look closely, the new frames can tear. Safer: interpolate_frames on the original, then upscale the result"} if "upscale" in asset.tags else {}
    return Result(data={"fps": round(float(rate), 3), "frames": n, "new_frames": made, "engine": engine, **late}, assets=[NewAsset(path, name, same=True)], use=f"Same duration as the source with more frames. Replace the clip's asset, then slow it down to {float(src.rate / rate):.2f}x or more without stutter.")


@tool(
    "motion_blur", "video", "Add natural motion blur to footage that looks choppy or was shot with a very fast shutter",
    {"strength": P(50, 1, 100, "50 is about a 180 degree shutter"), **RANGE},
    returns="a new video", category="enhance",
)  # fmt: skip
def motion_blur(job: Job, asset: Asset, p: dict[str, Any]) -> Result:
    from ._vision_frames import VT, Between, with_cuts
    from ._vision_io import Source

    src = Source(asset)

    def flow_blur(frames: Iterator[Any], cut_times: list[float]) -> Iterator[tuple[int, int, Any]]:
        mid = Between()
        n, reach = 4, p["strength"] / 100
        prev: Any = None
        cur: Any = None
        cut_cur = True

        def mix(q: Any, a: Any, b: Any) -> Any:
            acc = [q.img[0].astype(np.float32), q.img[1].astype(np.float32)]
            c = 1
            for other in (a, b):
                if other is None:
                    continue
                for i in range(n):
                    r = mid(q.img, other.img, (i + 1) / n * reach / 2 + 1e-6)
                    acc[0] += r[0]
                    acc[1] += r[1]
                    c += 1
            return tuple((v / c + 0.5).astype(o.dtype) for v, o in zip(acc, q.img))

        for f, cut in with_cuts(frames, cut_times):
            if cur is not None:
                yield cur.pts, cur.dur, mix(cur, None if cut_cur else prev, None if cut else f)
            prev, cur, cut_cur = cur, f, cut
        if cur is not None:
            yield cur.pts, cur.dur, mix(cur, None if cut_cur else prev, None)

    return neighbours(job, asset, src, p, "motion blur", lambda: VT("blur", src, strength=float(p["strength"])), flow_blur, "VTMotionBlur")


@tool(
    "denoise_video", "video", "Remove noise and grain by comparing neighbouring frames, keeping detail",
    {"strength": P(0.5, 0, 1, "0.3 light, 0.5 normal, 0.9 heavy"), **RANGE},
    returns="a new video", category="enhance",
)  # fmt: skip
def denoise_video(job: Job, asset: Asset, p: dict[str, Any]) -> Result:
    from ._vision_frames import VT, luma8, with_cuts
    from ._vision_io import Source
    from ._vision_util import Flow, shrink, smoothstep, warp

    src = Source(asset)

    def average(frames: Iterator[Any], cut_times: list[float]) -> Iterator[tuple[int, int, Any]]:
        """Motion-compensated average with the frames before and after."""
        flow = Flow()
        buf: list[tuple[Any, bool]] = []

        def one(i: int) -> tuple[int, int, Any]:
            f = buf[i][0]
            g = shrink(luma8(f.img), 960)
            acc = [q.astype(np.float32) for q in f.img]
            wsum = [np.ones(q.shape[:2], np.float32) for q in f.img]
            for j, ok in ((i - 1, not buf[i][1]), (i + 1, i + 1 < len(buf) and not buf[i + 1][1])):
                if not ok or not 0 <= j < len(buf):
                    continue
                o = buf[j][0]
                go = shrink(luma8(o.img), 960)
                fl = flow(g, go)
                import cv2

                err = cv2.blur(np.abs(warp(go, fl).astype(np.float32) - g), (5, 5))
                tr = (1 - smoothstep(err, 5, 16)) * p["strength"]
                for c in (0, 1):
                    k = cv2.resize(tr, acc[c].shape[1::-1])
                    acc[c] += warp(o.img[c].astype(np.float32), fl) * (k if c == 0 else k[..., None])
                    wsum[c] += k
            return f.pts, f.dur, tuple((v / (q if v.ndim == 2 else q[..., None]) + 0.5).astype(f.img[0].dtype) for v, q in zip(acc, wsum))

        for x in with_cuts(frames, cut_times):
            buf.append(x)
            if len(buf) >= 2:
                yield one(len(buf) - 2)
            if len(buf) > 2:
                buf.pop(0)
        if buf:
            yield one(len(buf) - 1)

    return neighbours(job, asset, src, p, "denoised", lambda: VT("denoise", src, strength=float(p["strength"])), average, "VTTemporalNoiseFilter")


def neighbours(job: Job, asset: Asset, src: Any, p: dict[str, Any], word: str, start: Any, fallback: Any, engine: str) -> Result:
    """Run a frame processor that looks at neighbouring frames; output frames match input frames one to one."""
    from ._vision_apple import HelperError
    from ._vision_frames import with_cuts, write_picture
    from ._vision_io import frame_total, span

    a0, b0 = span(asset, p)
    total = frame_total(src, a0, b0)
    cut_times = cuts_of(job, asset, a0, b0)
    try:
        vt = start()
    except HelperError:
        vt, engine = None, "optical flow"

    def counted() -> Iterator[Any]:
        for f in src.frames(a0, b0, "yuv"):
            yield f
            job.progress(f.i / total, f"{word}: {f.i + 1}/{total}")

    def items() -> Iterator[tuple[int, int, Any]]:
        if vt is None:
            yield from fallback(counted(), cut_times)
            return
        wait: list[tuple[int, int]] = []
        for f, cut in with_cuts(counted(), cut_times):
            wait.append((f.pts, f.dur))
            for q in vt.push(f.img, f.t, cut=cut):
                yield *wait.pop(0), q
        for q in vt.flush():
            yield *wait.pop(0), q

    path, name = new_video(job, asset, word.replace(" ", "-"))
    try:
        n = write_picture(path, src, items(), a0, b0)
    finally:
        if vt:
            vt.__exit__()
    return Result(data={"frames": n, "engine": engine}, assets=[NewAsset(path, name, same=True)], use=SWAP)


# --------------------------------------------------------------------------- size


def esrgan(img: np.ndarray, soft: bool, step: Any = None) -> np.ndarray:
    """4x enlargement of 8-bit BGR in overlapping tiles."""
    from . import _vision_models as M
    from ._vision_apple import coreml

    net = coreml(M.package("realesrgan-general-soft" if soft else "realesrgan-general"), "ane")
    h, w = img.shape[:2]
    n, pad = 256, 16
    big = np.pad(img, ((pad, pad + n), (pad, pad + n), (0, 0)), mode="reflect" if min(h, w) > n + pad else "edge")
    out = np.zeros((h * 4, w * 4, 3), np.uint8)
    core = n - 2 * pad
    ys, xs = range(0, h, core), range(0, w, core)
    for i, y in enumerate(ys):
        for x in xs:
            t = np.dstack([big[y : y + n, x : x + n], np.full((n, n), 255, np.uint8)])
            r = net.run(input_image=np.ascontiguousarray(t))["output_image"]
            hh, ww = min(core, h - y) * 4, min(core, w - x) * 4
            out[y * 4 : y * 4 + hh, x * 4 : x * 4 + ww] = r[pad * 4 : pad * 4 + hh, pad * 4 : pad * 4 + ww, :3]
        if step:
            step((i + 1) / len(ys))
    return out


def faithful(big: np.ndarray, small: np.ndarray, grain: float) -> np.ndarray:
    """Keep the source's colours and light, and give back some of its texture (any planes, same dtype)."""
    import cv2

    h, w = big.shape[:2]
    k = w / small.shape[1]
    ref = cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC).astype(np.float32)
    b = big.astype(np.float32)
    d = cv2.resize(cv2.resize(ref - b, (max(2, small.shape[1] // 3), max(2, small.shape[0] // 3)), interpolation=cv2.INTER_AREA), (w, h), interpolation=cv2.INTER_LINEAR)
    b += d
    if grain > 0:
        fine = small.astype(np.float32) - cv2.GaussianBlur(small, (0, 0), 1.1).astype(np.float32)
        lim = 6.0 * (257 if big.dtype == np.uint16 else 1)
        b += cv2.resize(np.clip(fine, -lim, lim), (w, h), interpolation=cv2.INTER_NEAREST if k >= 4 else cv2.INTER_CUBIC) * grain
    top = 65535 if big.dtype == np.uint16 else 255
    return np.clip(b + 0.5, 0, top).astype(big.dtype)


@tool(
    "upscale", "video,image", "Enlarge with new detail, for screens, products, scenery. Not for a face: it draws lines into teeth; people are enlarged with SeedVR2 (help(\"enlarge\"))",
    {
        "factor": P(2, 1.25, 4, "2 or 4 (values between are made from the 4x result)"),
        "engine": P("auto", options=["auto", "apple", "esrgan", "fast"], desc="apple = VideoToolbox super resolution (up to 1920x1080 in), esrgan = Real-ESRGAN, any size; fast = low-latency 2x for small video"),
        "grain": P(0.25, 0, 1, "How much of the original texture to keep, against a plastic look"),
        "denoise": P(0.5, 0, 1, "Pictures: how much compression noise to clean"),
        **RANGE,
    },
    returns="a larger video or picture", category="enhance", models=("realesrgan-general", "realesrgan-general-soft"),
)  # fmt: skip
def upscale(job: Job, asset: Asset, p: dict[str, Any]) -> Result:
    import cv2

    from ._vision_apple import HelperError, apple

    k = float(p["factor"])
    if not 1.2 <= k <= 4:
        raise UserError("upscale factor must be between 1.25 and 4")
    if asset.kind == "image":
        from ..media.images import save_image

        im = picture(asset)
        if im.shape[0] * im.shape[1] * k * k > 220e6:
            raise UserError(f"{asset.name} is already {im.shape[1]}x{im.shape[0]}; {k:g}x would be too large")
        small = (np.clip(im[..., 2::-1], 0, 1) * 255 + 0.5).astype(np.uint8)
        big = esrgan(small, p["denoise"] < 0.35, lambda f: job.progress(0.9 * f, "enlarging"))
        W, H = round(im.shape[1] * k), round(im.shape[0] * k)
        if big.shape[1] != W:
            big = cv2.resize(big, (W, H), interpolation=cv2.INTER_AREA)
        big = faithful(big, small, p["grain"]).astype(np.float32) / 255
        al = cv2.resize(im[..., 3], (W, H), interpolation=cv2.INTER_CUBIC).clip(0, 1)
        path = save_image(np.dstack([big[..., ::-1], al]), job.file("upscaled.png"))
        return Result(data={"size": [W, H], "engine": "Real-ESRGAN"}, assets=[NewAsset(path, f"{asset.name} {k:g}x", same=True)])

    from ._vision_frames import VT, to_bgr, to_planes, with_cuts, write_picture
    from ._vision_io import Source, frame_total, span

    a0, b0 = span(asset, p)
    src = Source(asset)
    w, h = src.size
    W, H = round(w * k) // 2 * 2, round(h * k) // 2 * 2
    if max(W, H) > 8192:
        raise UserError(f"{W}x{H} is larger than video encoders allow (8192)", "Use a smaller factor.")
    total = frame_total(src, a0, b0)
    engine = p["engine"]
    vt: Any = None
    note = ""
    if engine in ("auto", "apple"):
        if w <= 1920 and h <= 1080 or w <= 1080 and h <= 1920 and engine == "auto":
            try:
                st = apple().call("vt.sr_model", w=w // 2 * 2, h=h // 2 * 2, scale=4)["status"]
                if st in ("missing", "downloading"):
                    job.progress(0.01, "getting Apple's super resolution model")
                    apple().call("vt.sr_model", w=w // 2 * 2, h=h // 2 * 2, scale=4, download=True, timeout=300)
                vt = VT("sr", src, scale=4)
            except HelperError as e:
                note = str(e)
        if vt is None and engine == "apple":
            raise UserError("Apple's super resolution cannot take this video" + (f": {note}" if note else f" ({w}x{h}, at most 1920x1080)"), "Use engine='esrgan'.")
    if engine == "fast":
        try:
            vt = VT("llsr", src, scale=2)
        except HelperError:
            raise UserError(f"The fast engine only takes small video (up to about 960x540), not {w}x{h}", "Use engine='auto'.") from None
    label = {"auto": "Apple super resolution", "apple": "Apple super resolution", "fast": "Apple low-latency"}.get(engine, "") if vt else "Real-ESRGAN"

    def shape(q: Any, f: Any) -> Any:
        y, uv = q
        if y.shape != (H, W):
            it = cv2.INTER_AREA if y.shape[1] > W else cv2.INTER_CUBIC
            y, uv = cv2.resize(y, (W, H), interpolation=it), cv2.resize(uv, (W // 2, H // 2), interpolation=it)
        return faithful(y, f.img[0][: h // 2 * 2, : w // 2 * 2], p["grain"]), faithful(uv, f.img[1][: h // 2, : w // 2], 0.0)

    cut_times = cuts_of(job, asset, a0, b0)

    def items() -> Iterator[tuple[int, int, Any]]:
        for f, cut in with_cuts(src.frames(a0, b0, "yuv"), cut_times):
            if vt:
                q = vt.push(f.img, f.t, cut=cut)[0]
            else:
                q = to_planes(esrgan(to_bgr(f.img, src)[: h // 2 * 2, : w // 2 * 2], p["denoise"] < 0.35), src)
            yield f.pts, f.dur, shape(q, f)
            job.progress((f.i + 1) / total, f"enlarging {f.i + 1}/{total}")

    path, name = new_video(job, asset, f"{k:g}x")
    try:
        n = write_picture(path, src, items(), a0, b0, size=(W, H), quality=80)
    finally:
        if vt:
            vt.__exit__()
    return Result(data={"size": [W, H], "frames": n, "engine": label}, assets=[NewAsset(path, name, same=True)], use=SWAP)


# --------------------------------------------------------------------------- light and fields


@tool(
    "deflicker", "video", "Even out brightness that pulses: time-lapse, lamps, old film, LED banding",
    {"strength": P(1.0, 0, 1), "window": P(0.5, 0.1, 5, "Seconds of neighbouring frames that set the target; longer for time-lapse"), "mode": P("global", options=["global", "bands"], desc="bands also evens horizontal stripes that roll through the picture"), **RANGE},
    returns="a new video and the flicker before and after", category="enhance",
)  # fmt: skip
def deflicker(job: Job, asset: Asset, p: dict[str, Any]) -> Result:
    import cv2

    from ._vision_frames import luma8, with_cuts, write_picture
    from ._vision_io import Source, frame_total, span
    from ._vision_util import gauss, shrink

    a0, b0 = span(asset, p)
    src = Source(asset)
    total = frame_total(src, a0, b0)
    qs = [1, 5, 15, 30, 50, 70, 85, 95, 99]
    tone, bands, uv, start = [], [], [], [0]
    for f, cut in with_cuts(src.frames(a0, b0, "yuv"), cuts_of(job, asset, a0, b0)):
        y = shrink(luma8(f.img), 480).astype(np.float32)
        if cut:
            start.append(f.i)
        tone.append(np.percentile(y, qs))
        bands.append(cv2.resize(np.median(cv2.resize(y, (64, 270), interpolation=cv2.INTER_AREA), 1)[:, None], (1, 90), interpolation=cv2.INTER_AREA)[:, 0])
        c = f.img[1][::4, ::4].reshape(-1, 2).astype(np.float32) / (257 if src.deep else 1)
        uv.append(c.mean(0))
        job.progress(0.4 * f.i / total, f"measuring light {f.i + 1}/{total}")
    t, bd, ch = np.array(tone), np.array(bands), np.array(uv)
    goal_t, goal_b, goal_c = t.copy(), bd.copy(), ch.copy()
    sig = p["window"] * src.fps / 2
    ends = [*start[1:], len(t)]
    for s, e in zip(start, ends):
        goal_t[s:e], goal_b[s:e], goal_c[s:e] = gauss(t[s:e], sig), gauss(bd[s:e], sig), gauss(ch[s:e], sig)
    goal_t = t + (goal_t - t) * p["strength"]
    goal_c = ch + (goal_c - ch) * p["strength"]

    def pulse(v: np.ndarray) -> float:
        d = [np.abs(np.diff(v[s:e], 2, axis=0)).mean() for s, e in zip(start, ends) if e - s > 3]
        return round(float(np.mean(d)), 3) if d else 0.0

    top = 65535.0 if src.deep else 255.0
    unit = 257.0 if src.deep else 1.0
    x = np.arange(int(top) + 1, dtype=np.float32) / unit

    def items() -> Iterator[tuple[int, int, Any]]:
        for f in src.frames(a0, b0, "yuv"):
            i = min(f.i, len(t) - 1)
            a, b = t[i], goal_t[i]
            shift = np.interp(x, a + np.arange(len(a)) * 1e-3, b - a)  # flat outside the measured range
            y = f.img[0]
            if p["mode"] == "bands":
                rest = (goal_b[i] - bd[i]) * p["strength"] - np.interp(bd[i], a + np.arange(len(a)) * 1e-3, b - a)
                row = cv2.resize(cv2.GaussianBlur(rest[:, None].astype(np.float32), (1, 5), 1.0), (1, y.shape[0]), interpolation=cv2.INTER_LINEAR)
                y = np.clip((x + shift)[y] * unit + row * unit + 0.5, 0, top).astype(y.dtype)
            else:
                y = np.clip((x + shift) * unit + 0.5, 0, top).astype(y.dtype)[y]
            c = np.clip(f.img[1].astype(np.float32) + (goal_c[i] - ch[i]) * unit + 0.5, 0, top).astype(f.img[1].dtype)
            yield f.pts, f.dur, (y, c)
            job.progress(0.4 + 0.6 * f.i / total, f"writing {f.i + 1}/{total}")

    path, name = new_video(job, asset, "deflickered")
    n = write_picture(path, src, items(), a0, b0)
    return Result(data={"frames": n, "flicker_before": pulse(t[:, 2:7]), "flicker_after": pulse(goal_t[:, 2:7])}, assets=[NewAsset(path, name, same=True)], use=SWAP)


@tool(
    "deinterlace", "video", "Turn interlaced video (combing on movement, old TV and tape) into clean progressive frames",
    {"rate": P("same", options=["same", "double"], desc="double makes one frame per field: smoother, 50 or 60 fps"), "parity": P("auto", options=["auto", "top", "bottom"], desc="Which field comes first")},
    returns="a new video, and whether the source is interlaced at all", category="enhance",
)  # fmt: skip
def deinterlace(job: Job, asset: Asset, p: dict[str, Any]) -> Result:
    import re
    import subprocess

    from ..core.paths import ffmpeg
    from ._vision_io import Source

    src, inp = Source(asset), file(asset)
    r = subprocess.run([ffmpeg(), "-nostdin", "-hide_banner", "-t", "60", "-i", inp, "-an", "-vf", "idet", "-frames:v", "600", "-f", "null", "-"], capture_output=True, text=True)
    m = re.findall(r"Multi frame detection: TFF:\s*(\d+) BFF:\s*(\d+) Progressive:\s*(\d+) Undetermined:\s*(\d+)", r.stderr)
    tff, bff, prog, _ = (int(v) for v in m[-1]) if m else (0, 0, 0, 0)
    seen = {"top_first": tff, "bottom_first": bff, "progressive": prog}
    if prog > 4 * (tff + bff) and p["parity"] == "auto":
        return Result(data={"interlaced": False, "frames_checked": seen, "note": "This video is progressive already; nothing was changed. Set parity to force it."})
    par = {"top": "tff", "bottom": "bff", "auto": "tff" if tff > 1.5 * bff else "bff" if bff > 1.5 * tff else "auto"}[p["parity"]]
    path, name = new_video(job, asset, "progressive")
    job.out.mkdir(parents=True, exist_ok=True)
    cmd = [ffmpeg(), "-nostdin", "-v", "error", "-y", "-progress", "pipe:1", "-i", inp, "-map", "0:v:0", "-map", "0:a?", "-vf", f"bwdif=mode={'send_frame' if p['rate'] == 'same' else 'send_field'}:parity={par}:deint=all", "-fps_mode", "passthrough",
           "-c:v", "hevc_videotoolbox", "-q:v", "88", "-g", "12", "-tag:v", "hvc1", "-pix_fmt", "p010le" if src.deep else "nv12", "-allow_sw", "1", "-c:a", "copy", path]  # fmt: skip
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    assert proc.stdout and proc.stderr
    try:
        for line in proc.stdout:
            if line.startswith("out_time_us=") and line[12:].strip().isdigit():
                job.progress(int(line[12:]) / 1e6 / max(0.1, asset.duration), "deinterlacing")
    except BaseException:
        proc.kill()
        raise
    if proc.wait() != 0:
        raise UserError(f"Could not deinterlace {asset.name}: {proc.stderr.read()[-300:]}")
    return Result(data={"interlaced": True, "frames_checked": seen, "parity": par, "fps": round(src.fps * (2 if p["rate"] == "double" else 1), 3)}, assets=[NewAsset(path, name, same=True)], use=SWAP)


# --------------------------------------------------------------------------- stabilise


@tool(
    "stabilize", "video", "Take the shake out of handheld footage, or lock it as if on a tripod",
    {
        "mode": P("smooth", options=["smooth", "lock"], desc="smooth keeps pans and walks but glides; lock removes all camera movement of a shot"),
        "strength": P(0.5, 0.05, 1, "How slow the new camera moves"),
        "max_zoom": P(1.2, 1, 2, "Most the picture may be enlarged to hide the moving borders; when that is not enough some movement stays"),
        "crop": P("auto", options=["auto", "none"], desc="none keeps the full picture and fills moving borders by stretching the edge"),
        "rolling_shutter": P(True, desc="Correct the wobble of phone and action cameras when it is measurable"),
        **RANGE,
    },
    returns="a new video, shake before and after in pixels, and the zoom used", category="enhance",
)  # fmt: skip
def stabilize(job: Job, asset: Asset, p: dict[str, Any]) -> Result:
    import cv2

    from . import _vision_stab as S
    from ._vision_frames import write_picture
    from ._vision_io import Source, frame_total, span

    a0, b0 = span(asset, p)
    src = Source(asset)
    W, H = src.size
    total = frame_total(src, a0, b0)
    lock = p["mode"] == "lock"
    shots, (w, h) = S.analyse(Source(asset), a0, b0, lock, cuts_of(job, asset, a0, b0), lambda i: job.progress(0.5 * i / total, f"measuring movement {i + 1}/{total}"))
    warps: list[np.ndarray] = []
    report = []
    k = W / w
    T = np.array([[1, 0, w / 2], [0, 1, h / 2], [0, 0, 1.0]])
    Ti = np.linalg.inv(T)
    before: list[float] = []
    after: list[float] = []
    for s in shots:
        v = np.array(s.steps)
        n = len(v)
        path = np.zeros((n, 4))
        cur = np.eye(3)
        for i in range(n):  # chaining matrices keeps rotation and shift consistent
            cur = S.mat(v[i]) @ cur
            path[i] = [cur[0, 2], cur[1, 2], np.arctan2(cur[1, 0], cur[0, 0]), np.log(np.hypot(cur[0, 0], cur[1, 0]))]
        path[:, 2] = np.unwrap(path[:, 2])
        read = S.rolling(s) if p["rolling_shutter"] else 0.0
        most = float(p["max_zoom"]) if p["crop"] == "auto" else 1.35
        sigma = max(1.0, (0.15 + 1.6 * float(p["strength"]) ** 1.3) * src.fps)
        ms: list[np.ndarray] = []
        goal = path
        lock_ok = False
        if lock:
            mid = s.direct[n // 2]
            ms = [mid @ np.linalg.inv(d) for d in s.direct]
            goal = np.repeat(path[n // 2][None], n, 0)
            lock_ok = bool(S.covered(ms, w, h) <= most)
        if not lock_ok:
            room = (1 - 1 / most) / 2
            use = 1.0
            for _ in range(8):
                lim = np.array([room * w * use, room * h * use, room * use * 0.9, room * use * 0.8])
                goal = S.tube(path, sigma if not lock else src.fps * 4, lim)
                ms = [T @ S.mat(goal[i]) @ np.linalg.inv(S.mat(path[i])) @ Ti for i in range(n)]
                if S.covered(ms, w, h) <= most:
                    break
                use *= 0.8
        if read:
            vel = np.gradient(path[:, :2], axis=0) if n > 1 else np.zeros((n, 2))
            for i in range(n):
                # rows are taken at different moments: move each back to the middle of the frame
                sh = np.array([[1, -vel[i, 0] * read / h, vel[i, 0] * read / 2], [0, 1 - vel[i, 1] * read / h, vel[i, 1] * read / 2], [0, 0, 1.0]])
                ms[i] = ms[i] @ sh
        zoom = min(S.covered(ms, w, h), most * 1.02) if p["crop"] == "auto" else 1.0
        zoom = zoom * 1.002 if zoom > 1 else 1.0
        z = T @ np.diag([zoom, zoom, 1.0]) @ Ti
        up, dn = np.diag([k, H / h, 1.0]), np.diag([w / W, h / H, 1.0])
        warps += [up @ z @ m @ dn for m in ms]
        b4, af = S.jitter(path, src.fps, w, h) * k, S.jitter(goal, src.fps, w, h) * k
        before.append(b4)
        after.append(af)
        t0 = a0 + s.first / src.fps
        report.append({"start": round(t0, 2), "end": round(t0 + n / src.fps, 2), "shake_before": round(b4, 2), "shake_after": round(af, 2), "zoom": round(zoom, 3), **({"rolling_shutter": round(read, 2)} if read else {}), **({"locked": lock_ok} if lock else {}), **({"unsure_frames": s.weak} if s.weak else {})})
    # chroma samples sit between luma samples
    c2l = np.array([[2, 0, 0.0], [0, 2, 0.5], [0, 0, 1.0]])
    edge = cv2.BORDER_REPLICATE

    def items() -> Iterator[tuple[int, int, Any]]:
        for f in src.frames(a0, b0, "yuv"):
            m = warps[min(f.i, len(warps) - 1)]
            y, uv = f.img
            m2 = np.linalg.inv(c2l) @ m @ c2l
            if np.allclose(m, np.eye(3), atol=1e-6):
                yield f.pts, f.dur, f.img
            else:
                yield f.pts, f.dur, (cv2.warpPerspective(y, m, (W, H), flags=cv2.INTER_LANCZOS4, borderMode=edge), cv2.warpPerspective(uv, m2, (uv.shape[1], uv.shape[0]), flags=cv2.INTER_LINEAR, borderMode=edge))
            job.progress(0.5 + 0.5 * f.i / total, f"writing {f.i + 1}/{total}")

    path_, name = new_video(job, asset, "stabilized" if not lock else "locked")
    n = write_picture(path_, src, items(), a0, b0)
    weights = [len(s.steps) for s in shots]
    d = {"frames": n, "shake_before_px": round(float(np.average(before, weights=weights)), 2), "shake_after_px": round(float(np.average(after, weights=weights)), 2), "max_zoom_used": max(r["zoom"] for r in report), "shots": report[:40]}
    if lock and not all(r.get("locked") for r in report):
        d["note"] = "Some shots move too far to be locked within max_zoom; they were smoothed as far as possible instead."
    return Result(data=d, sidecar={"shots": report}, assets=[NewAsset(path_, name)], use=SWAP)


# --------------------------------------------------------------------------- remove things


@tool(
    "inpaint", "image,video", "Remove an object, person, logo or blemish and rebuild what is behind it",
    {
        "mask": P(None, desc="Matte asset id or file (white = remove): a picture, or a video from segment_object with the same timing"),
        "box": P(None, desc="[x0, y0, x1, y1] in 0..1 around the thing to remove"),
        "points": P(None, desc="[[x, y, 1], ...] on the thing to remove"),
        "t": P(0.0, 0, None, "Video: time of the frame that box or points refer to"),
        "fixed": P(False, desc="Video: the box does not move, for logos, watermarks and lens dirt; the whole box is filled"),
        "grow": P(0.008, 0, 0.1, "Widen the mask by this share of the width, so edges and soft shadows go too"),
        **RANGE,
    },
    returns="a new picture or video; everything outside the mask is untouched", category="enhance", models=("lama", "sam2.1-small/vision_encoder", "sam2.1-small/mask_decoder", "sam2.1-small/memory_attention", "sam2.1-small/memory_encoder"),
)  # fmt: skip
def inpaint(job: Job, asset: Asset, p: dict[str, Any]) -> Result:
    from pathlib import Path

    import cv2

    from . import _vision_fill as FL
    from .tools_vision import bgra8

    dl = lambda f, m: job.progress(0.02, m)
    mask = p["mask"]
    if mask and not Path(str(mask)).expanduser().exists():
        raise UserError(f"Mask file not found: {mask}", "Pass the path of a matte, or use box or points.")
    if not mask and not p["box"] and not p["points"]:
        raise UserError("Say what to remove: box=[x0,y0,x1,y1], points=[[x,y,1]] or mask=<matte file>")
    grow = lambda m, w: cv2.dilate(m.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * max(1, round(p["grow"] * w)) + 1,) * 2)) > 0

    def boxed(w: int, h: int) -> np.ndarray:
        b = p["box"]
        if len(b) != 4 or min(b) < -0.01 or max(b) > 1.01:
            raise UserError("box must be [x0, y0, x1, y1] in 0..1 of the frame")
        m = np.zeros((h, w), bool)
        m[int(b[1] * h) : int(np.ceil(b[3] * h)), int(b[0] * w) : int(np.ceil(b[2] * w))] = True
        return m

    def from_file(path: str, w: int, h: int) -> np.ndarray:
        g = cv2.imread(str(Path(path).expanduser()), cv2.IMREAD_UNCHANGED)
        if g is None:
            raise UserError(f"Cannot read the mask {path}")
        top = 65535.0 if g.dtype == np.uint16 else 255.0
        g = g.astype(np.float32) / top
        if g.ndim == 3:
            g = g[..., 3] if g.shape[2] == 4 and g[..., 3].min() < 0.99 else g[..., :3].mean(-1)
        return cv2.resize(g, (w, h), interpolation=cv2.INTER_LINEAR) > 0.3

    if asset.kind == "image":
        from types import SimpleNamespace

        from ..media.images import save_image

        img, im = bgra8(asset)
        h, w = img.shape[:2]
        if mask:
            m = from_file(mask, w, h)
        elif p["fixed"]:
            m = boxed(w, h)
        else:
            from ._vision_sam import Sam, _keep, prompt_rows, sharpen

            sam = Sam(dl)
            km = _keep(SimpleNamespace(t=0.0, pts=0), sam.decode(sam.encode(img), prompt_rows(p["points"], p["box"])))
            km.score, km.iou = max(km.score, 1.0), max(km.iou, 0.5)
            m = sharpen(sam, img, km) > 0.25
            if not m.any():
                raise UserError("Nothing was found at that place", "Use fixed=true to remove the whole box.")
        hole = grow(m, w)
        if hole.mean() > 0.7:
            raise UserError("The mask covers most of the picture, which leaves nothing to rebuild from")
        if not hole.any():
            raise UserError("The mask is empty")
        job.progress(0.3, "rebuilding the background")
        out = FL.still(img[..., :3], hole, dl)
        a = FL.soft_edge(hole, 2)[..., None]
        rgb = im[..., :3].copy()
        near = a[..., 0] > 0
        rgb[near] = (rgb * (1 - a) + np.clip(out[..., ::-1], 0, 255) / 255 * a)[near]
        alpha = np.where(hole, 1.0, im[..., 3]) if im[..., 3].min() >= 0.999 else im[..., 3]
        path = save_image(np.dstack([rgb, alpha]), job.file("clean.png"))
        return Result(data={"removed_share": round(float(hole.mean()), 4)}, assets=[NewAsset(path, f"{asset.name} clean", same=True)])

    from ..media.probe import probe
    from ._vision_frames import to_planes, write_picture
    from ._vision_io import Source, frame_total, span

    a0, b0 = span(asset, p)
    src = Source(asset)
    W, H = src.size
    total = frame_total(src, a0, b0)
    cut_times = cuts_of(job, asset, a0, b0)
    known: dict[int, Any] = {}
    fixed = None
    feed: Iterator[Any] | None = None
    if mask:
        ma = probe(mask)
        if ma.kind == "image":
            fixed = grow(from_file(mask, W, H), W)
        else:
            feed = Source(bare(ma, "a mask")).frames(a0, b0, "gray", (W, H))
    elif p["fixed"]:
        fixed = grow(boxed(W, H), W)
    else:
        from ._vision_sam import Sam, follow, prompt_rows, sharpen

        t = float(p["t"]) if p["t"] or not a0 else a0
        if t < a0 - 1e-3 or (b0 is not None and t >= b0) or t >= asset.duration:
            raise UserError(f"t={t:g} is outside the part to process")
        got = follow(src, t, prompt_rows(p["points"], p["box"]), a0, b0, False, cut_times, lambda n: job.progress(0.02 + 0.14 * n / total, f"following the object, frame {n}"), dl)
        known = {m.pts: m for m in got.masks if m.visible}
        sam = Sam()
        for g in src.frames(got.masks[0].t, min(asset.duration, got.masks[-1].t + 1 / src.fps), "bgra", (W, H)):
            if g.pts in known:
                q = known[g.pts]
                known[g.pts] = FL.png((sharpen(sam, g.img, q) > 0.2) | (cv2.resize(q.logits(), (W, H), interpolation=cv2.INTER_CUBIC) > 0.5))
            job.progress(0.16 + 0.06 * g.i / total, f"mask {g.i + 1}")
    held: list[Any] = []

    def hole_at(f: Any) -> np.ndarray | None:
        if fixed is not None:
            return fixed
        if feed is not None:
            while not held or held[0].t < f.t - 0.4 / src.fps:
                x = next(feed, None)
                if x is None:
                    break
                held[:] = [x]
            if not held or abs(held[0].t - f.t) > 0.6 / src.fps:
                return None
            m = held[0].img > 76
        else:
            q = known.get(f.pts)
            if q is None:
                return None
            m = FL.unpng(q) > 0
        return grow(m, W) if m.any() else None

    plans = FL.learn(src, a0, b0, hole_at, cut_times, lambda i: job.progress(0.22 + 0.13 * i / total, f"camera movement {i + 1}/{total}"))
    if not any(q.hole for q in plans):
        raise UserError("The mask is empty in this part of the video", "Check t, box and the time range.")
    store = FL.Store(job.out / "tmp")
    share: list[float] = []

    def items() -> Iterator[tuple[int, int, Any]]:
        for f, wn, fill, hl in FL.video(src, a0, b0, plans, store, lambda x: job.progress(0.35 + 0.65 * x, "rebuilding the background"), dl):
            if wn is None or fill is None or hl is None:
                yield f.pts, f.dur, f.img
                continue
            share.append(float(hl.sum()) / (W * H))
            x0, y0, x1, y1 = wn
            y, uv = (q.copy() for q in f.img)
            fy, fuv = to_planes(np.clip(fill, 0, 255), src) if src.deep else to_planes(np.clip(fill + 0.5, 0, 255).astype(np.uint8), src)
            al = FL.soft_edge(hl, 2)
            ac = cv2.resize(al, (uv[y0 // 2 : y1 // 2, x0 // 2 : x1 // 2].shape[1], uv[y0 // 2 : y1 // 2, x0 // 2 : x1 // 2].shape[0]), interpolation=cv2.INTER_AREA)[..., None]
            for dst, new, k in ((y[y0:y1, x0:x1], fy, al), (uv[y0 // 2 : y1 // 2, x0 // 2 : x1 // 2], fuv, ac)):
                on = (k if k.ndim == 2 else k[..., 0]) > 0
                dst[on] = (dst.astype(np.float32) * (1 - k) + new.astype(np.float32) * k + 0.5).astype(dst.dtype)[on]
            yield f.pts, f.dur, (y, uv)

    path, name = new_video(job, asset, "clean")
    try:
        n = write_picture(path, src, items(), a0, b0)
    finally:
        store.clear()
    return Result(data={"frames": n, "frames_changed": len(share), "removed_share": round(float(np.mean(share)), 4) if share else 0}, assets=[NewAsset(path, name, same=True)], use=SWAP)
