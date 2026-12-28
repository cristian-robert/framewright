"""HTML clips: a web page captured frame by frame against a virtual clock, kept as a video with alpha.

The page runs CSS animations, the Web Animations API, requestAnimationFrame, timers, GSAP, Lottie, three.js, canvas...
Time only moves when a frame is taken, so the result is identical on every run and every machine speed.
Pages can read window.FW = {vars, width, height, fps, duration} and may define window.seek(t_seconds).
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import math
import re
import subprocess
import threading
import time
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlsplit

from ..core.errors import UserError
from ..core.model import Asset, Clip, Project, Sequence
from ..core.paths import cache_dir, ffmpeg
from ..core.timecode import to_frame
from ..media.shown import PICTURES, Shown, facts, file, shown

CLOCK = r"""
(() => {
  let now = 0, id = 1; const start = 1700000000000; let raf = new Map(), timers = new Map();
  const RealDate = Date;
  class FDate extends RealDate { constructor(...a){ if(a.length===0) super(start+now); else super(...a);} static now(){return start+now;} }
  window.Date = FDate; performance.now = () => now;
  window.requestAnimationFrame = f => { raf.set(++id, f); return id; };
  window.cancelAnimationFrame = i => raf.delete(i);
  const add = (f, d, rep, a) => { timers.set(++id, {f, at: now+Math.max(0,+d||0), rep: rep?Math.max(1,+d||1):0, a}); return id; };
  window.setTimeout = (f,d,...a) => add(f,d,false,a); window.setInterval = (f,d,...a) => add(f,d,true,a);
  window.clearTimeout = window.clearInterval = i => timers.delete(i);
  const run = f => { try { typeof f==='function' ? f() : (0,eval)(f); } catch(e) { console.error(e); } };
  window.__fwStep = async (ms) => {
    let guard = 0;
    while (guard++ < 5000) {
      let next=null,k=null; for (const [i,t] of timers) if (t.at<=ms && (next===null||t.at<next.at)) {next=t;k=i;}
      if(!next) break; now=Math.max(now,next.at); if(next.rep) next.at+=next.rep; else timers.delete(k); run(()=>next.f(...(next.a||[])));
    }
    now = ms; const cb=[...raf.values()]; raf.clear(); for(const f of cb) run(()=>f(now));
    for (const a of document.getAnimations({subtree:true})) { try { if(a.playState!=='idle'){ a.pause(); a.currentTime = ms - (a.__fw0 ?? (a.__fw0 = a.startTime===null?0:0)); } } catch(e){} }
    if (typeof window.seek==='function') { const r=window.seek(ms/1000); if(r&&r.then) await r; }
    const vids=[...document.querySelectorAll('video')];
    await Promise.all(vids.map(v=>new Promise(res=>{v.pause(); const t=Math.min(ms/1000,(v.duration||1e9)-0.01); if(Math.abs(v.currentTime-t)<1e-3) return res(); v.onseeked=()=>res(); v.currentTime=t; })));
  };
})();
"""

_lock = threading.Lock()
HIDDEN = "is not shown"
Swap = dict[str, Shown | None]  # files of the project a page must not open as they are; None: not at all


def _settled(doc: Project | None, c: Clip) -> tuple[Clip, Swap]:
    """The clip as it is captured: a 3D scene with the covered copies of its pictures, a page with the list of files it gets covered copies of."""
    h = c.html
    if doc is None or h is None:
        return c, {}
    if h.scene:
        by = {str(Path(a.path).expanduser().resolve()): a for a in doc.assets.values()}

        def open_(ref: Any) -> Any:
            if not isinstance(ref, str) or not ref:
                return ref
            a = doc.assets.get(ref) or by.get(str(Path(ref).expanduser().resolve()))
            return file(shown(doc, a)) if a and a.kind in PICTURES else a.path if a else ref

        s = {**h.scene, "objects": [{k: open_(v) if k in ("model", "image") else v for k, v in o.items()} for o in h.scene.get("objects", [])]}
        if s.get("environment"):
            s["environment"] = open_(s["environment"])
        return c.model_copy(update={"html": h.model_copy(update={"scene": s})}), {}
    swap: Swap = {}
    if (h.html or h.path) and any(a.covers for a in doc.assets.values()):
        for a in doc.assets.values():
            if a.kind in PICTURES:
                try:
                    q: Shown | None = shown(doc, a)
                except UserError:
                    q = None
                if q is None or q.covers:
                    swap[str(Path(a.path).resolve())] = q
    return c, swap


def _key(c: Clip, seq: Sequence, swap: Swap | None = None) -> tuple[str, int, int, float, int]:
    h = c.html
    if h is None or not (h.html or h.path or h.url or h.scene or h.lottie):
        raise UserError(f"Clip {c.id}: an html clip needs html, path, url or scene")
    w, hh = h.width or seq.width, h.height or seq.height
    fps = h.fps or seq.fps
    n = max(1, to_frame(c.duration, fps))
    stamp: Any = None
    if h.lottie:  # captured once at its own length; the clip's timing plays that
        from . import lottie

        lw, lh, rate, length, when = lottie.head(h.lottie)
        w, hh = lottie.capture_size(c, seq, lw, lh)
        fps = h.fps or lottie.capture_rate(c, seq.fps)
        n = max(1, math.ceil(length / rate * fps - 1e-6))
        if not (c.retime.loop or c.retime.reverse or c.retime.ramp) and c.retime.remap is None:  # a long file used for a moment: only that part, in steps of 2 s
            n = min(n, math.ceil(math.ceil((max(0.0, c.src_in) + c.duration * c.retime.speed + 1) / 2) * 2 * fps))
        stamp = [when, (lottie.HOME / "player.html").stat().st_mtime]
    if h.scene:
        from . import scene3d

        stamp = [[str(p), p.stat().st_mtime] for p in scene3d.files(h.scene) if p.exists()] + [(scene3d.THREE / "scene.html").stat().st_mtime]
    if h.path:
        p = Path(h.path).expanduser()
        if not p.exists():
            raise UserError(f"HTML file not found: {p}")
        stamp = max((f.stat().st_mtime for f in p.parent.rglob("*") if f.is_file()), default=0) if sum(1 for _ in p.parent.iterdir()) < 200 else p.stat().st_mtime
    k = hashlib.sha1(json.dumps([h.model_dump(mode="json"), w, hh, fps, n, stamp, 4, *([[q, facts(a) if a else None] for q, a in sorted(swap.items())] if swap else [])]).encode()).hexdigest()
    return k, w, hh, fps, n


def ensure_html(c: Clip, seq: Sequence, progress: Any = None, doc: Project | None = None) -> Asset:
    """The captured video for an html clip, rendering it on first use. doc: whose files it may show."""
    c, swap = _settled(doc, c)
    k, w, h, fps, n = _key(c, seq, swap)
    f = cache_dir("html") / f"{k}.mov"
    asset = Asset(id=f"html_{k[:8]}", kind="video", path=str(f), name="html", duration=n / fps, width=w, height=h, fps=fps, has_alpha=True, mtime=1.0)
    if c.html and c.html.lottie:  # drawn as large as it is shown, but it keeps the size its author gave it
        from .lottie import head

        asset.width, asset.height = head(c.html.lottie)[:2]
    if f.exists():
        return asset
    guard = f.with_suffix(".lock")
    with _lock:
        for _ in range(1200):
            if f.exists():
                return asset
            try:
                guard.touch(exist_ok=False)
                break
            except FileExistsError:
                if time.time() - guard.stat().st_mtime > 600:
                    guard.unlink(missing_ok=True)
                time.sleep(0.5)
        try:
            err: list[BaseException] = []

            def go() -> None:
                try:
                    asyncio.run(_capture(c, w, h, fps, n, f, progress, swap=swap))
                except BaseException as e:
                    err.append(e)

            th = threading.Thread(target=go)  # its own thread: the caller may already run an event loop
            th.start()
            th.join()
            if err:
                raise err[0] if isinstance(err[0], UserError) else UserError(f"HTML render failed: {err[0]}")
        finally:
            guard.unlink(missing_ok=True)
    return asset


READ_TEXT = """() => {
  if (window.__fwBoxes) return window.__fwBoxes();
  const out = [], W = innerWidth, H = innerHeight, walk = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT);
  let n;
  while ((n = walk.nextNode()) && out.length < 80) {
    const t = n.textContent.trim(), e = n.parentElement;
    if (!t || !e || /^(SCRIPT|STYLE|TITLE)$/i.test(e.tagName)) continue;
    let o = 1;
    for (let q = e; q && o > 0.5; q = q.parentElement) {
      const s = getComputedStyle(q);
      o = s.display === 'none' || s.visibility === 'hidden' ? 0 : o * parseFloat(s.opacity);
    }
    if (o <= 0.5) continue;
    const r = document.createRange(); r.selectNodeContents(n);
    const b = r.getBoundingClientRect(), l = r.getClientRects();
    if (b.width < 2 || b.height < 2) continue;
    out.push([t.slice(0, 60), b.left / W, b.top / H, b.right / W, b.bottom / H, l.length ? l[0].height / H : b.height / H]);
  }
  return out;
}"""


async def _capture(c: Clip, w: int, h: int, fps: float, n: int, out: Path, progress: Any, again: int = 2, swap: Swap | None = None) -> None:
    try:
        from playwright.async_api import Error, async_playwright
    except ImportError:
        raise UserError("HTML clips need Playwright", "Run: ./setup.sh") from None
    spec = c.html
    assert spec
    tmp = out.with_suffix(".tmp.mov")
    enc = subprocess.Popen(
        [ffmpeg(), "-y", "-v", "error", "-f", "image2pipe", "-c:v", "png", "-framerate", f"{fps:.6f}", "-i", "-", "-vf", "scale=out_color_matrix=bt709:out_range=tv", "-c:v", "prores_ks", "-profile:v", "4", "-pix_fmt", "yuva444p10le", "-alpha_bits", "16", "-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709", str(tmp)],
        stdin=subprocess.PIPE, stderr=subprocess.PIPE,
    )  # fmt: skip
    assert enc.stdin and enc.stderr
    async with async_playwright() as pw:
        args = ["--use-angle=metal", "--disable-renderer-backgrounding", "--disable-backgrounding-occluded-windows", "--force-color-profile=srgb", "--disable-lcd-text", "--hide-scrollbars", "--allow-file-access-from-files", "--autoplay-policy=no-user-gesture-required"]
        br = None
        problems = []
        ways: list[dict[str, Any]] = [{}, {"channel": "chrome"}, {"channel": "msedge"}]
        for kw in ways:
            try:
                br = await pw.chromium.launch(args=args, **kw)
                break
            except Error as e:
                problems.append(str(e).splitlines()[0])
        if br is None:
            raise UserError(f"No Chrome for HTML clips: {problems[0]}", "Run: .venv/bin/playwright install chromium-headless-shell, or install Google Chrome")
        logs: list[str] = []
        lanes = min(2 if spec.scene else 4, max(1, n // 12))
        scene, use = None, []
        if spec.scene:
            from . import scene3d

            scene, use = scene3d.bake(spec.scene, fps, n, w, h)

            async def serve(route: Any) -> None:
                got = scene3d.serve(route.request.url, use)
                await (route.fulfill(body=got[0], content_type=got[1]) if got else route.fulfill(status=404, body="not part of this scene"))

        toy = None
        if spec.lottie:
            from . import lottie

            toy, movie, fonts = lottie.bake(spec.lottie)

            async def play(route: Any) -> None:  # everything else is refused: a file from the net cannot call home
                got = lottie.serve(route.request.url, movie, fonts) if route.request.url.startswith(lottie.HOST) else None
                await (route.fulfill(body=got[0], content_type=got[1]) if got else route.continue_() if route.request.url.startswith("data:") else route.abort())

        async def covered(route: Any) -> None:
            assert swap
            p = str(Path(unquote(urlsplit(route.request.url).path)).resolve())
            if p not in swap:
                await route.continue_()
            elif (q := swap[p]) is None:
                logs.append(f"{Path(p).name} {HIDDEN}: private places of a file it is related to are covered, and it shows the same things somewhere else")
                await route.abort()
            else:
                await route.fulfill(path=await asyncio.to_thread(file, q))

        async def open_page() -> Any:
            # One context per lane: tabs sharing a window are not painted while in the background.
            box = await br.new_context(viewport={"width": w, "height": h}, device_scale_factor=1)
            if scene:
                await box.route(scene3d.HOST + "/**", serve)
            if toy:
                await box.route("**/*", play)
            if swap:
                await box.route(re.compile(r"^file:"), covered)
            page = await box.new_page()
            page.on("pageerror", lambda e: logs.append(str(e)))
            await page.add_init_script(f"window.FW={json.dumps({'vars': spec.vars, 'scene': scene or toy, 'width': w, 'height': h, 'fps': fps, 'duration': n / fps})};" + CLOCK)
            try:
                if scene:
                    await page.goto(f"{scene3d.HOST}/scene.html", wait_until="networkidle", timeout=60000)
                    await page.evaluate("ms => window.__fwStep(ms).catch(() => 0)", 0)
                    if bad := await page.evaluate("window.__fwError || ''"):
                        raise UserError(f"The 3D scene could not be built: {bad}", "Models must be plain .glb/.gltf without Draco or Meshopt compression")
                elif toy:
                    await page.goto(f"{lottie.HOST}/player.html", wait_until="load", timeout=60000)
                    await page.evaluate("window.__fwReady")
                    if bad := await page.evaluate("window.__fwError || ''"):
                        raise UserError(f"The Lottie animation could not be played: {bad}")
                elif spec.url:
                    await page.goto(spec.url, wait_until="networkidle", timeout=45000)
                elif spec.path:
                    await page.goto(Path(spec.path).expanduser().resolve().as_uri(), wait_until="networkidle", timeout=45000)
                else:
                    html = spec.html or ""
                    if "<html" not in html.lower():
                        html = f"<!doctype html><html><head><meta charset=utf-8><style>html,body{{margin:0;width:100%;height:100%;overflow:hidden}}</style></head><body>{html}</body></html>"
                    doc_file = out.with_suffix(".html")
                    doc_file.write_text(html)
                    await page.goto(doc_file.as_uri(), wait_until="networkidle", timeout=45000)
            except Error as e:
                raise UserError(f"The page of an html clip did not load ({(spec.url or spec.path or 'inline html')[:120]}): {str(e).splitlines()[0]}") from None
            await page.evaluate("document.fonts.ready.then(()=>1)")
            return page

        pages = await asyncio.gather(*(open_page() for _ in range(lanes)))
        shots: dict[int, bytes] = {}
        weight = [0] * lanes
        ready = asyncio.Condition()
        written = 0

        seen: list[list[Any]] = []
        every = max(1, round(fps / 2))

        async def lane(j: int) -> None:
            page = pages[j]
            for i in range(n):
                await page.evaluate("ms => window.__fwStep(ms)", i * 1000 / fps)
                if j == 0 and i % every == 0:
                    try:
                        seen.append([round(i / fps, 2), await page.evaluate(READ_TEXT)])
                    except Error:
                        pass  # a page that replaces its own document; the capture matters more
                if i % lanes == j:
                    png = await page.screenshot(type="png", omit_background=spec.transparent, animations="allow", caret="hide")
                    weight[j] += len(png)
                    async with ready:
                        while i - written > 60:
                            await ready.wait()
                        shots[i] = png
                        ready.notify_all()

        async def writer() -> None:
            nonlocal written
            while written < n:
                async with ready:
                    while written not in shots:
                        await ready.wait()
                    png = shots.pop(written)
                    written += 1
                    ready.notify_all()
                await asyncio.to_thread(enc.stdin.write, png)  # type: ignore[union-attr]
                if progress and written % 5 == 0:
                    progress(written / n, f"capturing page {written}/{n}")

        try:
            await asyncio.gather(writer(), *(lane(j) for j in range(lanes)))
        finally:
            await br.close()
    enc.stdin.close()
    msg = enc.stderr.read().decode(errors="replace")
    if enc.wait() != 0:
        raise UserError(f"Encoding the HTML capture failed: {msg[-400:]}")
    if again and _unpainted(weight):
        return await _capture(c, w, h, fps, n, out, progress, again - 1, swap)
    out.with_suffix(".text.json").write_text(json.dumps(seen))
    if logs:
        out.with_suffix(".log").write_text("\n".join(logs))
    tmp.replace(out)


def _unpainted(weight: list[int]) -> bool:
    """On a busy Mac one of the browser windows may stay unpainted for the whole capture, and every fourth frame would be empty.
    The windows take turns, so their pictures weigh about the same."""
    return len(weight) > 1 and min(weight) < 0.5 * sorted(weight)[len(weight) // 2]


def prepare(doc: Project, seq: Sequence, progress: Any = None, seen: set[str] | None = None) -> None:
    """Capture every html clip up front, so export workers only read files."""
    seen = seen or set()
    if seq.id in seen:
        return
    seen.add(seq.id)
    for tr in seq.tracks:
        for c in tr.clips:
            if c.kind == "html" and c.enabled:
                ensure_html(c, seq, progress, doc)
            elif c.kind == "sequence" and c.sequence:
                prepare(doc, doc.seq(c.sequence), progress, seen)


def page_text(c: Clip, seq: Sequence, doc: Project | None = None) -> list[list[Any]]:
    """[[time, [[text, x0, y0, x1, y1, height], ...]], ...] every half second; boxes in 0..1 of the page. Empty before the first capture."""
    f = (cache_dir("html") / f"{_name(doc, c, seq)}.mov").with_suffix(".text.json")
    return json.loads(f.read_text()) if f.exists() else []


def _name(doc: Project | None, c: Clip, seq: Sequence) -> str:
    c, swap = _settled(doc, c)
    return _key(c, seq, swap)[0]


def page_errors(c: Clip, seq: Sequence, doc: Project | None = None) -> str:
    f = (cache_dir("html") / f"{_name(doc, c, seq)}.mov").with_suffix(".log")
    return f.read_text()[:600] if f.exists() else ""
