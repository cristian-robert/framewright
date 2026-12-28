"""Still pictures of a real page in full quality, in every language, size and theme asked for, with the places of what is on them."""

from __future__ import annotations

import asyncio
import contextlib
import io
import math
from collections.abc import Callable
from pathlib import Path
from typing import Any

from ..core.errors import UserError
from . import gate, secrets
from .log import Film, Shot, leave
from .steps import Step, describe
from .web import Look, _Take, alone, launch, private

TALLEST = 8000  # pixels of one piece of a long page; Chrome repeats the picture beyond 16384
LIMIT = 60000  # no picture file is taller

# Text and controls with their places in the page. root: only what lies in it. Covered things are left out where that can be seen.
BOXES = """(root) => { const out = [], seen = new Set();
  const kind = e => e.matches('input,select,textarea') ? 'field' : e.matches('button,[role=button],[role=tab],[role=switch],[role=checkbox],summary') ? 'button' : e.matches('a[href],[role=link]') ? 'link' : e.matches('h1,h2,h3,h4,[role=heading]') ? 'heading' : e.matches('img,svg,canvas,video,[role=img]') ? 'picture' : 'text';
  const own = e => [...e.childNodes].some(n => n.nodeType === 3 && n.textContent.trim());
  for (const e of root ? [root, ...root.querySelectorAll('*')] : document.body.querySelectorAll('*')) {
    if (e.closest('script,style,noscript,template')) continue;
    const k = kind(e); if (k === 'text' && !own(e)) continue;
    if (k === 'text' && e.closest('button,a[href],h1,h2,h3,h4,[role=button],[role=link],[role=heading],label')) { const p = e.closest('button,a[href],h1,h2,h3,h4,[role=button],[role=link],[role=heading]'); if (p && p !== e) continue; }
    const r = e.getBoundingClientRect(), s = getComputedStyle(e);
    if (r.width < 4 || r.height < 4 || s.visibility !== 'visible' || +s.opacity === 0) continue;
    const l = e.labels && e.labels[0];
    const t = (e.getAttribute('aria-label') || e.getAttribute('alt') || (k === 'field' ? (l && l.innerText) || e.placeholder || e.name : k === 'picture' ? e.getAttribute('title') : e.innerText) || e.getAttribute('data-testid') || '').trim().replace(/\\s+/g, ' ').slice(0, 4000);
    if (!t) continue;
    const mx = r.left + r.width / 2, my = r.top + r.height / 2;
    if (mx >= 0 && my >= 0 && mx < innerWidth && my < innerHeight && s.pointerEvents !== 'none') { const top = document.elementFromPoint(mx, my); if (top && top !== e && !e.contains(top) && !top.contains(e) && !(l && l.contains(top))) continue; }
    const key = [t, Math.round(r.left), Math.round(r.top), Math.round(r.width)].join('|'); if (seen.has(key)) continue; seen.add(key);
    out.push({label: t, box: [r.left, r.top, r.right, r.bottom], kind: k}); if (out.length >= 200) break; }
  return out; }"""
# Lazy pictures load, and things that appear on scrolling appear, only once they were in view.
WALK = """async () => { const step = innerHeight * 0.7; for (let y = 0, n = 0; y < document.documentElement.scrollHeight && n < 80; y += step, n++) { scrollTo({top: y, behavior: 'instant'}); await new Promise(r => setTimeout(r, 60)); }
  scrollTo({top: 0, behavior: 'instant'}); }"""
READY = "() => document.fonts.status === 'loaded' && [...document.images].every(i => i.complete || i.loading === 'lazy' && !i.currentSrc || i.getBoundingClientRect().top > innerHeight * 1.5)"
KEEP = "e => { const l = []; for (let p = e; p; p = p.parentElement) l.push([p, p.scrollLeft, p.scrollTop]); window.__fwKept = [l, scrollX, scrollY] }"
BACK = "e => { const [l, x, y] = window.__fwKept; for (const [p, a, b] of l) p.scrollTo({left: a, top: b, behavior: 'instant'}); scrollTo({left: x, top: y, behavior: 'instant'}) }"
# Only the element stays visible; what it hides itself stays hidden.
CUT_OUT = """e => { for (const q of e.querySelectorAll('*')) if (getComputedStyle(q).visibility !== 'visible') q.setAttribute('data-fw-hidden', ''); e.setAttribute('data-fw-shot', '');
  const s = document.createElement('style'); s.id = '__fwCut'; s.textContent = '*,*::before,*::after{transition:none!important}html,body{background:transparent!important}:root,:root *{visibility:hidden!important}[data-fw-shot],[data-fw-shot] *:not([data-fw-hidden]){visibility:visible!important}'; document.documentElement.append(s) }"""
# something nobody can see changes, so that Chrome sends the page as it is now; no timer, because a prepared page may have stopped its clock
NUDGE = """n => { let e = document.getElementById('__fwNudge'); if (n < 0) return e?.remove();
  if (!e) { e = document.createElement('i'); e.id = '__fwNudge'; e.style.cssText = 'position:fixed;left:0;top:0;width:1px;height:1px;opacity:.004;pointer-events:none;z-index:2147483647'; document.documentElement.append(e) }
  e.style.background = n % 2 ? '#808080' : '#818181' }"""
UNCUT = "e => { document.getElementById('__fwCut')?.remove(); for (const a of ['data-fw-shot', 'data-fw-hidden']) for (const q of document.querySelectorAll('[' + a + ']')) q.removeAttribute(a) }"


async def photograph(take: _Take, st: Step) -> Shot:
    """Take the still a step asks for, once the page has come to rest."""
    page = take.page
    root = None  # the element
    if st.on is not None:
        q = await take._find(st)
        root = await q.element_handle()
    kept = root or await page.query_selector("body")
    await kept.evaluate(KEEP)
    try:
        if root is not None:
            await root.scroll_into_view_if_needed(timeout=st.timeout * 1000)
        elif st.whole:
            await take._meanwhile(page.evaluate(WALK), 0)
        await _rests(take, st)
        x0, y0, tall = await page.evaluate("() => [scrollX, scrollY, document.documentElement.scrollHeight]")
        off = (0.0, 0.0)  # of a frame inside the page
        area = (float(x0), float(y0), float(x0 + take.w), float(y0 + take.h))
        if st.whole:
            area = (0.0, 0.0, float(take.w), float(max(take.h, tall)))
        elif root is not None:
            b = await root.bounding_box()
            if not b or b["width"] < 1 or b["height"] < 1:
                raise UserError(f"{describe(st.on)} has no size")
            own = await root.evaluate("e => { const r = e.getBoundingClientRect(); return [r.left, r.top] }")
            off = (b["x"] - own[0], b["y"] - own[1])
            to = lambda v: max(0.0, math.floor(v * take.s + 0.5) / take.s)  # the whole pixel where Chrome draws an edge
            area = (to(b["x"] + x0 - st.pad), to(b["y"] + y0 - st.pad), to(b["x"] + b["width"] + x0 + st.pad), to(b["y"] + b["height"] + y0 + st.pad))
        if (area[3] - area[1]) * take.s > LIMIT:
            raise UserError(f"The picture would be {round((area[3] - area[1]) * take.s)} pixels tall, more than the {LIMIT} a file can have", "Lower the scale in the size, for example 402x874@1, or take one part of the page")
        found = [{**q, "box": [q["box"][0] + off[0] + x0, q["box"][1] + off[1] + y0, q["box"][2] + off[0] + x0, q["box"][3] + off[1] + y0]} for q in await (root.evaluate(BOXES) if root is not None else page.evaluate(BOXES, None))]
        named = []
        for name, target in st.boxes.items():
            el = await take._look(target, "wait")
            b = await el.bounding_box() if el is not None else None
            if b:
                named.append({"label": name, "box": [b["x"] + x0, b["y"] + y0, b["x"] + b["width"] + x0, b["y"] + b["height"] + y0], "kind": "named"})
            else:
                take.note(f"Shot {st.label!r}: nothing on the page is {describe(target)!r}, so the box {name!r} is missing")
        shown = await take._readable()
        # What Chrome draws from here on is for the still. A page that stands still sends no other picture afterwards, so the last one of
        # these would stay in the film; without them the one from before goes on.
        away = [take.now(), math.inf]
        take.unseen.append(away)
        try:
            if st.transparent and root is not None:
                await root.evaluate(CUT_OUT)
            png = await _picture(take, area, st.transparent)
        finally:
            if st.transparent and root is not None:
                await root.evaluate(UNCUT)
            if take.frames and not take.look.exact:
                await take.sleep(0.05)  # three refreshes: the page as it was is on the screen again
                away[1] = take.now()
                for n in (0, 1, 2, -1):
                    await page.evaluate(NUDGE, n)
                    await take.sleep(0.02)
            away[1] = min(away[1], take.now())
    finally:
        await kept.evaluate(BACK)
    boxes = _inside([*named, *found], area)
    if shown and not secrets.found([q["label"] for q in boxes], take.hidden):  # else log.leave says it
        take.note(f"When the still \"{st.label}\" was taken, the page showed the value of {', '.join(shown)} as readable text: look at the picture before you publish it")
    if take.clock.rolling and not take.look.exact:
        await take.sleep(0.12)  # the film goes on when the page looks as before
    from PIL import Image

    with Image.open(io.BytesIO(png)) as im:
        px = im.size
    return Shot(st.label or "shot", png, px, boxes, take.s, st.on is not None, st.whole)


def _inside(found: list[dict[str, Any]], area: tuple[float, float, float, float]) -> list[dict[str, Any]]:
    """Boxes as shares of the picture, without those that are not on it."""
    x0, y0, x1, y1 = area
    w, h, out = x1 - x0, y1 - y0, []
    for q in found:
        a, b, c, d = q["box"]
        box = [max(0.0, (a - x0) / w), max(0.0, (b - y0) / h), min(1.0, (c - x0) / w), min(1.0, (d - y0) / h)]
        if box[2] - box[0] > 0.002 and box[3] - box[1] > 0.001 and (box[2] - box[0]) * w * (box[3] - box[1]) * h > 0.3 * (c - a) * (d - b):
            out.append({"label": q["label"], "box": [round(v, 5) for v in box], "kind": q["kind"]})
    return out


async def _rests(take: _Take, st: Step) -> None:
    """Fonts and pictures are there and nothing moves any more."""
    from playwright.async_api import Error

    if take.look.exact and take.clock.rolling:  # it stands still already, and its time belongs to the film
        return
    until = take.now() + min(8.0, st.timeout)
    while not await take._retry(lambda: take.page.evaluate(READY), until) and take.now() < until:
        await take.sleep(0.05)
    before = b""
    for _ in range(12):
        with contextlib.suppress(Error):
            now = await take.page.screenshot(type="jpeg", quality=30, scale="css", animations="disabled")
            if now == before:
                return
            before = now
        await take.sleep(0.12)
    take.note(f"Shot {st.label!r}: something on the page never stopped moving, so another run may look a little different. setup.time, setup.random or options.exact make it the same")


async def _picture(take: _Take, area: tuple[float, float, float, float], clear: bool) -> bytes:
    """The part of the page in device pixels, as PNG."""
    x0, y0, x1, y1 = area
    whole = (round(x0), round(y0), round(x1 - x0), round(y1 - y0)) == (*(round(v) for v in await take.page.evaluate("() => [scrollX, scrollY]")), take.w, take.h)
    if whole:
        return await take.page.screenshot(type="png", animations="disabled", scale="device", omit_background=clear)
    piece = max(1, int(TALLEST / take.s))
    if y1 - y0 <= piece:
        return await take.page.screenshot(type="png", animations="disabled", scale="device", omit_background=clear, full_page=True, clip={"x": x0, "y": y0, "width": x1 - x0, "height": y1 - y0})
    from PIL import Image

    parts = []
    at = y0
    while at < y1 - 0.01:
        h = min(piece, y1 - at)
        parts.append(Image.open(io.BytesIO(await take.page.screenshot(type="png", animations="disabled", scale="device", omit_background=clear, full_page=True, clip={"x": x0, "y": at, "width": x1 - x0, "height": h}))))
        at += h
    out = Image.new(parts[0].mode, (parts[0].width, sum(p.height for p in parts)))
    y = 0
    for p in parts:
        out.paste(p, (0, y))
        y += p.height
    b = io.BytesIO()
    out.save(b, "PNG")
    return b.getvalue()


class _Still(_Take):
    """Steps without a film."""

    async def _film(self, cdp: Any) -> None:
        pass


Kept = Callable[[int, Film], None]


def take(jobs: list[tuple[str, list[Step], Look]], folder: Path, tell: Callable[[float, str], None], cancelled: Callable[[], bool], keep: Kept) -> None:
    """Carry out one list of steps for every variant, each in a fresh window. jobs: (what it is called, steps, look). keep(number, a film
    without pictures that move) is called after each."""

    async def go() -> None:
        from playwright.async_api import Error, async_playwright

        from .exact import Exact

        async with async_playwright() as pw:
            br = await launch(pw, None, more=(*(("--use-angle=metal", "--enable-gpu") if any(q[2].exact for q in jobs) else ()), *(gate.flags() if any(q[2].setup.network for q in jobs) else ())))
            try:
                for i, (name, steps, look) in enumerate(jobs):
                    for s in steps:
                        s.film = False
                    hidden = private(steps, look)
                    said = lambda f, m, i=i, name=name: tell((i + min(1.0, f)) / len(jobs), f"{name}: {m}" if name else m)
                    t = (Exact if look.exact else _Still)(steps, look, folder / "stills", said, cancelled, hidden)
                    failed = None
                    try:
                        await t._play(br)
                    except (UserError, Error) as e:
                        first, hint = (e.message, e.hint) if isinstance(e, UserError) else (str(e).splitlines()[0], None)
                        failed = " ".join(q for q in (f"{name}: {first}" if name else first, hint) if q)
                    film = leave(hidden, lambda t=t, failed=failed: Film({}, 0.0, (0, 0), notes=t.notes, shots=t.shots, failed=failed))
                    if not br.is_connected():
                        raise UserError(f"The browser stopped: {film.failed}")
                    keep(i, film)
                    await asyncio.sleep(0)
            finally:
                await br.close()

    alone(go())
