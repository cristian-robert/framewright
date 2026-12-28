"""Records a web page while a list of steps is carried out in it, the way a person would.

Chrome sends a picture each time the screen changes; they are put on an even 60 fps grid afterwards. The pointer is not in the
picture: its path and every tap are kept in the log, so an editor can draw them at any size.
"""

from __future__ import annotations

import asyncio
import contextlib
import io
import re
import shutil
import time
from collections.abc import Awaitable, Callable, Coroutine
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from PIL import Image

from ..core.errors import UserError
from . import gate, secrets, setup
from .camera import Camera, PrivateCamera, free_port
from .human import Human
from .log import Film, Point, Shot, leave
from .setup import Setup
from .steps import Step
from .timeline import Clock, Frames, distinct, encode, grid, stored

SIZES = {
    "phone": (402, 874, 3.0, True), "desktop": (1440, 810, 2.0, False), "tablet": (820, 1180, 2.0, True),
    # points and scale that give the exact pixels a store asks for: App Store 6.9" and 13", Google Play phone and tablet
    "iphone-6.9": (440, 956, 3.0, True), "ipad-13": (1032, 1376, 2.0, True), "play-phone": (405, 720, 8 / 3, True), "play-tablet": (1600, 900, 1.6, True),
}  # fmt: skip
LAG = 1 / 60  # a picture is stamped one screen refresh after the page drew it
NARROWEST = 500  # Chrome makes no window narrower than this; the page sits at its left edge
LONGEST = 900.0
PATIENCE = 0.6
SLOW = 0.5
AGAIN = 'Record again with what="again" when it has less to do.'
PRESSABLE = "a[href],button,summary,label,input,select,textarea,[role=button],[role=link],[role=tab],[role=menuitem],[role=option],[role=switch],[role=checkbox],[role=radio],[onclick]"

# The innermost box around the element that has to scroll to show it, and by how much. o.must: also when the element is already visible.
REACH = """(el, o) => {
  const r = el.getBoundingClientRect(), root = document.scrollingElement;
  const chain = []; let fixed = false;
  for (let p = el; p && p !== document.documentElement; p = p.parentElement) {
    const s = getComputedStyle(p);
    if (p !== el && p !== document.body && (/(auto|scroll|overlay)/.test(s.overflowY) && p.scrollHeight > p.clientHeight + 2 || /(auto|scroll|overlay)/.test(s.overflowX) && p.scrollWidth > p.clientWidth + 2)) chain.push(p);
    if (s.position === 'fixed') { fixed = true; break; }
  }
  if (!fixed) chain.push(root);
  let asked = false;
  for (const n of chain) {
    const b = n === root ? {left: 0, top: 0, width: innerWidth, height: innerHeight} : n.getBoundingClientRect();
    const H = Math.min(b.height, innerHeight), W = Math.min(b.width, innerWidth);
    const tall = r.height > 0.6 * H, up = r.top - b.top, left = r.left - b.left;
    const room = (n === root ? innerHeight : n.clientHeight), wide = (n === root ? innerWidth : n.clientWidth);
    let dy = tall ? up - 0.1 * H : up + r.height / 2 - o.at * H, dx = left + r.width / 2 - W / 2;
    const seenY = up >= o.edge * H && up + Math.min(r.height, 0.5 * H) <= (1 - o.edge) * H, seenX = left >= -1 && left + Math.min(r.width, W) <= W + 1;
    const vertical = n.scrollHeight > room + 2;
    if (seenY && !(o.must && vertical && !asked)) dy = 0;
    if (seenX) dx = 0;
    if (vertical) asked = true;
    dy = Math.max(-n.scrollTop, Math.min(n.scrollHeight - room - n.scrollTop, dy)); dx = Math.max(-n.scrollLeft, Math.min(n.scrollWidth - wide - n.scrollLeft, dx));
    if (Math.abs(dy) >= 3 || Math.abs(dx) >= 3) { window.__fwBox = n; return {dx, dy, view: H}; }
  }
  return null;
}"""
# The box in the middle of the screen that still has room in this direction.
ROOM = """(o) => {
  const root = document.scrollingElement, can = n => { const m = n.scrollHeight - (n === root ? innerHeight : n.clientHeight); return o.sign > 0 ? n.scrollTop < m - 2 : n.scrollTop > 2; };
  let n = document.elementFromPoint(innerWidth / 2, innerHeight / 2);
  for (; n && n !== document.documentElement; n = n.parentElement) if (n !== document.body && /(auto|scroll|overlay)/.test(getComputedStyle(n).overflowY) && can(n)) break;
  if (!n || n === document.documentElement) n = root;
  window.__fwBox = n;
  const H = n === root ? innerHeight : n.clientHeight, most = n.scrollHeight - H - n.scrollTop;
  return {dx: 0, dy: o.end ? (o.sign > 0 ? most : -n.scrollTop) : Math.max(-n.scrollTop, Math.min(most, o.by)), view: H, some: can(n)};
}"""
GLIDE = """async ([plan, at]) => {
  const n = window.__fwBox, keep = [n.style.scrollSnapType, n.style.scrollBehavior], from = n.scrollTop + n.scrollLeft, ahead = window.__fwWall() - performance.now(), wall = t => (ahead + t) / 1000;
  n.style.scrollSnapType = 'none'; n.style.scrollBehavior = 'auto';
  const wait = at - window.__fwWall(); if (wait > 0) await new Promise(r => setTimeout(r, wait));
  let next = performance.now(), end = next; const began = next;
  for (const g of plan) {
    const x = n.scrollLeft, y = n.scrollTop, a = next;
    await new Promise(done => { const f = t => { const u = Math.max(0, Math.min(1, (t - a) / g.ms)), s = 1 - Math.pow(1 - Math.pow(u, 1.4), 2.1);
      n.scrollTo({left: x + g.dx * s, top: y + g.dy * s, behavior: 'instant'}); u < 1 ? requestAnimationFrame(f) : done(); }; requestAnimationFrame(f); });
    end = a + g.ms; next = end + g.rest;
    if (g.rest) await new Promise(r => setTimeout(r, Math.max(0, next - performance.now())));
  }
  [n.style.scrollSnapType, n.style.scrollBehavior] = keep;
  return {moved: Math.abs(n.scrollTop + n.scrollLeft - from), began: wall(began), end: wall(end)};
}"""
# Whether an element prepared a moment ago is still the same, in the same place, with nothing on top.
SAME = """(e, [x, y, w, h, px, py]) => { if (!e.isConnected) return false; const r = e.getBoundingClientRect(), t = document.elementFromPoint(px, py);
  return Math.abs(r.left - x) + Math.abs(r.top - y) + Math.abs(r.width - w) + Math.abs(r.height - h) < 4 && !!t && (e.contains(t) || t.contains(e) || !!(e.shadowRoot && e.shadowRoot.contains(t))) }"""
# The page's own word on when it was pressed: exact, while the way of a command to the browser takes as long as the Mac makes it wait.
PRESSED = "addEventListener('pointerdown', e => window.__fwPressed && window.__fwPressed((window.__fwWall() - performance.now() + e.timeStamp) / 1000), {capture: true, passive: true})"
ON_TOP = """(el, p) => { const h = document.elementFromPoint(p[0], p[1]); return !!h && (el.contains(h) || h.contains(el) || (el.shadowRoot && el.shadowRoot.contains(h))) }"""
# What the element is called on the screen, for a step guide.
NAME = """e => { const l = e.labels && e.labels[0], own = l ? [...l.childNodes].filter(n => !(n.matches && n.matches('input,select,textarea'))).map(n => n.textContent).join(' ') : '';
  return (e.getAttribute('aria-label') || own || (e.matches('input,select,textarea') ? e.placeholder || '' : e.innerText) || e.title || '').trim().replace(/\\s+/g, ' ').slice(0, 4000) }"""  # cut to length in log.leave
ON_SCREEN = """() => { const out = [], seen = new Set();
  for (const e of document.querySelectorAll('button,a[href],input,select,textarea,h1,h2,h3,label,[role=button],[role=tab],[role=link]')) {
    const r = e.getBoundingClientRect(); if (r.width < 2 || r.height < 2 || r.bottom < 0 || r.top > innerHeight || getComputedStyle(e).visibility === 'hidden') continue;
    const t = (e.getAttribute('aria-label') || e.innerText || e.placeholder || e.name || '').trim().replace(/\\s+/g, ' ').slice(0, 4000);
    if (t && !seen.has(t)) { seen.add(t); out.push(t); } if (out.length >= 30) break; }
  return out; }"""
# Everything somebody could read on the page: its texts, and what is in fields that do not show dots; a code may be spread over several
# fields, so those are also given in one piece. Compared outside: a page, and what is built into it, must not be handed a private value.
READABLE = """() => { const text = [], values = [], roots = [document];
  while (roots.length) { const r = roots.pop();
    for (const e of r === document ? [document.body] : r.children) if (e && e.innerText) text.push(e.innerText);
    for (const e of r.querySelectorAll('*')) { if (e.shadowRoot) roots.push(e.shadowRoot);
      if (e.matches('input:not([type=password],[type=hidden]),textarea') && e.getClientRects().length && getComputedStyle(e).webkitTextSecurity === 'none') values.push(e.value); } }
  return [...text, ...values, values.join('')].map(t => t.slice(0, 300000)); }"""
# Dots instead of letters, in this field and in those the page jumps to while the value is typed.
DOTS = """e => { const dot = q => { if (q && q.matches && q.matches('input,textarea,[contenteditable],[contenteditable] *') && q.type !== 'password') q.style.setProperty('-webkit-text-security', 'disc', 'important') };
  const f = ev => dot(ev.composedPath()[0]); dot(e); document.addEventListener('focusin', f, true); window.__fwDotsEnd = () => document.removeEventListener('focusin', f, true) }"""
MOVED_ON = ("context was destroyed", "navigat", "detached", "not attached", "Cannot find context", "Frame was", "Target closed", "Protocol error")


@dataclass
class Aim:
    """An element ready to be used."""

    el: Any
    box: tuple[float, float, float, float]  # its visible part on the page: left, top, right, bottom
    at: tuple[float, float]  # the spot to hit
    check: list[float]  # its place in its own frame and the spot there, for SAME
    name: str  # what it is called on the screen

    @property
    def size(self) -> float:
        return min(self.box[2] - self.box[0], self.box[3] - self.box[1])


@dataclass
class Look:
    size: str = "phone"
    seed: int = 1
    pace: str = "normal"
    fps: float = 60.0
    dark: bool = False
    locale: str | None = None
    timezone: str | None = None
    hide: list[str] = field(default_factory=list)  # CSS selectors that must not be in the film: cookie bars, developer badges
    touch: bool | None = None  # unset: by the size
    calm: bool = False  # ask the page for less motion
    exact: bool = False  # picture by picture on a clock of its own, see exact.py
    setup: Setup = field(default_factory=Setup)

    def screen(self) -> tuple[int, int, float, bool]:
        """Width and height in points, pixels per point, and whether it is touched."""
        w, h, s, touch = self._screen()
        return w, h, s, touch if self.touch is None else self.touch

    def pixels(self) -> tuple[int, int]:
        w, h, s, _ = self.screen()
        return round(w * s), round(h * s)

    def _screen(self) -> tuple[int, int, float, bool]:
        if self.size in SIZES:
            return SIZES[self.size]
        m = re.fullmatch(r"(\d{3,4})x(\d{3,4})(?:@([1-4](?:\.\d+)?))?", self.size)
        if not m:
            raise UserError(f"Unknown screen size {self.size!r}", f"Use {', '.join(SIZES)} or WIDTHxHEIGHT@SCALE, for example 390x844@3")
        w, h = int(m.group(1)), int(m.group(2))
        touch = w < 1000 and w < h
        s = float(m.group(3) or (3 if w < 600 else 2))
        if max(w, h) * s > 4096:
            raise UserError(f"{self.size} is {round(max(w, h) * s)} pixels on its longer side, more than the 4096 a video can have", "Lower the scale after the @")
        return w, h, s, touch


def record(steps: list[Step], look: Look, out: Path, tell: Callable[[float, str], None], cancelled: Callable[[], bool]) -> Film:
    """Carry out the steps and write the film to out."""
    from .exact import Exact

    hidden = private(steps, look)
    return leave(hidden, lambda: alone((Exact if look.exact else _Take)(steps, look, out, tell, cancelled, hidden).run()))


def private(steps: list[Step], look: Look) -> dict[str, str]:
    """The private values this take needs, by name."""
    return secrets.read({st.secret for st in steps if st.secret} | setup.private(look.setup))


def alone[T](work: Coroutine[Any, Any, T]) -> T:
    """Run browser work in a thread of its own: the caller may already have an event loop."""
    from playwright.async_api import Error

    with ThreadPoolExecutor(1) as one:
        try:
            return one.submit(asyncio.run, work).result()
        except Error as e:
            raise UserError(f"The browser stopped: {str(e).splitlines()[0]}") from None


async def launch(pw: Any, scale: float | None, port: int | None = None, more: tuple[str, ...] = ()) -> Any:
    """A Chrome with an empty profile of its own: no cookies, logins or extensions of the person. port: also answers there, on this Mac only."""
    from playwright.async_api import Error

    # Chrome describes forms it sees to a Google service, for filling them in; more may replace this rule with a stricter one
    args = [f"--host-resolver-rules=MAP {gate.CHROME} ~NOTFOUND", "--hide-scrollbars", "--force-color-profile=srgb", "--disable-lcd-text", *([f"--force-device-scale-factor={scale:g}"] if scale else []), "--disable-backgrounding-occluded-windows", "--disable-renderer-backgrounding", "--mute-audio", *([f"--remote-debugging-port={port}"] if port else []), *more]
    problems = []
    ways: list[dict[str, Any]] = [{"channel": "chrome"}, {}, {"channel": "msedge"}]
    for kw in ways:
        try:
            return await pw.chromium.launch(args=args, **kw)
        except Error as e:
            problems.append(str(e).splitlines()[0])
    raise UserError(f"No Chrome to record with: {problems[0]}", "Install Google Chrome, or run: .venv/bin/playwright install chromium-headless-shell")


def dress(br: Any, touch: bool) -> dict[str, Any]:
    """Many sites choose their phone layout by the browser's name, not by the width of the screen."""
    if not touch:
        return {}
    return {"user_agent": f"Mozilla/5.0 (Linux; Android 10; K) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/{br.version.split('.')[0]}.0.0.0 Mobile Safari/537.36"}


class _Take:
    def __init__(self, steps: list[Step], look: Look, out: Path, tell: Callable[[float, str], None], cancelled: Callable[[], bool], hidden: dict[str, str]):
        self.steps, self.look, self.out, self.tell, self.cancelled, self.hidden = steps, look, out, tell, cancelled, hidden
        self.w, self.h, self.s, self.touch = look.screen()
        self.human = Human(look.seed, look.pace)
        self.clock = Clock(look.fps)
        self.frames: Frames | None = None
        self.net: gate.Gate | None = None
        self.shots: list[Shot] = []
        self.unseen: list[list[float]] = []  # real time in which the page is changed for a still
        self.page: Any = None
        self.cdp: Any = None
        self.port = None if hidden else free_port()  # a browser that knows a secret must not listen to other programs
        self.camera: Camera | PrivateCamera | None = None
        self.behind = 0.0  # how late pictures came in, at worst
        self.i = 0
        self.at = (self.w * 0.62, self.h * 0.58)
        self.track: list[Point] = []  # real time, x and y in page pixels
        self.clicks: list[dict[str, Any]] = []
        self.done: list[dict[str, Any]] = []
        self.notes: list[str] = []
        self.said: set[str | None] = set()
        self.wanted: Any = None  # a page opened by the last tap
        self.opening = False  # Chrome has said that a page is on its way
        self.leaving: Any = None  # the request for the page that will replace this one
        self.moving: list[tuple[float, float]] = []  # when the scrolls of this step are in motion, in real time
        self.pressed = 0.0  # when the page was last pressed, by its own clock
        self.due = 0.0  # when the next visible action is planned to begin; everything it needs is prepared before

    @property
    def quiet(self) -> bool:
        """Off camera there is nobody to be human for."""
        return not self._filmed(self.steps[self.i])

    def _filmed(self, st: Step) -> bool:
        return self.clock.rolling if st.do == "shot" else st.filmed  # a still neither starts nor stops the camera

    def note(self, s: str, once: str | None = None) -> None:
        """once: only the first note with this name is kept."""
        if s not in self.notes and once not in self.said:
            self.notes.append(s)
        if once:
            self.said.add(once)

    def now(self) -> float:
        return time.time()

    async def sleep(self, seconds: float) -> None:
        await asyncio.sleep(seconds)

    async def _meanwhile[T](self, work: Awaitable[T], patience: float = 0.5) -> T:
        """Wait for something the page needs time for. patience: real seconds it may take on a page whose own clock is stopped."""
        del patience
        return await work

    # ---- the camera

    async def run(self) -> Film:
        from playwright.async_api import async_playwright

        self.frames = Frames(self.out.with_suffix(".pictures"))
        try:
            async with async_playwright() as pw:
                br = await self._browser(pw)
                try:
                    await self._play(br)
                finally:
                    if self.camera:
                        await self.camera.stop()
                    await br.close()
            self.frames.close()
            return self._develop()
        finally:
            if self.frames._writer.is_alive():
                self.frames.close()
            self.frames.path.unlink(missing_ok=True)

    async def _browser(self, pw: Any) -> Any:
        return await launch(pw, self.s, self.port, gate.flags() if self.look.setup.network else ())

    async def _play(self, br: Any) -> None:
        """Carry out the steps in a window of their own, which knows nothing of earlier ones."""
        look, home = self.look, self.steps[0].url or ""
        self.net = setup.network(look.setup, home)
        box = await br.new_context(
            viewport={"width": self.w, "height": self.h}, device_scale_factor=self.s, is_mobile=self.touch, has_touch=self.touch, color_scheme="dark" if look.dark else "light",
            ignore_https_errors=all(re.match(r"https://(localhost|127\.0\.0\.1|[^/]*\.(test|local|invalid))[:/]", st.url or "https://localhost/") for st in self.steps),
            **dress(br, self.touch), **({"locale": look.locale} if look.locale else {}), **({"timezone_id": look.timezone} if look.timezone else {}),
            **({"reduced_motion": "reduce"} if look.calm else {}), **({"proxy": {"server": await self.net.start(), "bypass": "<-loopback>"}, "service_workers": "block"} if self.net else {}),  # a service worker would answer in our place
        )  # fmt: skip
        try:
            await self._before(box)  # first, so that all scripts see the same clock
            await setup.prepare(box, look.setup, home, self.hidden, look.calm, not look.exact)
            if look.hide:
                css = ",".join(look.hide) + "{display:none!important}"
                await box.add_init_script(f"(()=>{{const p=()=>{{const s=document.createElement('style');s.textContent={css!r};document.documentElement.append(s)}};document.documentElement?p():document.addEventListener('DOMContentLoaded',p)}})()")
            page = await box.new_page()
            box.on("page", lambda p: setattr(self, "wanted", p))
            await self._watch(page)
            await self._steps()
        finally:
            await box.close()
            if self.net:
                await self.net.stop()
                self.notes[:0] = self.net.rules.notes()

    async def _expose(self) -> None:
        """The film begins: the live camera is already running."""

    async def _before(self, box: Any) -> None:
        await box.expose_binding("__fwPressed", lambda _, t: setattr(self, "pressed", float(t)))
        await box.add_init_script(PRESSED)

    async def _watch(self, page: Any) -> None:
        """Go on in this page, and point the camera at it."""
        self.page = page
        page.on("dialog", lambda d: asyncio.ensure_future(self._answer(d)))
        page.on("request", lambda r: setattr(self, "leaving", r) if r.is_navigation_request() and r.frame == page.main_frame else None)
        page.on("framenavigated", lambda f: setattr(self, "leaving", None) if f == page.main_frame else None)
        page.on("requestfailed", lambda r: setattr(self, "leaving", None) if r is self.leaving else None)  # a download, or nothing at all
        cdp = self.cdp = await page.context.new_cdp_session(page)
        cdp.on("Page.windowOpen", lambda _: setattr(self, "opening", True))
        await cdp.send("Page.enable")
        await self._film(cdp)
        if not self.touch:
            await page.mouse.move(*self.at)

    async def _film(self, cdp: Any) -> None:
        old, size = self.camera, (round(max(self.w, NARROWEST) * self.s), round(self.h * self.s))
        if old:
            old.live = False
        if self.port is None:
            self.camera = PrivateCamera(cdp, size, self._picture)
        else:
            self.camera = Camera(self.port, (await cdp.send("Target.getTargetInfo"))["targetInfo"]["targetId"], size, self._picture)
        await self.camera.start(15)
        if old:
            await old.stop()

    def _picture(self, t: float, jpeg: bytes) -> None:
        self.behind = max(self.behind, time.time() - t)
        if self.frames and not self._partial(jpeg) and not any(a <= t <= b for a, b in self.unseen):
            self.frames.add(t - LAG, jpeg)

    def _partial(self, jpeg: bytes) -> bool:
        """While a still of one element is taken, Chrome may send a picture of that size."""
        with Image.open(io.BytesIO(jpeg)) as im:  # reads the head only
            w, h = im.size
        want = self.look.pixels()
        return w < want[0] // 2 * 2 or h < want[1] // 2 * 2

    async def _answer(self, d: Any) -> None:
        self.note(f"The page showed a {d.type} box, which a recording cannot show; it was accepted")
        await d.accept()

    def _develop(self) -> Film:
        """Turn pictures and notes in real time into a film and its log."""
        assert self.frames
        w, h = self.look.pixels()
        size = (w // 2 * 2, h // 2 * 2)
        if self.clock.length <= 0:
            raise UserError("No step was filmed", "Remove film=false from the steps that should be seen")
        self.tell(0.8, "writing the video")
        picks = grid([t for t, _, _ in self.frames.items], self.clock)
        encode(stored(self.frames, picks), len(picks), self.look.fps, size, self.out, tell=lambda f: self.tell(0.8 + 0.2 * f, "writing the video"))
        actions = []
        for a in self.done:
            t = self.clock.film(a["t"])
            if t is None:
                continue
            actions.append({**a, "t": round(t, 3), "end": round(self.clock.filmed_until(a["end"]), 3)})
        clicks = [{**c, "t": round(t, 3)} for c in self.clicks if (t := self.clock.film(c["t"])) is not None]
        pointer: list[Point] = []
        if not self.touch:
            for q, x, y in self.track:
                t = self.clock.film(q)
                if t is not None and (not pointer or t > pointer[-1][0] + 1e-4):
                    pointer.append((t, x / self.w, y / self.h))
        log = {"pointer": "touch" if self.touch else "mouse", "size": list(size), "clicks": clicks, "actions": actions}
        if self.port is None and self.behind > SLOW:
            self.note(f"Because a secret is typed, pictures and commands share one private connection, and it fell {self.behind:.1f} s behind: pauses may be longer than planned. {AGAIN}")
        smooth = []
        for a in actions:
            spans = [(t0, t1) for x, y in a.pop("moving", []) if (t0 := self.clock.film(x)) is not None and (t1 := self.clock.film(y)) is not None]
            if spans and a["end"] - a["t"] > 0.4:
                n = distinct(picks, self.look.fps, *spans)
                if n < 12:
                    self.note(f"Hardly anything moved during the scroll \"{a['label']}\"; the page may be shorter than expected")
                else:
                    smooth.append(round(n, 1))
            if a["do"] == "type" and len(a.get("text", "")) > 5:
                n = distinct(picks, self.look.fps, (a["t"], a["end"] + 0.2)) * (a["end"] + 0.2 - a["t"])
                if n < 0.6 * len(a["text"]):
                    self.note(f"\"{a['label']}\" was not typed letter by letter in the picture ({n:.0f} pictures for {len(a['text'])} letters): the Mac was too busy. {AGAIN}")
        return Film(log, len(picks) / self.look.fps, size, pointer, self.notes, smooth, self.shots)

    # ---- the steps

    async def _steps(self) -> None:
        for i, st in enumerate(self.steps):
            self.i = i
            self._go_on()
            if self.clock.rolling and self.now() - self.clock.parts[0][0] > LONGEST:
                raise UserError(f"The recording is longer than {LONGEST / 60:.0f} minutes", "Record it in several parts")
            self.tell(0.8 * i / len(self.steps), f"step {i + 1} of {len(self.steps)}: {st.do} {st.title()}"[:90])
            if self._filmed(st) and not self.clock.rolling:
                await self.sleep(0.25)  # what the last step did has reached the screen
                now = self.now()
                self.clock.roll(now)
                await self._expose()
                self._point(now)
                self._rest("open", now)
            elif not self._filmed(st) and self.clock.rolling:
                await self._stop()
            await self._step(st)
        await self._watch_values()
        if self.clock.rolling:
            self._rest("end", self.due)
            await self._stop()

    def _go_on(self) -> None:
        if self.cancelled():
            from ..ai.registry import Cancelled

            raise Cancelled
        if self.frames:
            self.frames.check()

    async def _stop(self) -> None:
        """Camera off, after the rest that shows what the last step did."""
        await self._until(self.due)
        self._point(self.due)
        self.clock.cut(self.due)

    def _point(self, t: float) -> None:
        self.track.append((t, *self.at))

    def _rest(self, kind: str, since: float, ms: float | None = None) -> None:
        """Plan the pause after something that ended at since. Nothing waits here: the next step is prepared meanwhile."""
        if not self.quiet:
            self.due = since + (ms / 1000 if ms is not None else self.human.pause(self.i, kind))

    async def _until(self, t: float) -> None:
        while (left := t - self.now()) > 0:
            self._go_on()
            await self.sleep(min(0.25, left))

    async def _begin(self) -> float:
        """Wait for the planned moment of the next visible action; returns when it begins."""
        if self.quiet:
            return self.now()
        await self._until(self.due)
        now = self.now()
        self._leave_out(self.due, now)
        self.due = now
        return now

    def _leave_out(self, a: float, b: float) -> None:
        """Preparing took longer than the pause: the rest of that time is not filmed, so the pace is the planned one on a busy machine too.
        While the page moves a cut would show; then up to PATIENCE stays in, which is still a pause and not a wait."""
        late = b - a
        if not self.clock.rolling or late < 1.5 / self.clock.fps:
            return
        came = [t for t, _, _ in (self.frames.items[-240:] if self.frames else ()) if a + 0.03 < t < b]
        rested = b - max(came, default=a) > 0.1
        if len(came) > 1 + 2.5 * late and rested and max(came) - a < PATIENCE:  # a button that lights up, a last letter: what came after it was still
            a = max(came) + 0.05
        elif len(came) > 1 + 2.5 * late:  # more than a blinking caret
            if late <= PATIENCE:
                return
            a += PATIENCE
            self.note(f"The Mac was too busy before step {self.i}: {b - a:.1f} s of waiting were cut while the page was moving, so its animation jumps there. {AGAIN}")
        self._point(a)
        self.clock.leave_out(a, b)
        self._point(b)

    async def _step(self, st: Step) -> None:
        from playwright.async_api import Error

        a = {"t": self.now(), "do": st.do, "label": st.title()}
        await self._watch_values()
        self.moving = []
        if st.note:
            a["note"] = st.note
        try:
            more = await getattr(self, f"_{st.do}")(st)
        except (UserError, Error) as e:
            if st.optional:
                self.note(f"Step {self.i} ({st.do} {st.title()}) was skipped: {str(e).splitlines()[0]}")
                return
            raise await self._explain(st, e) from None
        if st.do not in ("pause", "run", "shot"):
            self.done.append({**a, "end": self.now(), **(more or {}), **({"moving": self.moving} if st.do == "scroll" else {})})
        ended = (more or {}).get("end") or self.now()
        if st.do in ("tap", "press", "run"):
            ended = await self._arrive() or ended
        if st.do == "shot":
            self._rest("look", ended, st.ms or 0)
        elif st.do not in ("pause", "wait"):  # those plan by themselves
            self._rest({"open": "open", "type": "type", "scroll": "scroll", "hover": "hover", "run": "look"}.get(st.do, "tap"), ended, None if st.do == "scroll" else st.ms)

    async def _readable(self) -> list[str]:
        """The names of the private values somebody could read on the page now."""
        from playwright.async_api import Error

        out: set[str] = set()
        for f in self.page.frames if self.hidden and self.page else ():
            with contextlib.suppress(Error):  # a frame on its way to another page
                out.update(secrets.found(await f.evaluate(READABLE), self.hidden))
        return sorted(out)

    async def _watch_values(self) -> None:
        """Looked at before every step and at the end, so what is shown only in between goes unnoticed."""
        if self.clock.rolling:
            for n in await self._readable():
                self.note(f"The page shows the value of {n} as readable text while it is filmed, first noticed before step {self.i}. The log does not have it, but the film may show it: look at it before you publish it. Leave that part out with film=false, or hide it with options.hide", once=n)

    async def _arrive(self) -> float | None:
        """When a tap leads to another page, go on there: the next step must not find its target on the old one. Returns when it was there."""
        for _ in range(4):  # the news of it takes a moment
            if self.opening or self.wanted is not None or self.leaving is not None:
                break
            await self.sleep(0.04)
        else:
            return None
        until = self.now() + 20
        while ((self.wanted is None) if self.opening else (self.leaving is not None and self.wanted is None)) and self.now() < until:
            await self.sleep(0.04)
        page, self.wanted, self.opening = self.wanted, None, False
        if page is not None and not page.is_closed():
            await page.wait_for_load_state("domcontentloaded")
            await self._watch(page)
        return self.now()

    async def _explain(self, st: Step, e: Exception) -> UserError:
        from playwright.async_api import Error

        shot = self.out.with_name(f"stopped-at-step-{self.i}.png")
        see = ""
        try:
            names = [q[:40] for q in secrets.scrub(await self.page.evaluate(ON_SCREEN), list(self.hidden.values()))]
            if shown := await self._readable():
                kept = f"No picture was kept: the page shows the value of {', '.join(shown)} as readable text"
            else:
                await self.page.screenshot(path=str(shot), timeout=5000)
                kept = f"Picture: {shot}"
            see = f"On screen now: {', '.join(names) or 'no text'}. {kept}"
        except Error:
            pass
        first = e.message if isinstance(e, UserError) else str(e).splitlines()[0]
        hint = " ".join(q for q in (e.hint if isinstance(e, UserError) else None, see) if q)
        return UserError(f"Step {self.i} ({st.do} {st.title()}) did not work: {first}", hint or None)

    async def _retry(self, fn: Callable[[], Awaitable[Any]], until: float) -> Any:
        """Again when the page changed under our hands; everything up to the tap itself can be repeated."""
        from playwright.async_api import Error

        while True:
            try:
                return await fn()
            except Error as e:
                if self.now() > until or not any(q in str(e) for q in MOVED_ON):
                    raise
                await self.sleep(0.15)

    # ---- finding things

    def _ways(self, f: Any, on: str | dict[str, Any], do: str) -> list[Any]:
        """Locators to try in one frame, the most exact first."""
        if isinstance(on, dict):
            root = f.locator(on["in"]) if on.get("in") else f
            exact = bool(on.get("exact"))
            if on.get("selector"):
                return [root.locator(on["selector"])]
            if on.get("testid"):
                return [root.get_by_test_id(on["testid"])]
            if on.get("role"):
                name = on.get("name") or on.get("text")
                return [root.get_by_role(on["role"], name=name, exact=True), root.get_by_role(on["role"], name=name)] if name and not exact else [root.get_by_role(on["role"], name=name, exact=exact)]
            for k, by in (("label", root.get_by_label), ("placeholder", root.get_by_placeholder)):
                if on.get(k):
                    return [by(on[k], exact=True), by(on[k], exact=exact)]
            text = on.get("text") or on.get("name")
            if not text:
                raise UserError(f"This target says nothing to look for: {on}", "Give text, role with name, selector, testid, label or placeholder")
            return self._ways(root, str(text), do)
        out = []
        for exact in (True, False):
            if do == "type":
                out += [f.get_by_label(on, exact=exact), f.get_by_placeholder(on, exact=exact), f.get_by_role("textbox", name=on, exact=exact)]
                continue
            if do in ("tap", "hover", "select"):
                q = f.get_by_role("button", name=on, exact=exact)
                for role in ("link", "tab", "menuitem", "option", "checkbox", "radio", "switch", "combobox"):
                    q = q.or_(f.get_by_role(role, name=on, exact=exact))
                out += [q, f.get_by_label(on, exact=exact), f.get_by_placeholder(on, exact=exact)]
            out += [f.get_by_text(on, exact=exact), f.get_by_alt_text(on, exact=exact), f.get_by_title(on, exact=exact)]
        return out

    async def _look(self, on: str | dict[str, Any], do: str) -> Any | None:
        """The visible element a target means, or None."""
        nth = on.get("nth") if isinstance(on, dict) else None
        for f in self.page.frames:
            for q in self._ways(f, on, do):
                q = q.filter(visible=True)
                n = await q.count()
                if not n:
                    continue
                if nth is not None:
                    return q.nth(int(nth)) if int(nth) < n else None
                pick = 0
                if n > 1:
                    for k in range(min(n, 12)):
                        b = await q.nth(k).bounding_box()
                        if b and b["y"] > 0 and b["y"] + b["height"] < self.h and b["x"] >= 0 and b["x"] + b["width"] <= self.w:
                            pick = k
                            break
                    if do != "wait":
                        self.note(f"Step {self.i}: {n} elements match {_say(on)}; number {pick} was used. Say which with \"nth\" or \"in\" if it was the wrong one")
                return q.nth(pick)
        return None

    async def _find(self, st: Step) -> Any:
        until = self.now() + st.timeout
        on = st.on if st.on is not None else ""
        waited = False
        while True:
            looked = self.now()
            q = await self._retry(lambda: self._look(on, st.do), until)
            if q is not None:
                if waited:
                    self._appeared(looked, st)
                return q
            waited = True
            self._go_on()
            if self.now() > until:
                raise UserError(f"nothing on the page matches {_say(on)} after {st.timeout:g} s", "Use the words as they are on the screen, or a selector.")
            await self.sleep(0.05)

    def _appeared(self, t: float, st: Step) -> None:
        """The page was working until t. That belongs in the film, and so does a moment to see what came."""
        if not self.quiet:
            self.due = max(self.due, t + (st.ms / 1000 if st.do == "wait" and st.ms is not None else self.human.pause(self.i, "look")))

    # ---- moving about

    async def _glide(self, how: dict[str, Any], frame: Any, ms: float | None) -> tuple[float, float]:
        """Scroll the box that was found last, at the planned moment; returns when it began and ended."""
        dx, dy = how["dx"], how["dy"]
        main = dy if abs(dy) >= abs(dx) else dx
        parts = self.human.glides(self.i, main, max(how["view"], 0.5 * self.h), 1 if self.quiet else ms)
        plan = [{"dx": dx * p["px"] / main, "dy": dy * p["px"] / main, "ms": p["ms"], "rest": p["rest"]} for p in parts]
        await self._until(0.0 if self.quiet else self.due - 0.3)
        got = await self._meanwhile(frame.evaluate(GLIDE, [plan, 0 if self.quiet else self.due * 1000]), 0)  # the page itself waits for the moment, so the way there costs nothing
        began, end = got["began"], got["end"]
        if not self.quiet:
            self._leave_out(self.due, began)
        if got["moved"] < 2 and abs(dy) > 8:  # a page that scrolls by itself listens to the wheel only
            began = self.now()
            for p in plan:
                n, last, a = max(1, round(p["ms"] / 16)), 0.0, self.now()
                for k in range(1, n + 1):
                    s = 1 - (1 - (k / n) ** 1.4) ** 2.1
                    await self.cdp.send("Input.dispatchMouseEvent", {"type": "mouseWheel", "x": self.w / 2, "y": self.h / 2, "deltaX": 0, "deltaY": p["dy"] * (s - last)})
                    last = s
                    await self.sleep(max(0.0, a + k * 0.016 - self.now()))
                await self.sleep(p["rest"] / 1000)
            end = self.now()
        self.due = max(self.due, end)
        at = began
        for p in parts:  # at its slow end a flick moves less than a point per picture
            self.moving.append((at, at + 0.85 * p["ms"] / 1000))
            at += (p["ms"] + p["rest"]) / 1000
        return began, end

    async def _bring(self, q: Any, must: bool = False, ms: float | None = None) -> tuple[float, float] | None:
        """Scroll until the element can be seen. When that began and ended, or None if nothing moved."""
        span: tuple[float, float] | None = None
        for k in range(5):
            how = await q.evaluate(REACH, {"must": must and k == 0, "at": 0.42, "edge": 0.0 if must and k else 0.09})
            if how is None:
                break
            a, b = await self._glide(how, await self._frame(q), ms)
            span = (span[0] if span else a, b)
        at = await q.bounding_box()
        if at and (at["y"] + at["height"] <= 0 or at["y"] >= self.h):
            await q.scroll_into_view_if_needed(timeout=3000)
        return span

    async def _frame(self, q: Any) -> Any:
        h = await q.element_handle()
        return await h.owner_frame() or self.page

    async def _aim(self, st: Step) -> Aim:
        """Find the target, bring it on screen and choose the spot. Done during the rest before the action."""
        from playwright.async_api import Error

        until = self.now() + st.timeout

        async def go() -> Aim:
            q = await self._find(st)
            span = await self._bring(q)
            if span and not self.quiet:
                self.done.append({"t": span[0], "end": span[1], "do": "scroll", "label": f"to {st.title()}"})
                self._rest("look", span[1])
            el = (await q.evaluate_handle("(el, s) => el.matches('input,select,textarea') ? el : el.closest(s) || el", PRESSABLE)).as_element()
            left = max(1000.0, (until - self.now()) * 1000)
            try:
                await el.click(trial=True, timeout=left)  # waits until it stands still, is enabled and nothing lies on top
            except Error as e:
                if "intercepts pointer events" in str(e):
                    m = re.search(r"(<[^\n]{0,120}?>)[^\n]*intercepts pointer events", str(e))
                    raise UserError(f"{_say(st.on)} is covered by {m.group(1) if m else 'something else'}", 'Close what covers it in a step before, for example {"do":"tap","on":"Accept","film":false,"optional":true}, or hide it with options.hide=["css selector"].') from None
                if "not enabled" in str(e):
                    raise UserError(f"{_say(st.on)} is disabled", "Fill in what it is waiting for first.") from None
                raise
            b = await el.bounding_box()
            if b is None:
                raise UserError(f"{_say(st.on)} went away", "Wait for it first.")
            box = (b["x"], b["y"], b["width"], b["height"])
            seen = (max(0.0, box[0]), max(0.0, box[1]), min(self.w, box[0] + box[2]), min(self.h, box[1] + box[3]))
            p = self.human.spot(self.i, (seen[0], seen[1], seen[2] - seen[0], seen[3] - seen[1]))
            r = await el.evaluate("el => { const r = el.getBoundingClientRect(); return [r.left, r.top, r.width, r.height] }")
            if not await el.evaluate(ON_TOP, [p[0] - box[0] + r[0], p[1] - box[1] + r[1]]):
                p = (box[0] + box[2] / 2, box[1] + box[3] / 2)
            return Aim(el, seen, p, [*r, p[0] - box[0] + r[0], p[1] - box[1] + r[1]], await el.evaluate(NAME))

        return await self._retry(go, until)

    async def _ready(self, st: Step) -> Aim:
        """The target at the moment the action begins. What was prepared early is looked at once more: the page may have changed meanwhile."""
        from playwright.async_api import Error

        for _ in range(6):
            aim = await self._aim(st)
            if self.quiet:
                return aim
            await self._until(self.due - 0.07)
            with contextlib.suppress(Error):  # the element is gone, and so is its page
                if await aim.el.evaluate(SAME, aim.check):
                    await self._begin()
                    return aim
        raise UserError(f"{_say(st.on)} does not stand still", "Wait for something that shows the page is ready first.")

    async def _move(self, to: tuple[float, float], size: float) -> None:
        """Lead the pointer to a place."""
        if self.touch:
            return
        if self.quiet:
            self.at = to
            await self.page.mouse.move(*to)
            return
        t0, way = self.due, self.human.path(self.i, self.at, to, size)
        self._point(t0)
        for dt, x, y in way:
            wait = t0 + dt - self.now()
            if wait > 0:
                await self.sleep(wait)
            self.at = (x, y)
            self._point(t0 + dt)  # as planned: the pointer is drawn from this path, and a busy Mac must not make it stutter
            await self.cdp.send("Input.dispatchMouseEvent", {"type": "mouseMoved", "x": x, "y": y})
        await self.page.mouse.move(*to)
        self.at = to
        self.due = max(self.due, t0 + way[-1][0])

    async def _press_at(self, p: tuple[float, float]) -> tuple[float, float]:
        """Finger or button down and up again; returns both moments."""
        hold = 0.03 if self.quiet else self.human.rng(self.i, "hold").uniform(0.06, 0.11)
        t = self.now()
        if self.touch:
            await self.cdp.send("Input.dispatchTouchEvent", {"type": "touchStart", "touchPoints": [{"x": p[0], "y": p[1]}]})
            await self.sleep(max(0.0, t + hold - self.now()))
            up = self.now()
            await self.cdp.send("Input.dispatchTouchEvent", {"type": "touchEnd", "touchPoints": []})
        else:
            await self.page.mouse.down()
            await self.sleep(max(0.0, t + hold - self.now()))
            up = self.now()
            await self.page.mouse.up()
        if t < self.pressed < t + 3:
            up += self.pressed - t
            t = self.pressed
        self._point(t)
        self._point(up)
        return t, up

    async def _hit(self, st: Step) -> dict[str, Any]:
        aim = await self._ready(st)
        el, box, p = aim.el, aim.box, aim.at
        await self._move(p, aim.size)
        if not self.touch and not self.quiet:
            self.due += self.human.rng(self.i, "settle").uniform(0.08, 0.2)
            b = await el.bounding_box()  # a menu may have moved it under the pointer
            if b and abs(b["y"] + b["height"] / 2 - (box[1] + box[3]) / 2) > b["height"] / 2:
                box = (max(0.0, b["x"]), max(0.0, b["y"]), min(self.w, b["x"] + b["width"]), min(self.h, b["y"] + b["height"]))
                p = self.human.spot(self.i, (b["x"], b["y"], b["width"], b["height"]))
                await self._begin()
                await self._move(p, b["height"])
            await self._begin()
        if st.file:
            async with self.page.expect_file_chooser(timeout=st.timeout * 1000) as fc:
                t, up = await self._press_at(p)
            await (await fc.value).set_files(str(Path(st.file).expanduser()))
        else:
            t, up = await self._press_at(p)
        self.clicks.append(self._hit_at(t, p, box, st, aim.name))
        return {"t": t, "end": up}

    def _hit_at(self, t: float, p: tuple[float, float], box: tuple[float, float, float, float], st: Step, named: str) -> dict[str, Any]:
        return {"t": t, "x": round(p[0] / self.w, 4), "y": round(p[1] / self.h, 4), "label": st.title(), "name": named or st.target_name(), "box": [round(v / (self.h if k % 2 else self.w), 4) for k, v in enumerate(box)]}

    # ---- one method for each kind of step

    async def _open(self, st: Step) -> dict[str, Any]:
        from playwright.async_api import Error

        t = await self._begin()
        try:
            await self._meanwhile(self.page.goto(st.url, wait_until="load", timeout=max(30.0, st.timeout) * 1000), 5)
        except Error as e:
            why = self.net.why(st.url or "") if self.net else ""
            raise UserError(f"the page did not open: {why or str(e).splitlines()[0].removeprefix('Page.goto: ')}", "Is the address right, and is the app running?" if not why.startswith(("setup", "it has")) else None) from None
        await self._retry(lambda: self._meanwhile(self.page.evaluate("document.fonts.ready.then(() => 1)"), 3), self.now() + 5)
        ended = self.now()
        with contextlib.suppress(Error):  # a page that never stops talking
            await self._meanwhile(self.page.wait_for_load_state("networkidle", timeout=2500), 3)
        return {"t": t, "end": ended}

    async def _tap(self, st: Step) -> dict[str, Any]:
        return await self._hit(st)

    async def _hover(self, st: Step) -> dict[str, Any] | None:
        if self.touch:
            self.note(f"Step {self.i}: a finger cannot hover; nothing was done")
            return None
        aim = await self._ready(st)
        t = self.due
        await self._move(aim.at, aim.size)
        return {"t": t, "end": self.due}

    async def _type(self, st: Step) -> dict[str, Any]:
        from playwright.async_api import Error

        said = self.hidden[st.secret] if st.secret else st.text or ""
        if st.on is not None:
            self._rest("look", (await self._hit(st))["end"])
        el = None
        for f in self.page.frames:
            h = (await f.evaluate_handle("() => { let e = document.activeElement; while (e && e.shadowRoot && e.shadowRoot.activeElement) e = e.shadowRoot.activeElement; return e }")).as_element()
            if h and await h.evaluate("e => e.matches('input,textarea,[contenteditable],[contenteditable] *')"):
                el = h
        if el is None:
            raise UserError("no text field has the focus", 'Say where to type: {"do":"type","into":"Email","text":"..."}.')
        if st.secret:
            await el.evaluate(DOTS)
        full = await el.evaluate("e => (e.value ?? e.innerText ?? '').length")
        t = end = await self._begin()
        if full:
            await self.page.keyboard.press("ControlOrMeta+a")
            if not said:
                await self.page.keyboard.press("Backspace")
        if self.quiet:
            await self.page.keyboard.insert_text(said) if said else None
        else:
            for k, (ch, wait) in enumerate(zip(said, self.human.keys(self.i, said), strict=True)):
                end += wait if k else 0.0
                await self.sleep(max(0.0, end - self.now()))
                await (self.page.keyboard.press("Enter") if ch == "\n" else self.page.keyboard.type(ch))
        if st.secret:
            with contextlib.suppress(Error):  # the page may have gone on by itself
                await el.evaluate("() => window.__fwDotsEnd()")
        return {"t": t, "end": max(end, self.now() - 0.15), **({} if st.secret else {"text": said})}  # a little behind the plan goes unseen; more needs its rest too

    async def _press(self, st: Step) -> dict[str, Any]:
        t = await self._begin()
        await self.page.keyboard.press(st.key)
        return {"t": t, "end": t + 0.05}

    async def _select(self, st: Step) -> dict[str, Any]:
        from playwright.async_api import Error

        aim = await self._ready(st)
        if not await aim.el.evaluate("e => e.matches('select')"):
            raise UserError(f"{_say(st.on)} is not a <select> field", "Tap it to open it, then tap the option.")
        await self._move(aim.at, 40)
        self.note("The list of a <select> field is drawn by the system and is not in the film; only the chosen value is")
        t = await self._begin()
        self._point(t)
        self.clicks.append(self._hit_at(t, aim.at, aim.box, st, aim.name))
        try:
            await aim.el.select_option(label=st.value, timeout=2000)
        except Error:
            await aim.el.select_option(value=st.value, timeout=2000)
        return {"t": t, "end": t + 0.1, "text": st.value}

    async def _scroll(self, st: Step) -> dict[str, Any]:
        span: tuple[float, float] | None = None
        if st.on is None or st.on in ("top", "bottom"):
            by = st.by if st.by is not None else 0.0
            down = st.on == "bottom" or (st.on is None and by > 0)
            how = await self.page.evaluate(ROOM, {"by": by, "end": st.on is not None, "sign": 1 if down else -1})
            if abs(how["dy"]) < 2 and how["some"] is False:
                how["dy"] = by  # nothing here scrolls the usual way: let the wheel try
            if abs(how["dy"]) >= 2:
                span = await self._glide(how, self.page, st.ms)
            else:
                self.note(f"Step {self.i}: the page is already at the {'bottom' if down else 'top'}")
        else:

            async def go() -> None:
                nonlocal span
                span = await self._bring(await self._find(st), must=True, ms=st.ms) or span

            await self._retry(go, self.now() + st.timeout)
        t, end = span or (self.due, self.due)
        return {"t": t, "end": end} if not self.quiet else {}

    async def _wait(self, st: Step) -> dict[str, Any]:
        t = self.now()
        if st.on is not None:
            await self._find(st)
            return {"t": t}
        until, waited = t + st.timeout, False
        assert st.gone is not None
        while True:
            looked = self.now()
            if await self._retry(lambda: self._look(st.gone or "", "wait"), until) is None:
                if waited:
                    self._appeared(looked, st)
                return {"t": t}
            waited = True
            if self.now() > until:
                raise UserError(f"{_say(st.gone)} is still on the page after {st.timeout:g} s", "Give a longer timeout.")
            self._go_on()
            await self.sleep(0.05)

    async def _pause(self, st: Step) -> None:
        if self.quiet:
            await self._until(self.now() + (st.ms or 0) / 1000)
        else:
            self.due += (st.ms or 0) / 1000

    async def _shot(self, st: Step) -> dict[str, Any]:
        """A still in full quality. Taking it is left out of the film."""
        from .stills import photograph

        t = await self._begin()
        self.shots.append(await photograph(self, st))
        if self.clock.rolling:
            now = self.now()
            self.clock.leave_out(t, now)
            self.due = now
        return {"t": t, "end": self.now()}

    async def _run(self, st: Step) -> None:
        await self._begin()
        try:
            await asyncio.wait_for(self._meanwhile(self.page.evaluate(st.js)), st.timeout)
        except TimeoutError:
            raise UserError(f"The script of a run step did not finish within {st.timeout:g} s", "Let it return, or give the step a longer timeout") from None


def _say(on: str | dict[str, Any] | None) -> str:
    return f'"{on}"' if isinstance(on, str) else str(on)


def free_folder(root: Path, name: str) -> Path:
    """A new folder for one take; earlier takes are never touched."""
    base = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")[:50] or "take"
    n = 1
    while (root / f"{base}-{n}").exists():
        n += 1
    f = root / f"{base}-{n}"
    f.mkdir(parents=True)
    return f


def drop(folder: Path) -> None:
    """Remove a take that produced nothing."""
    if folder.exists() and not any(folder.iterdir()):
        shutil.rmtree(folder)
