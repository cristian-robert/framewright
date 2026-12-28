"""Films a page picture by picture. Time in the page stands still while a picture is taken and then moves on by exactly one frame, so a
canvas or WebGL game that is too heavy to film live comes out smooth, and the same on every run as long as it waits for nothing from the
network while it is filmed."""

from __future__ import annotations

import asyncio
import base64
import time
from collections.abc import Awaitable
from typing import Any

from ..core.errors import UserError
from . import gate
from .setup import DATE, moment
from .steps import Step
from .web import SAME, Aim, _say, _Take, launch

# Everything in the page that tells or waits for time. T: milliseconds since the take began; a page's own clock begins with the page.
CLOCK = r"""(() => {
  let T = 0, id = 1; try { T = +sessionStorage.getItem('__fwT') || 0 } catch (e) {}
  let born = T, raf = new Map(), timers = new Map(); const seen = new WeakMap(), films = new WeakMap();
  addEventListener('pagehide', () => { try { sessionStorage.setItem('__fwT', String(T)) } catch (e) {} });
  Object.defineProperty(window, '__fwWall', {value: () => %(base)s + T});
  performance.now = () => T - born;
  window.requestAnimationFrame = f => { raf.set(++id, f); return id };
  window.cancelAnimationFrame = i => { raf.delete(i) };
  const add = (f, d, rep, a) => { timers.set(++id, {f, at: T + Math.max(0, +d || 0), rep: rep ? Math.max(1, +d || 1) : 0, a}); return id };
  window.setTimeout = (f, d, ...a) => add(f, d, false, a); window.setInterval = (f, d, ...a) => add(f, d, true, a);
  window.clearTimeout = window.clearInterval = i => { timers.delete(i) };
  window.requestIdleCallback = f => add(() => f({didTimeout: false, timeRemaining: () => 10}), 1, false, []); window.cancelIdleCallback = i => { timers.delete(i) };
  const run = f => { try { typeof f === 'function' ? f() : (0, eval)(f) } catch (e) { later(() => { throw e }) } }, later = queueMicrotask.bind(window);
  const each = %(each)s;
  Object.defineProperty(window, '__fwEach', {value: each});
  Object.defineProperty(window, '__fwStep', {value: async (to, film) => {
    if (film !== null && each) await each(film[0], film[1]);
    for (let guard = 0; guard < 20000; guard++) {
      let next = null, k = null; for (const [i, t] of timers) if (t.at <= to && (next === null || t.at < next.at)) { next = t; k = i }
      if (!next) break;
      T = Math.max(T, next.at); if (next.rep) next.at += next.rep; else timers.delete(k);
      run(() => next.f(...next.a)); await null;
    }
    T = to; const due = [...raf.values()]; raf.clear(); for (const f of due) run(() => f(T - born));
    for (const a of document.getAnimations()) try {
      if (!seen.has(a)) { if (a.playState !== 'running') continue; seen.set(a, T - (+a.currentTime || 0) / (a.playbackRate || 1)); a.pause() }
      if (a.playState === 'finished') continue;
      if (a.playState === 'running') a.pause();
      const at = (T - seen.get(a)) * a.playbackRate, end = a.effect.getComputedTiming().endTime;
      at >= end ? (a.finish(), seen.delete(a)) : a.currentTime = at;
    } catch (e) {}
    await Promise.all([...document.querySelectorAll('video')].map(v => new Promise(done => {
      if (!films.has(v)) { if (v.paused) return done(); films.set(v, T - v.currentTime * 1000); v.pause() }
      let at = (T - films.get(v)) / 1000; const long = v.duration || 1e9; at = v.loop ? at %% long : Math.min(at, long - 0.01);
      if (Math.abs(v.currentTime - at) < 1e-3) return done(); v.addEventListener('seeked', () => done(), {once: true}); v.currentTime = at })));
  }});
})();"""


class Exact(_Take):
    """The same steps and the same pace, counted in pictures instead of seconds."""

    def __init__(self, *a: Any, **kw: Any):
        super().__init__(*a, **kw)
        self.port = None
        self.base = round(time.time())
        self.n = 0  # pictures since the take began, filmed or not
        self.filmed = 0
        if self.look.setup.random is None:
            self.look.setup.random = self.look.seed

    def now(self) -> float:
        return self.base + self.n / self.look.fps

    async def sleep(self, seconds: float) -> None:
        """Let this much time pass in the page, one picture after the other."""
        for _ in range(max(1, int(seconds * self.look.fps + 0.999))):
            await self._next()

    async def _next(self) -> None:
        from playwright.async_api import Error

        self._go_on()
        self.n += 1
        film = [self.filmed / self.look.fps, self.filmed] if self.clock.rolling else None
        began = time.time()
        try:
            await asyncio.wait_for(self.page.evaluate("([to, film]) => window.__fwStep && window.__fwStep(to, film)", [self.n * 1000 / self.look.fps, film]), 60)
            if self.clock.rolling:
                await self._shutter()
                return
        except TimeoutError:
            raise UserError("The page needed more than a minute for one picture") from None
        except Error as e:
            if self.page.is_closed():
                raise
            if "each_frame" in str(e):
                raise UserError(f"The script of setup.each_frame stopped: {str(e).splitlines()[0].split('each_frame: ')[-1]}") from None
        # off camera, or between two pages: what comes from the network still takes real time
        await asyncio.sleep(max(0.0, 1 / self.look.fps - (time.time() - began)))

    async def _expose(self) -> None:
        """The first picture; every later one follows a step of the clock."""
        if self.look.setup.each_frame:
            await self.page.evaluate("window.__fwEach(0, 0)")
        await self._shutter()

    def _rest(self, kind: str, since: float, ms: float | None = None) -> None:
        """A film without a hand in it, of a game that plays itself, lasts exactly as long as its pauses say."""
        if kind in ("open", "end") and not any(st.do in ("tap", "type", "scroll", "hover", "press", "select") for st in self.steps if st.filmed):
            ms = 0
        super()._rest(kind, since, ms)

    async def _shutter(self) -> None:
        got = await asyncio.wait_for(self.cdp.send("Page.captureScreenshot", {"format": "jpeg", "quality": 95}), 60)
        if self.frames:
            self.frames.add(self.now(), base64.b64decode(got["data"]))
        self.filmed += 1

    async def _meanwhile[T](self, work: Awaitable[T], patience: float = 0.5) -> T:
        """The page's clock moves only if the work is not done without it: how long Chrome really needs must not change the film."""
        task = asyncio.ensure_future(work)
        try:
            await asyncio.wait({task}, timeout=patience)
            while not task.done():
                await self.sleep(0)
                await asyncio.wait({task}, timeout=0.01)
            return await task
        finally:
            task.cancel()

    async def _open(self, st: Step) -> dict[str, Any]:
        did = await super()._open(st)
        await self.sleep(0.5)  # what the page puts off until after loading
        return {**did, "end": self.now()}

    async def _browser(self, pw: Any) -> Any:
        return await launch(pw, self.s, more=("--use-angle=metal", "--enable-gpu", *(gate.flags() if self.look.setup.network else ())))  # a picture asked for has the scale of the browser, not of the page

    async def _film(self, cdp: Any) -> None:
        """No camera: every picture is asked for."""

    async def _before(self, box: Any) -> None:
        s = self.look.setup
        start = round((moment(s.time) or self.base) * 1000)
        each = f"async (t, frame) => {{ try {{ {s.each_frame}\n }} catch (e) {{ throw new Error('each_frame: ' + (e && e.message || e)) }} }}" if s.each_frame else "null"
        await box.add_init_script(CLOCK % {"base": self.base * 1000, "each": each})
        await box.add_init_script(DATE % (f"() => {start}" if s.frozen else f"() => Math.floor({start - self.base * 1000} + window.__fwWall())"))
        await box.add_init_script("document.addEventListener('DOMContentLoaded', () => { const s = document.createElement('style'); s.textContent = '*{caret-color:transparent!important;scroll-behavior:auto!important}'; document.documentElement.append(s) })")

    def _leave_out(self, a: float, b: float) -> None:
        """Nothing is ever late here."""

    async def _aim(self, st: Step) -> Aim:
        """Between two pictures everything stands still, so whether the target rests shows only in the next ones."""
        for _ in range(60):
            aim = await super()._aim(st)
            await self.sleep(2 / self.look.fps)
            if await aim.el.evaluate(SAME, aim.check):
                return aim
        raise UserError(f"{_say(st.on)} does not stand still", "Wait for something that shows the page is ready first.")
