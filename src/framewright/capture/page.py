"""A product page as material: screenshots, product pictures, logo, words, price and colours. robots.txt decides whether it may be read."""

from __future__ import annotations

import contextlib
import io
import ipaddress
import json
import re
import socket
from collections.abc import Callable
from pathlib import Path
from typing import Any
from urllib.parse import urljoin, urlsplit
from urllib.robotparser import RobotFileParser

import httpx

from ..core.errors import UserError
from .web import SIZES, alone, dress, launch

AGENT = "framewright"
ACCEPT = {"JPEG": "jpg", "PNG": "png", "WEBP": "webp", "GIF": "gif", "AVIF": "avif"}

FACTS = r"""() => {
  const text = e => (e && (e.innerText || e.textContent) || '').trim().replace(/\s+/g, ' '), meta = n => { const e = document.querySelector(`meta[property="${n}"],meta[name="${n}"],meta[itemprop="${n}"]`); return e ? (e.content || '').trim() : '' };
  const data = [];
  for (const s of document.querySelectorAll('script[type="application/ld+json"]')) { try { data.push(JSON.parse(s.textContent)) } catch (e) {} }
  const shown = e => { const r = e.getBoundingClientRect(), s = getComputedStyle(e); return r.width > 1 && r.height > 1 && s.visibility !== 'hidden' && s.display !== 'none' && +s.opacity > .1 };
  const money = /(?:(?:€|\$|£|EUR|USD|GBP|RON)\s?\d[\d.,  ]*\d|\d[\d.,  ]*\s?(?:€|\$|£|lei\b|RON\b|EUR\b|USD\b|GBP\b))/i;
  let price = '', big = 0;
  const walk = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT);
  for (let n = walk.nextNode(); n; n = walk.nextNode()) {
    const e = n.parentElement, holder = e && e.closest('[class*=price i],[id*=price i],[itemprop=price]') || e; if (!e || /^(SCRIPT|STYLE|NOSCRIPT)$/.test(e.tagName) || !/\d/.test(n.data) || !shown(e)) continue;
    const s = getComputedStyle(e), t = text(holder).slice(0, 80), m = t.match(money); if (!m || s.textDecorationLine.includes('line-through') || e.closest('del,s,strike')) continue;
    const y = e.getBoundingClientRect().top + scrollY, w = parseFloat(s.fontSize) * (y < innerHeight * 1.5 ? 1 : .4) * (holder !== e || /price/i.test(e.className) ? 1.6 : 1); if (w > big) { big = w; price = m[0].trim() } }
  const pics = []; const src = i => { const c = (i.getAttribute('srcset') || '').split(/,\s+/).map(s => s.trim().split(/\s+/)).filter(a => a[0]).map(a => [a[0], parseFloat(a[1]) || 1]).sort((a, b) => b[1] - a[1]); return c.length ? c[0][0] : i.currentSrc || i.src };
  for (const i of document.querySelectorAll('img')) { const r = i.getBoundingClientRect(); if (!src(i) || i.closest('footer,nav')) continue;
    pics.push({ url: new URL(src(i), location.href).href, alt: (i.alt || '').trim().slice(0, 90), area: r.width * r.height, w: i.naturalWidth, h: i.naturalHeight, y: r.top + scrollY, main: !!i.closest('main,[class*=product i],[class*=gallery i],article') }) }
  const l = [...document.querySelectorAll('header img,a[href="/"] img,img[class*=logo i],img[alt*=logo i],img[src*=logo i]')].find(shown);
  const act = [...document.querySelectorAll('button,a,[role=button],input[type=submit]')].filter(shown).map(e => { const s = getComputedStyle(e), r = e.getBoundingClientRect(); return { text: text(e).slice(0, 40), color: s.backgroundColor, area: r.width * r.height, y: r.top } }).filter(b => b.text && !/^rgba?\(.*, 0\)$/.test(b.color) && b.color !== 'transparent' && b.area < innerWidth * 200).sort((a, b) => (a.y > innerHeight) - (b.y > innerHeight) || b.area - a.area)[0];
  const main = document.querySelector('main,article,[role=main]') || document.body, h = document.querySelector('h1');
  return { url: location.href, lang: document.documentElement.lang || '', title: document.title.trim(), h1: text(h), description: meta('description') || meta('og:description'), site: meta('og:site_name'), og: [meta('og:image'), meta('og:title')], theme: meta('theme-color'),
    price_meta: [meta('product:price:amount') || meta('og:price:amount') || (document.querySelector('[itemprop=price]') || { getAttribute() { return '' } }).getAttribute('content') || '', meta('product:price:currency') || meta('og:price:currency') || meta('priceCurrency')], price_text: price, data,
    headings: [...main.querySelectorAll('h2,h3')].filter(shown).map(text).filter(t => t && t.length < 120).slice(0, 14), points: [...main.querySelectorAll('li')].filter(e => shown(e) && !e.closest('nav,header,footer')).map(text).filter(t => t.length > 8 && t.length < 160).slice(0, 14),
    words: [...main.querySelectorAll('p')].filter(shown).map(text).filter(t => t.length > 40).slice(0, 8), pics, logo: l ? new URL(l.currentSrc || l.src, location.href).href : '', button: act || null,
    fonts: [h || document.body, document.body].map(e => getComputedStyle(e).fontFamily.split(',')[0].replace(/["']/g, '').trim()) };
}"""
# Cookie boxes and pop-ups are only hidden for the picture; nothing is accepted or refused in anybody's name.
UNCOVER = r"""() => { for (const e of document.querySelectorAll('body *')) { const s = getComputedStyle(e); if (s.position !== 'fixed' && s.position !== 'sticky') continue;
    if (/cookie|consent|gdpr|confiden[țt]|newsletter|onetrust|cookiebot/i.test((e.id + ' ' + e.className + ' ' + (e.innerText || '').slice(0, 600)))) e.style.setProperty('display', 'none', 'important') }
  for (const e of [document.documentElement, document.body]) e.style.setProperty('overflow', 'visible', 'important') }"""


class Private(Exception):
    """A page points at an address inside the person's own network."""


def _global(address: str) -> bool:
    ip = ipaddress.ip_address(address.split("%")[0])
    return (getattr(ip, "ipv4_mapped", None) or ip).is_global


def fetch(url: str, home: str, hops: int = 5) -> httpx.Response:
    """GET an address that a page named. The page is a stranger, so only public addresses are asked, at every redirect;
    home is the host and port the person gave, which may be on this Mac."""
    with httpx.Client(timeout=30, headers={"User-Agent": f"{AGENT}/0.1"}) as net:
        for _ in range(hops + 1):
            u = httpx.URL(url)
            if u.scheme not in ("http", "https") or not u.host:
                raise Private(url)
            asked = urlsplit(url).netloc == home
            if not asked:
                try:
                    found = socket.getaddrinfo(u.host, u.port or (443 if u.scheme == "https" else 80), type=socket.SOCK_STREAM)
                except (OSError, UnicodeError) as e:
                    raise httpx.ConnectError(f"{u.host} is not known: {e}") from None
                if not all(_global(str(q[4][0])) for q in found):
                    raise Private(url)
            with net.stream("GET", u) as r:
                peer = r.extensions["network_stream"].get_extra_info("server_addr")
                if not asked and peer and not _global(str(peer[0])):  # the name was answered differently the second time
                    raise Private(url)
                if r.is_redirect and r.next_request:
                    url = str(r.next_request.url)
                    continue
                r.read()
                return r
    raise httpx.TooManyRedirects(f"{url} keeps redirecting")


class Robots:
    """What each site allows, asked once per site."""

    def __init__(self, home: str) -> None:
        self.home = home
        self.known: dict[str, RobotFileParser] = {}

    def allows(self, url: str) -> bool:
        u = urlsplit(url)
        site = f"{u.scheme}://{u.netloc}"
        if site not in self.known:
            r = RobotFileParser()
            try:
                got = fetch(f"{site}/robots.txt", self.home)
            except httpx.HTTPError as e:
                raise UserError(f"{u.netloc} does not answer: {e}") from None
            if got.status_code >= 500 or got.status_code == 429:  # the site cannot say, which counts as no
                r.disallow_all = True
            elif got.status_code >= 400:
                r.allow_all = True
            else:
                r.parse(got.text.splitlines())
            self.known[site] = r
        return self.known[site].can_fetch(AGENT, url)


def _products(data: Any) -> list[dict[str, Any]]:
    """Every schema.org Product in the page's structured data."""
    out: list[dict[str, Any]] = []
    if isinstance(data, list):
        for x in data:
            out += _products(x)
    elif isinstance(data, dict):
        kind = data.get("@type")
        if "Product" in (kind if isinstance(kind, list) else [kind]) or kind == "ProductGroup":
            out.append(data)
        else:
            for v in data.values():
                if isinstance(v, (dict, list)):
                    out += _products(v)
    return out


def _price(p: dict[str, Any]) -> str:
    offers = p.get("offers") or (p.get("hasVariant") or [{}])[0].get("offers") or {}
    o = offers[0] if isinstance(offers, list) and offers else offers
    if not isinstance(o, dict):
        return ""
    spec = o.get("priceSpecification") or {}
    spec = spec[0] if isinstance(spec, list) and spec else spec
    amount = o.get("price") or o.get("lowPrice") or (spec.get("price") if isinstance(spec, dict) else None)
    unit = o.get("priceCurrency") or (spec.get("priceCurrency") if isinstance(spec, dict) else None) or ""
    return f"{'from ' if o.get('lowPrice') and not o.get('price') else ''}{amount} {unit}".strip() if amount else ""


def _strings(v: Any) -> list[str]:
    if isinstance(v, str):
        return [v]
    if isinstance(v, dict):
        return _strings(v.get("contentUrl") or v.get("url") or [])
    return [s for x in v for s in _strings(x)] if isinstance(v, list) else []


def colours(png: bytes, n: int = 5) -> list[str]:
    """The main colours of a picture, the largest first, without near doubles."""
    import cv2
    import numpy as np
    from PIL import Image

    im = np.asarray(Image.open(io.BytesIO(png)).convert("RGB").resize((160, 100), Image.Resampling.BOX))
    lab = cv2.cvtColor(im.astype(np.float32)[None].reshape(100, 160, 3) / 255, cv2.COLOR_RGB2LAB).reshape(-1, 3)
    cv2.setRNGSeed(1)
    _, who, mid = cv2.kmeans(lab, 12, np.zeros((0, 1), np.int32), (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.5), 3, cv2.KMEANS_PP_CENTERS)
    size = np.bincount(np.asarray(who, np.int64).ravel(), minlength=12) / len(lab)
    strong = np.hypot(mid[:, 1], mid[:, 2])
    keep: list[int] = []
    for i in np.argsort(-(size * (1 + strong / 25))):  # a small area of strong colour says more about a brand than much grey
        if size[i] > 0.004 and all(np.linalg.norm(mid[i] - mid[k]) > 14 for k in keep):
            keep.append(int(i))
    rgb = (np.clip(cv2.cvtColor(mid[None].astype(np.float32), cv2.COLOR_LAB2RGB)[0], 0, 1) * 255).round().astype(int)
    rgb[rgb >= 254] = 255
    return [f"#{r:02X}{g:02X}{b:02X}" for r, g, b in rgb[keep[:n]]]


def _hex(css: str) -> str | None:
    m = re.match(r"rgba?\((\d+), (\d+), (\d+)", css)
    return f"#{int(m[1]):02X}{int(m[2]):02X}{int(m[3]):02X}" if m else css.upper() if re.fullmatch(r"#[0-9a-fA-F]{6}", css) else None


async def _visit(url: str, folder: Path, hide: list[str], tell: Callable[[float, str], None]) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, tuple[str, bytes]]]:
    """What the page says, its screenshots, and the pictures that came with it by address."""
    from playwright.async_api import Error, async_playwright

    shots: list[dict[str, Any]] = []
    facts: dict[str, Any] = {}
    came: dict[str, tuple[str, bytes]] = {}

    async def keep(r: Any) -> None:
        if r.request.resource_type == "image" and r.status == 200:
            with contextlib.suppress(Error):
                came[r.url] = (r.headers.get("content-type", ""), await r.body())

    async with async_playwright() as pw:
        for name in ("desktop", "phone"):
            w, h, s, touch = SIZES[name]
            tell(0.1 if name == "desktop" else 0.4, f"opening the page, {name}")
            br = await launch(pw, s)
            try:
                page = await br.new_page(viewport={"width": w, "height": h}, device_scale_factor=s, is_mobile=touch, has_touch=touch, **dress(br, touch))
                if name == "desktop":
                    page.on("response", keep)
                try:
                    got = await page.goto(url, wait_until="load", timeout=45000)
                except Error as e:
                    raise UserError(f"{url} did not open: {str(e).splitlines()[0].removeprefix('Page.goto: ')}") from None
                if got and got.status >= 400:
                    raise UserError(f"{url} answered {got.status}", "The page may be gone, or the site refuses automated visits; Framewright does not work around that. Import pictures by hand with media_import")
                with contextlib.suppress(Error):
                    await page.wait_for_load_state("networkidle", timeout=6000)
                tall = await page.evaluate("async () => { const H = Math.min(document.documentElement.scrollHeight, 20000); for (let y = 0; y < H; y += innerHeight * .8) { scrollTo(0, y); await new Promise(r => setTimeout(r, 90)) } scrollTo(0, 0); return H }")  # pictures further down load when they are reached
                await page.wait_for_timeout(500)
                if name == "desktop":
                    facts = await page.evaluate(FACTS)
                await page.evaluate(UNCOVER)
                if hide:
                    await page.add_style_tag(content=",".join(hide) + "{display:none!important}")
                await page.wait_for_timeout(250)
                f = folder / f"{name}.png"
                await page.screenshot(path=str(f), caret="hide", animations="disabled")
                shots.append({"file": f, "what": f"{name} screen"})
                if name == "desktop":
                    high = min(tall, 6000)
                    f = folder / "whole-page.jpg"
                    await page.screenshot(path=str(f), full_page=True, clip={"x": 0, "y": 0, "width": w, "height": high}, type="jpeg", quality=92, caret="hide", animations="disabled")
                    shots.append({"file": f, "what": "whole page" + (f", first {high} of {tall} px" if tall > high else "")})
            finally:
                await br.close()
    return facts, shots, came


def _pictures(wanted: list[tuple[str, str, str]], folder: Path, robots: Robots, came: dict[str, tuple[str, bytes]], most: int, smallest: int = 400) -> tuple[list[dict[str, Any]], list[str]]:
    """Download pictures: wanted = [(url, what, alt)], best first. The same picture in two sizes counts once."""
    import numpy as np
    from PIL import Image

    got: list[dict[str, Any]] = []
    seen: list[Any] = []
    left: list[str] = []
    for url, what, alt in wanted:
        if sum(g["what"] == what for g in got) >= (1 if what == "logo" else most):
            continue
        if not url.startswith("http"):
            continue
        try:
            allowed = robots.allows(url)
        except (Private, UserError) as e:
            left.append(f"{url.split('?')[0]}: {'points into the local network; not asked for' if isinstance(e, Private) else e.message}")
            continue
        if not allowed:
            left.append(f"{url.split('?')[0]}: robots.txt does not allow it")
            continue
        if url in came:
            kind_of, body = came[url]
        else:  # a larger size than the page needed
            try:
                r = fetch(url, robots.home)
                r.raise_for_status()
            except httpx.HTTPStatusError as e:
                left.append(f"{url.split('?')[0]}: the server answered {e.response.status_code}")
                continue
            except httpx.HTTPError as e:
                left.append(f"{url.split('?')[0]}: {type(e).__name__}")
                continue
            except Private:
                left.append(f"{url.split('?')[0]}: leads into the local network; not asked for")
                continue
            kind_of, body = r.headers.get("content-type", ""), r.content
        svg = kind_of.startswith("image/svg") or body.lstrip()[:5] in (b"<svg ", b"<?xml")
        if svg:
            if what != "logo":
                continue
            f = folder / "logo.svg"
            f.write_bytes(body)
            got.append({"file": f, "what": what, "alt": alt, "url": url})
            continue
        try:
            im = Image.open(io.BytesIO(body))
            kind = ACCEPT.get(im.format or "")
            if not kind or (what != "logo" and min(im.size) < smallest):
                continue
            small = np.asarray(im.convert("L").resize((12, 12), Image.Resampling.BOX)).astype(float)
        except (OSError, Image.DecompressionBombError):
            continue
        if any(np.abs(small - q).mean() < 5 for q in seen):
            continue
        seen.append(small)
        f = folder / ("logo." + kind if what == "logo" else f"picture-{sum(g['what'] == 'picture' for g in got) + 1}.{kind}")
        f.write_bytes(body)
        got.append({"file": f, "what": what, "alt": alt, "url": url})
    return got, left


def collect(url: str, folder: Path, tell: Callable[[float, str], None], most: int = 8, hide: list[str] | None = None) -> dict[str, Any]:
    """Read a page. Returns {files: [{file, what, alt, url}], summary: {...}, left_out: [...]}."""
    if "://" not in url:
        url = "https://" + url
    robots = Robots(urlsplit(url).netloc)
    try:
        allowed = robots.allows(url)
    except Private:
        raise UserError(f"{robots.home} sends its robots.txt request into the local network", "The page was not opened") from None
    if not allowed:
        raise UserError(f"The robots.txt of {urlsplit(url).netloc} does not allow this page to be read automatically", "Ask the owner of the site for the pictures, or import files you have with media_import")
    facts, shots, came = alone(_visit(url, folder, hide or [], tell))
    if urlsplit(facts["url"]).netloc != robots.home:
        try:
            allowed = robots.allows(facts["url"])
        except Private:
            raise UserError(f"The page leads to {urlsplit(facts['url']).netloc}, which is inside the local network", "If that is the page you want, give its address directly") from None
        if not allowed:
            raise UserError(f"The page leads to {urlsplit(facts['url']).netloc}, whose robots.txt does not allow it")
    tell(0.65, "fetching the pictures")
    product = next(iter(_products(facts["data"])), {})
    want = [(urljoin(facts["url"], u), "picture", "") for u in _strings(product.get("image", []))]
    if facts["og"][0]:
        want.append((urljoin(facts["url"], facts["og"][0]), "picture", ""))
    pics = [p for p in facts["pics"] if p["url"] != facts["logo"] and min(p["w"], p["h"]) >= 200]
    pics.sort(key=lambda p: (not p["main"], -min(p["area"], 400000), p["y"]))
    want += [(p["url"], "picture", p["alt"]) for p in pics]
    if facts["logo"]:
        want.insert(0, (facts["logo"], "logo", ""))
    want = list(dict.fromkeys(want))
    files, left = _pictures(want, folder, robots, came, most)
    if not any(f["what"] == "picture" for f in files):  # small pictures are better than none; their size is in the answer
        files, left = _pictures(want, folder, robots, came, most, 200)
    amount, unit = facts["price_meta"]
    structured, meta = _price(product), f"{amount} {unit}".strip() if amount else ""
    price, source = next(((p, s) for p, s in ((structured, "structured data"), (meta, "meta tags"), (facts["price_text"], "text on the page, check it")) if p), ("", ""))
    brand = product.get("brand")
    button = facts["button"] and _hex(facts["button"]["color"])
    summary = {
        "url": facts["url"], "title": product.get("name") or facts["og"][1] or facts["h1"] or facts["title"], "headline": facts["h1"], "brand": (brand.get("name") if isinstance(brand, dict) else brand) or facts["site"], "language": facts["lang"],
        "price": price, "price_from": source, "description": re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", str(product.get("description") or facts["description"]))).strip()[:600],
        "headings": facts["headings"], "points": facts["points"], "text": [t[:400] for t in facts["words"]], "button": facts["button"] and facts["button"]["text"],
        "colours": {"page": colours((folder / "desktop.png").read_bytes()), "button": button, "theme": _hex(facts["theme"]) if facts["theme"] else None}, "fonts": list(dict.fromkeys(facts["fonts"])),
    }  # fmt: skip
    summary = {k: v for k, v in summary.items() if v}
    (folder / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1))
    return {"files": shots + files, "summary": summary, "left_out": left}
