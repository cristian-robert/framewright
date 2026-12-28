"""Store screenshots in one call: screens and captions in, finished pictures for every size and language out."""

from __future__ import annotations

import re
from collections import OrderedDict
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from ..core.errors import UserError
from ..core.model import Asset, Project
from ..core.places import PLACES, Place, find, picture_faults, place
from ..core.written import key
from ..media import shown as media
from . import draw as dr
from .designs import DESIGNS, Card, Sheet
from .files import APPLE, PLAY, Ledger, locale, save, slug, where
from .palette import Colors, choose

Say = Callable[[float, str], None]

BARE = {"steam_screenshot": "Steam allows no captions or marketing text on screenshots", "play_wear": "Google Play wants the bare interface of a watch", "app_store_watch": "a watch picture is the bare screen"}
ONE = {"play_feature", "og_image", "play_tv_banner", "facebook_post", "linkedin_post", "x_post", "x_header", "youtube_thumbnail", "product_hunt_thumbnail"}  # places that show one picture, not a series
GROUPS = {
    "app_store": ["app_store_iphone", "app_store_iphone_medium", "app_store_ipad"], "ios": ["app_store_iphone", "app_store_iphone_medium", "app_store_ipad"],
    "google_play": ["play_phone", "play_tablet_10", "play_feature"], "play": ["play_phone", "play_tablet_10", "play_feature"], "android": ["play_phone", "play_tablet_10", "play_feature"],
}  # fmt: skip
CLASSES = {"phone": "phone", "iphone": "phone", "ios": "phone", "android": "android", "tablet": "tablet", "ipad": "tablet", "android_tablet": "android_tablet", "desktop": "desktop", "laptop": "desktop", "web": "desktop", "mac": "desktop", "tv": "tv", "watch": "watch"}
OPTIONS = {
    "colors": "two brand colours, instead of the brand kit's or the screenshots'", "fonts": '{"heading": family, "body": family}', "app": "name of the app, shown on wide pictures and in the editorial design",
    "logo": "asset or file, beside the name", "background": "picture (asset or file) behind everything", "metal": "device colour: black, graphite, silver, white, gold, blue or #hex", "status_bar": "auto, add or keep", "clock": "time in an added status bar",
    "address": "address in the browser window of a desktop screenshot", "dark": "take the dark screenshots of the recorder", "format": "png (default) or jpg", "hero": 'the one picture for the feature graphic and link previews: number of a screen, or {"shot":..., "title":..., "line":...}',
    "replace": "write over files that are not from Framewright",
}  # fmt: skip


@dataclass
class Take:
    """One screenshot that may be used, and what is known about it."""

    asset: Asset
    lang: str = ""
    klass: str = ""  # phone, android, tablet, android_tablet, desktop, watch; given by the caller or read from its shape
    given: bool = False
    dark: bool = False
    web: bool = False


@dataclass
class Shown:
    """One screen of the set: its captions and every screenshot of it."""

    name: str
    title: dict[str, str]
    line: dict[str, str]
    takes: list[Take]
    scale: float = 1.0
    kind: str = ""


@dataclass
class Job:
    place: Place
    lang: str
    size: tuple[int, int]
    screens: list[Shown]
    takes: list[Take | None]
    files: list[Path] = field(default_factory=list)


def klass_of(w: int, h: int) -> str:
    """Which kind of device a screenshot comes from, judged by its shape."""
    r = max(w, h) / max(1, min(w, h))
    if max(w, h) <= 520 and r < 1.3:
        return "watch"
    if h >= w:
        return "phone" if r > 1.6 else "tablet"
    return "phone" if r > 1.9 else "tablet" if r < 1.5 else "desktop"


def _lang(v: Any) -> str:
    return str(v or "").replace("_", "-").lower()


def _is_lang(k: str) -> bool:
    return k not in CLASSES and find(k) is None and bool(re.fullmatch(r"[a-z]{2,3}(-[A-Za-z0-9]{2,8})*", k.replace("_", "-")))


def _take(a: Asset, lang: str = "", klass: str = "") -> Take:
    s = a.info.get("shot") or {}
    size, on = str(s.get("size") or "").lower().replace("-", "_"), str(s.get("on") or "")
    shape = klass_of(a.width, a.height)
    known = klass or CLASSES.get(size, "")
    if not known and (on == "android" or size.startswith(("play", "android", "pixel"))):
        known = "android_tablet" if "tablet" in size or shape == "tablet" else "android"
    if not known and size.startswith(("iphone", "ipad")):
        known = "phone" if size.startswith("iphone") else "tablet"
    return Take(a, lang or _lang(s.get("locale")), known or shape, bool(klass), bool(s.get("dark")), on == "web")


def _full(a: Asset) -> bool:
    """A still of what fits the screen, not of a whole long page or of one element."""
    s = a.info.get("shot") or {}
    return not s.get("whole") and not s.get("element")


def takes_of(doc: Project, v: Any, add: Callable[[Path], Asset], lang: str = "", klass: str = "") -> list[Take]:
    """Every screenshot a caller means: an asset, a file, the label of a still from the recorder, or a mapping by language and device."""
    if isinstance(v, dict):
        out: list[Take] = []
        for k, q in v.items():
            key = str(k).strip().lower()
            if key in CLASSES:
                out += takes_of(doc, q, add, lang, CLASSES[key])
            elif p := find(key):
                out += takes_of(doc, q, add, lang, p.device or klass)
            elif _is_lang(str(k)):
                out += takes_of(doc, q, add, _lang(k), klass)
            else:
                raise UserError(f"shot: {k!r} is neither a language nor a device", 'Example: {"en": "a_1", "ro": "a_2"} or {"phone": {"en": "a_1"}, "tablet": {"en": "a_7"}}')
        return out
    if isinstance(v, (list, tuple)):
        return [t for q in v for t in takes_of(doc, q, add, lang, klass)]
    name = str(v)
    same = [a for a in doc.assets.values() if a.kind == "image" and _full(a) and str((a.info.get("shot") or {}).get("label", "")).casefold() == name.casefold()]
    if same and name not in doc.assets:
        return [_take(a, lang, klass) for a in same]
    if name not in doc.assets and not any(a.name == name for a in doc.assets.values()):
        p = Path(name).expanduser()
        if p.is_file():
            return [_take(add(p), lang, klass)]
    a = doc.asset(name)
    if a.kind != "image":
        raise UserError(f"{a.id} ({a.name}) is {a.kind}, a screenshot is a picture", "For a frame of a video: op still, or record(what=\"web\") with shot steps")
    return [_take(a, lang, klass)]


def _words(v: Any, what: str) -> dict[str, str]:
    """A caption for all languages under "", or one for each."""
    if v is None or v == "":
        return {}
    if isinstance(v, str):
        return {"": v}
    if isinstance(v, dict) and all(isinstance(q, str) for q in v.values()):
        return {str(k).replace("_", "-"): q for k, q in v.items()}
    raise UserError(f'{what}: expected a text or {{"en": "...", "ro": "..."}}, got {v!r}')


def gather(doc: Project, screens: list[Any] | None, add: Callable[[Path], Asset]) -> list[Shown]:
    if not screens:
        labels: dict[str, list[Asset]] = {}
        for a in doc.assets.values():
            if a.kind == "image" and "shot" in a.tags and _full(a):
                labels.setdefault(str((a.info.get("shot") or {}).get("label") or a.name), []).append(a)
        if not labels:
            raise UserError("No screens given, and the project has no stills with the tag \"shot\"", 'screens=[{"shot": "<asset or file>", "title": {"en": "...", "ro": "..."}}], or take stills with record(what="web") and a step {"do":"shot","label":"plan"}')
        return [Shown(k, {}, {}, [_take(a) for a in v]) for k, v in labels.items()]
    out = []
    for i, q in enumerate(screens, 1):
        if isinstance(q, str):
            q = {"shot": q}
        if not isinstance(q, dict) or not q.get("shot"):
            raise UserError(f"screens[{i - 1}] needs a shot", '{"shot": "a_1", "title": {"en": "Plan your week", "ro": "..."}, "line": {...}}')
        if bad := set(q) - {"shot", "title", "line", "name", "scale", "device"}:
            raise UserError(f"screens[{i - 1}] has no field {', '.join(sorted(bad))}", "Fields: shot, title, line, name, scale (of the device), device (none, window, browser...)")
        takes = takes_of(doc, q["shot"], add)
        name = str(q.get("name") or (takes[0].asset.info.get("shot") or {}).get("label") or (q["shot"] if isinstance(q["shot"], str) and not re.fullmatch(r"a_\w+", q["shot"]) and "/" not in q["shot"] else ""))
        out.append(Shown(Path(name).stem if name.lower().endswith((".png", ".jpg", ".jpeg", ".webp")) else name, _words(q.get("title"), f"screens[{i - 1}].title"), _words(q.get("line"), f"screens[{i - 1}].line"), takes, float(q.get("scale") or 1), str(q.get("device") or "")))
    return out


def _once(langs: list[str]) -> list[str]:
    """Each language once, however it is written."""
    out: dict[str, str] = {}
    for q in langs:
        out.setdefault(q.lower(), q)
    return list(out.values())


def _languages(screens: list[Shown], given: list[str] | None) -> list[str]:
    if given:
        return _once([g.replace("_", "-") for g in given])
    named = _once([k for s in screens for m in (s.title, s.line) for k in m if k])
    spoken = dict.fromkeys(t.lang for s in screens for t in s.takes if t.lang)
    return named or [re.sub(r"-([a-z]{2})$", lambda m: "-" + m[1].upper(), q) for q in spoken] or ["en"]


def _said(m: dict[str, str], lang: str) -> str | None:
    """The caption in this language; None when it is missing."""
    if not m:
        return ""
    low = {k.lower(): v for k, v in m.items()}
    return low.get(lang.lower(), low.get(lang.split("-")[0].lower(), low.get("")))


FITS = {"phone": ("phone",), "android": ("android", "phone"), "tablet": ("tablet",), "android_tablet": ("android_tablet", "tablet"), "laptop": ("desktop",), "tv": ("tv", "desktop"), "watch": ("watch",), "": ("desktop", "phone", "android", "tablet", "android_tablet")}
CALLED = {"phone": "iPhone", "android": "phone", "tablet": "iPad", "android_tablet": "tablet", "laptop": "computer", "tv": "TV", "watch": "watch"}


def pick(s: Shown, p: Place, lang: str, dark: bool) -> tuple[Take | None, str]:
    """The screenshot for this place and language, and what is not ideal about it."""
    allowed = FITS["android"] + FITS["tablet"] if p.id == "play_feature" else FITS.get(p.device, FITS[""])
    if not p.device and p.size[1] > p.size[0]:  # an upright picture is best filled by an upright screen
        allowed = ("phone", "android", "tablet", "android_tablet", "desktop")
    fit = [t for t in s.takes if t.klass in allowed or p.device == "tv" and t.asset.width > t.asset.height]
    if not fit:
        return None, ""
    want = _lang(lang)

    def rank(t: Take) -> tuple[int, int, int, int]:
        said = 0 if t.lang == want else 1 if t.lang and t.lang.split("-")[0] == want.split("-")[0] else 2 if not t.lang else 3
        return said, allowed.index(t.klass) if t.klass in allowed else 9, int(t.dark != dark), -t.asset.width

    best = min(reversed(fit), key=rank)  # of several alike, the one taken last
    return best, f"the {lang} picture of {s.name or 'a screen'} shows the app in {best.lang}" if rank(best)[0] == 3 else ""


def _kind(t: Take, p: Place, s: Shown, address: str) -> dr.Kind:
    """The device drawn is the one of the place, never one the store would refuse."""
    if s.kind:
        if s.kind not in ("none", "phone", "android", "tablet", "android_tablet", "laptop", "browser", "window", "tv"):
            raise UserError(f"Unknown device {s.kind!r}", "none, phone, android, tablet, android_tablet, laptop, browser, window, tv")
        return s.kind  # type: ignore[return-value]
    if p.device in ("phone", "android", "tablet", "android_tablet", "laptop", "tv"):
        return p.device  # type: ignore[return-value]
    k = t.klass
    if k == "desktop":
        return "browser" if address else "window"
    if p.group == "Google Play" and k in ("phone", "tablet"):
        return "android" if k == "phone" else "android_tablet"
    return k if k in ("phone", "android", "tablet", "android_tablet") else "none"  # type: ignore[return-value]


def _places(sizes: list[str] | None) -> tuple[list[tuple[Place, tuple[int, int] | None]], bool]:
    """Places to make, with their own size where one was named, and whether the caller named them."""
    named = bool(sizes)
    out: list[tuple[Place, tuple[int, int] | None]] = []
    for q in sizes or ["app_store", "google_play"]:
        k = str(q).strip().lower().replace(" ", "_").replace("-", "_")
        if k in GROUPS:
            out += [(PLACES[g], None) for g in GROUPS[k]]
            continue
        m = re.fullmatch(r"(\d+)\s*[x×]\s*(\d+)", str(q).strip())
        if m:
            w, h = int(m[1]), int(m[2])
            from ..core.places import of_size

            hit = next((p for p in of_size(w, h) if p.id in GROUPS["app_store"] or p.group in ("App Store", "Google Play")), None) or Place(f"{w}x{h}", "Own size", f"{w}x{h}", "picture", ((w, h),))
            if not (200 <= w <= 8192 and 200 <= h <= 8192):
                raise UserError(f"{q} is out of range", "200 to 8192 px a side")
            out.append((hit, None if (w, h) == hit.size else (w, h)))
            continue
        p = place(str(q))
        if p.kind != "picture":
            raise UserError(f"{p.id} is a {p.kind}", "Store pictures need a place for pictures; catalog(kind=\"places\") lists them")
        if p.group == "Steam" and p.id not in BARE:
            raise UserError(f"{p.name} on Steam shows key art and the name of the game, not screenshots with captions", "Design it once in a photo project, then export_still(sizes=[\"steam_header\", \"steam_small\", ...]) lays it out in the others")
        out.append((p, None))
    return list({(p.id, s): (p, s) for p, s in out}.values()), named


def plan(doc: Project, screens: list[Shown], sizes: list[str] | None, languages: list[str] | None, dark: bool, hero: Any, add: Callable[[Path], Asset]) -> tuple[list[Job], list[str], list[str]]:
    """All sets to draw, what was left out, and what to know. Everything that is wrong with the request is said here, before the work."""
    langs = _languages(screens, languages)
    lost = [f"{s.name or i} ({what}: {', '.join(gone)})" for i, s in enumerate(screens, 1) for what, m in (("title", s.title), ("line", s.line)) if (gone := [q for q in langs if _said(m, q) is None])]
    if lost:
        raise UserError(f"Captions are missing: {'; '.join(lost[:8])}", 'Every language needs its own text: "title": {"en": "...", "ro": "..."}; languages=[...] limits the set')
    first = screens[0]
    if isinstance(hero, dict):
        first = gather(doc, [hero], add)[0]
        if gone := [q for q in langs if _said(first.title, q) is None]:
            raise UserError(f"options.hero has no title in {', '.join(gone)}")
    elif isinstance(hero, int):
        if not 1 <= hero <= len(screens):
            raise UserError(f"options.hero: there is no screen {hero}", f"1 to {len(screens)}")
        first = screens[hero - 1]
    wanted, named = _places(sizes)
    jobs, skipped, notes = [], [], []
    for p, own in wanted:
        use = [first] if p.id in ONE else screens
        if p.count and len(use) > p.count[1]:
            notes.append(f"{p.group} takes at most {p.count[1]} pictures for {p.name}: the first {p.count[1]} were made")
            use = use[: p.count[1]]
        elif p.count and len(use) < p.count[0]:
            notes.append(f"{p.group} asks for at least {p.count[0]} pictures for {p.name}: {len(use)} is too few, add screens")
        for lang in langs:
            got = [pick(s, p, lang, dark) for s in use]
            if any(t is None for t, _ in got):
                none = [s.name or str(i) for i, (s, (t, _)) in enumerate(zip(use, got), 1) if t is None]
                have = sorted({t.klass for s in use for t in s.takes})
                what = f"{p.id}: no screenshot of a {CALLED.get(p.device, 'fitting device')} for {', '.join(none)} (there are {', '.join(have)} pictures)"
                why = "Take them on that device, or name them: {\"shot\": {\"phone\": \"a_1\", \"tablet\": \"a_7\"}}. A store refuses pictures that show another device than the one they are for"
                if named and not (sizes and any(str(q).lower().replace(" ", "_") in GROUPS for q in sizes)):
                    raise UserError(what, why)
                skipped.append(what)
                break
            notes += [n for _, n in got if n]
            takes = [t for t, _ in got if t]
            size = own or p.size
            lying = sum(t.asset.width > t.asset.height for t in takes) * 2 > len(takes)
            if p.turns and not own and p.device and lying != (size[0] > size[1]):
                size = (size[1], size[0])
            jobs.append(Job(p, lang, size, use, list(takes)))
            store = APPLE if p.group == "App Store" else PLAY if p.group == "Google Play" else None
            if store and locale(lang, store) is None:
                raise UserError(f"{p.group} has no language {lang!r}", f"It takes {', '.join(store)}")
    if not jobs:
        raise UserError("Nothing can be made from these screenshots", "; ".join(skipped))
    return jobs, list(dict.fromkeys(skipped)), list(dict.fromkeys(notes))


def _lost(a: Asset, size: tuple[int, int]) -> float:
    """Share of a screenshot that is cut off when it fills this size."""
    k = max(size[0] / a.width, size[1] / a.height)
    return 1 - size[0] * size[1] / (a.width * a.height * k * k)


def _others_named(text: str, p: Place) -> str:
    """Stores refuse pictures that name another shop or its devices."""
    words = r"\b(android|google play|play store|huawei|samsung)\b" if p.group == "App Store" else r"\b(iphone|ipad|ios|app ?store)\b" if p.group == "Google Play" else ""
    m = re.search(words, text, re.IGNORECASE) if words else None
    return m.group(0) if m else ""


def _fonts(doc: Project, given: Any) -> tuple[str, str] | None:
    f = given or doc.brand.get("fonts")
    if not f:
        return None
    if isinstance(f, str):
        f = [f]
    if isinstance(f, (list, tuple)):
        f = {"heading": f[0], "body": f[-1]}
    f = {k: v.get("family") if isinstance(v, dict) else v for k, v in f.items()}
    head = next((f[q] for q in ("heading", "display", "title", "headline", "primary") if f.get(q)), None)
    body = next((f[q] for q in ("body", "text", "secondary") if f.get(q)), None)
    return (str(head or body), str(body or head)) if head or body else None


def load(a: media.Shown | Path) -> np.ndarray:
    """The picture as RGBA bytes; an SVG 1024 px large."""
    a = a if isinstance(a, media.Shown) else media.on_disk(None, a)
    return (np.clip(media.picture(a, 1024 if a.path.lower().endswith(".svg") else None), 0, 1) * 255 + 0.5).astype(np.uint8)


def make(doc: Project, folder: Path, screens: list[Any] | None, design: str, languages: list[str] | None, sizes: list[str] | None, options: dict[str, Any], add: Callable[[Path], Asset], say: Say, cancelled: Callable[[], bool]) -> dict[str, Any]:
    if design not in DESIGNS:
        raise UserError(f"Unknown design {design!r}", "; ".join(f"{d.id}: {d.desc}" for d in DESIGNS.values()))
    if bad := set(options) - set(OPTIONS):
        raise UserError(f"Unknown option {', '.join(sorted(bad))}", "; ".join(f"{k}: {v}" for k, v in OPTIONS.items()))
    ext = str(options.get("format") or "png").lower().replace("jpeg", "jpg")
    if ext not in ("png", "jpg"):
        raise UserError(f"format {ext!r} is not accepted by the stores", "png or jpg")
    if options.get("status_bar", "auto") not in ("auto", "add", "keep"):
        raise UserError(f"status_bar {options['status_bar']!r}", "auto, add or keep")
    shown = gather(doc, screens, add)
    if design != "plain" and not any(s.title for s in shown):
        titles = "without captions, because no title was given"
    else:
        titles = ""
    jobs, skipped, notes = plan(doc, shown, sizes, languages, bool(options.get("dark")), options.get("hero"), add)
    if design == "plain" and not sizes:  # a bare screenshot in a foreign shape would only be a cut-out of itself
        for j in list(jobs):
            cut = max((_lost(t.asset, j.size) for t in j.takes if t), default=0.0)
            if cut > 0.12:
                jobs.remove(j)
                skipped.append(f"{j.place.id}: {cut:.0%} of the bare screenshot would be cut off; take it at {j.size[0]}x{j.size[1]}, or use a design with a device")
        skipped = list(dict.fromkeys(skipped))
        if not jobs:
            raise UserError("None of the screenshots has the shape of a store picture", "; ".join(skipped))
    if design == "plain" and any(s.title for s in shown):
        notes.append("The design plain shows no captions; the titles are not used")
    if titles:
        notes.append(f"The pictures are {titles}: screens=[{{\"shot\": \"{shown[0].name}\", \"title\": {{\"en\": \"...\"}}}}, ...]")
    ledger = Ledger(folder)
    for j in jobs:
        one = j.place.id in ONE
        j.files = [folder / where(j.place, j.lang, None if one else n, s.name, ext, j.size) for n, s in enumerate(j.screens, 1)]
    _one_file_each(jobs, folder)
    sheet_file = folder / "contact-sheet.jpg"
    heavier = [f.with_suffix(".jpg") for j in jobs if j.place.max_mb for f in j.files]  # a PNG over the limit becomes one
    ledger.guard([sheet_file, *heavier, *(f for j in jobs for f in j.files)], bool(options.get("replace")))

    cache: OrderedDict[str, np.ndarray] = OrderedDict()

    def pixels(a: Asset) -> np.ndarray:
        if a.id not in cache:
            cache[a.id] = load(media.shown(doc, a))
        cache.move_to_end(a.id)
        while len(cache) > 24:  # a tablet screen takes 23 MB
            cache.popitem(last=False)
        return cache[a.id]

    def own(v: Any) -> Any:
        if not v:
            return None
        p = Path(str(v)).expanduser()
        return dr.picture(load(media.shown(doc, doc.asset(str(v))) if str(v) in doc.assets or any(a.name == str(v) for a in doc.assets.values()) or not p.is_file() else media.on_disk(doc, p)))

    sample = list({t.asset.id: t.asset for j in jobs for t in j.takes if t}.values())[:6]
    colors: Colors = choose(doc.brand.get("colors"), options.get("colors"), [pixels(a) for a in sample])
    fonts = _fonts(doc, options.get("fonts"))
    logo = own(options.get("logo") or doc.brand.get("logo"))
    backdrop = own(options.get("background"))
    app = str(options.get("app") or "")
    faults: list[dict[str, str]] = []
    devices: dict[str, list[str]] = {}
    long: list[str] = []
    rows: list[tuple[str, list[np.ndarray], bool]] = []
    sets: dict[str, dict[str, str]] = {}
    done = 0
    total = sum(len(j.files) for j in jobs)
    waiting: list[Any] = []
    pool = ThreadPoolExecutor(4)
    try:
        for j in jobs:
            if cancelled():
                raise UserError("Cancelled")
            say(done / total, f"{j.place.id} {j.lang}")
            cards = []
            for s, t in zip(j.screens, j.takes):
                assert t
                sc = dr.screen(pixels(t.asset), _kind(t, j.place, s, str(options.get("address") or "")), metal=str(options.get("metal") or "black"), status=str(options.get("status_bar") or "auto"), clock=str(options.get("clock") or "9:41"), address=str(options.get("address") or ""), web=t.web)
                title, line = _said(s.title, j.lang) or "", _said(s.line, j.lang) or ""
                if named := _others_named(f"{title} {line}", j.place):
                    notes.append(f"{j.place.group} refuses pictures that name other shops or devices: \"{named}\" in {j.lang}, {s.name or 'a caption'}")
                for n in sc.notes:
                    devices.setdefault(n, []).append(s.name or t.asset.name)
                cards.append(Card(title, line, sc, s.scale))
            use = "plain" if j.place.id in BARE else design
            if use != design:
                notes.append(f"{j.place.id}: made without device and caption, {BARE[j.place.id]}")
            sheet = Sheet(j.size[0], j.size[1], cards, colors, app, logo, fonts, backdrop)
            pics = DESIGNS[use].draw(sheet)
            for n in sheet.notes:
                (long if "characters are too many" in n else notes).append(f"{j.place.id} {j.lang}, {n}")
            for a, f in zip(pics, j.files):
                waiting.append((j, pool.submit(save, a, f, j.place.max_mb)))
            rows.append((f"{j.place.id}  {j.lang}  {j.size[0]}x{j.size[1]}", [_small(a) for a in pics], use == "flow"))
            sets.setdefault(f"{j.place.id} {j.size[0]}x{j.size[1]}", {})[j.lang] = f"{len(pics)} in {j.files[0].parent.relative_to(folder)}"
            for q in [w for w in waiting if w[1].done()] if len(waiting) < 12 else list(waiting):
                _finish(q, ledger, folder, faults)
                waiting.remove(q)
            done += len(pics)
        for q in list(waiting):
            _finish(q, ledger, folder, faults)
            waiting.remove(q)
        from .board import board

        board(rows, sheet_file)
        ledger.wrote(sheet_file, "contact sheet")
    finally:
        pool.shutdown(wait=True, cancel_futures=True)
        for j, saved in waiting:  # stopped or failed: what is on the disk already is ours all the same
            if not saved.cancelled() and saved.exception() is None:
                ledger.wrote(saved.result(), f"{j.place.id} {j.lang}")
        ledger.keep()
    made = sum((folder / rel).exists() for rel in ledger.new) - 1  # without the sheet
    gone, others = ledger.finish()
    notes += [f"{', '.join(dict.fromkeys(names))}: {n}" for n, names in devices.items()]
    if others:
        notes.append(f"{len(others)} other picture(s) lie in the same folders and an upload tool would send them too: {', '.join(others[:4])}")
    return {
        "folder": str(folder), "pictures": made, "design": design, "languages": list(dict.fromkeys(j.lang for j in jobs)), "colors": f"{', '.join(colors.names())} from {colors.source}", "sets": sets,
        **({"skipped": skipped} if skipped else {}), **({"refused_by_the_store": faults} if faults else {}), **({"captions_too_long": long[:20]} if long else {}), **({"notes": list(dict.fromkeys(notes))[:20]} if notes else {}), **({"removed_older_files": gone} if gone else {}), "contact_sheet": str(sheet_file),
    }  # fmt: skip


def _one_file_each(jobs: list[Job], folder: Path) -> None:
    """Two sets that would write the same files are one too many: the second would lie on the first."""
    seen: dict[str, Job] = {}
    for j in jobs:
        for f in j.files:
            o = seen.setdefault(key(f), j)
            if o is j:
                continue
            if o.lang != j.lang:
                raise UserError(f"{o.lang!r} and {j.lang!r} are the same language for {j.place.group}: both go into {f.parent.relative_to(folder)}", f"Name one of them, or give the other its country, for example en-GB; {j.place.group} knows {', '.join(q for q in (APPLE if j.place.group == 'App Store' else PLAY) if q.split('-')[0].lower() == j.lang.split('-')[0].lower())}")
            raise UserError(f"{o.place.id} {o.size[0]}x{o.size[1]} and {j.place.id} {j.size[0]}x{j.size[1]} would write the same files", "Make them in two calls with an output folder each")


def _small(a: np.ndarray, side: int = 900) -> np.ndarray:
    import cv2

    k = side / max(a.shape[:2])
    return a[..., :3] if k >= 1 else cv2.resize(a[..., :3], (max(1, round(a.shape[1] * k)), max(1, round(a.shape[0] * k))), interpolation=cv2.INTER_AREA)


def _finish(q: tuple[Job, Any], ledger: Ledger, folder: Path, faults: list[dict[str, str]]) -> None:
    """The file as it lies on the disk is what counts: it is opened again and compared with the rules of the place."""
    from PIL import Image

    j, wrote = q
    f: Path = wrote.result()
    ledger.wrote(f, f"{j.place.id} {j.lang}")
    with Image.open(f) as im:
        alpha = im.mode in ("RGBA", "LA", "PA") or "transparency" in im.info
        bad = picture_faults(j.place, *im.size, alpha=alpha, mb=f.stat().st_size / 1e6, ext=f.suffix)
    faults += [{"file": str(f.relative_to(folder)), "what": what, "fix": fix} for level, what, fix in bad if level == "error"]


__all__ = ["OPTIONS", "gather", "klass_of", "load", "locale", "make", "pick", "plan", "slug", "takes_of"]
