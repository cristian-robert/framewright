"""What the tool `record` does for each kind of recording: check the request, record in a job, keep the file with its log in the project."""

from __future__ import annotations

import contextvars
import datetime as dt
import hashlib
import re
import shutil
import time
import webbrowser
from collections.abc import Callable
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import numpy as np

from ..core.errors import UserError
from ..core.model import Asset, Cover, Project
from ..core.store import ProjectStore
from ..media.shown import alike, covers_for, picture, shown
from . import guide, log, prompter, secrets, setup
from .steps import parse, worded
from .web import AGAIN, SIZES, Look, drop, free_folder, private

SMOOTH = 50

OPTIONS: dict[str, dict[str, Any]] = {  # option: default
    "web": {"size": "phone", "seed": 1, "pace": "normal", "fps": 60.0, "dark": False, "locale": None, "timezone": None, "hide": [], "touch": None, "setup": None, "exact": False},
    "stills": {"on": None, "sizes": ["phone"], "locales": [None], "themes": ["light"], "words": {}, "timezone": None, "hide": [], "touch": None, "setup": None, "exact": False, "replace": True, "devices": [None], "app": None, "settle": 2.5, "secrets": [], "env": {}, "clean_status_bar": True, "timeout": 600.0},
    "ios": {"device": None, "secrets": [], "env": {}, "still": 1.2, "clean_status_bar": True, "fps": 60.0, "timeout": 600.0},
    "android": {"device": None, "secrets": [], "env": {}, "still": 1.2, "clean_status_bar": True, "fps": 60.0, "timeout": 600.0},
    "screen": {"display": 1, "region": None, "microphone": None, "show_pointer": False, "fps": 60.0, "camera": None},
    "camera": {"camera": None, "microphone": True, "fps": 30.0, "size": "1920x1080"},
    "microphone": {"microphone": None},
    "teleprompter": {},
    "product_page": {"pictures": 8, "hide": []},
    "guide": {"language": "en", "title": None, "texts": {}, "color": None, "end": None, "path": None},
}
ONLY_WEB, ONLY_PHONE = {"sizes", "timezone", "hide", "touch", "setup", "exact"}, {"devices", "app", "settle", "secrets", "env", "clean_status_bar", "timeout"}
READING = {"wpm": 140, "language": "en", "mirror": False, "countdown": 5, "open": True}  # together with script


def frames(eng: Any, st: ProjectStore, asset: Asset, times: list[float], width: int) -> list[np.ndarray]:
    """Pictures of one recording, through the same renderer as everything else and with its covers."""
    a = shown(st.doc, asset)
    d = Project.model_validate({"id": "_record", "name": "r", "active": "s", "assets": {a.id: a}, "sequences": {"s": {"id": "s", "width": a.width // 2 * 2, "height": a.height // 2 * 2, "fps": a.fps or 60, "tracks": [{"id": "v1", "clips": [{"id": f"rec{a.id}", "kind": "video", "asset": a.id, "duration": a.duration}]}]}}})
    return eng.frames(d, "s", times, min(width, a.width))


def start(eng: Any, st: ProjectStore, what: str, steps: Any, asset: str | None, url: str | None, seconds: float | None, script: str | None, name: str | None, options: dict[str, Any]) -> Any:
    """Check the request and start the job; what is wrong with it is said before anything runs."""
    how: dict[str, Any] = {}
    if what == "again":
        if not asset:
            raise UserError("Which recording?", "Give asset=<the recording to make again>")
        old = st.doc.asset(asset)
        got = log.recipe(st.folder, old.id)
        if not got or got["what"] not in ("web", "ios", "android", "stills"):
            raise UserError(f"{old.id} was not made from steps", "Only web, ios and android recordings and stills can be made again")
        what, steps, name = got["what"], steps or got["steps"], name or got["name"]
        options, how = {**got["options"], **options}, {} if what == "stills" else {"take_of": old.id}
    extra = READING if script or what == "teleprompter" else {}
    known = {**OPTIONS[what], **extra}
    if bad := set(options) - set(known):
        raise UserError(f"{what} has no option {', '.join(sorted(bad))}", f"Options: {', '.join(known) or 'none'}")
    o = {**known, **options}
    job = {"web": _web, "stills": _stills, "ios": _phone, "android": _phone, "screen": _mac, "camera": _mac, "microphone": _mac, "teleprompter": _reading, "product_page": _page, "guide": _guide}[what](eng, st, what, o, steps=steps, asset=asset, url=url, seconds=seconds, script=script, name=name, how=how)
    ctx = contextvars.copy_context()  # the private values that came with this call
    return eng.submit("record", f"record {what} {name or ''}".strip(), lambda j: ctx.run(job, j), st.doc.id)


Job = Callable[[Any], dict[str, Any]]


def _tell(eng: Any, j: Any) -> Callable[[float, str], None]:
    from ..ai.registry import Cancelled

    def tell(f: float, m: str) -> None:
        if j.cancel.is_set():
            raise Cancelled
        eng.update(j, f, m)

    return tell


def _checked(film: log.Film) -> log.Film:
    if not film.cleaned:
        raise RuntimeError("A recorder handed out a film without log.leave: private values could be in it")
    return film


def _keep(eng: Any, st: ProjectStore, film: log.Film, path: Path, what: str, how: dict[str, Any] | None, tags: list[str]) -> dict[str, Any]:
    """Add the file to the project with its log; the answer lists what is really there."""
    from ..media.probe import probe

    _checked(film)
    a = probe(path)
    a.name, a.tags = f"{path.parent.name}{path.suffix}", ["recording", *tags]
    labels = [str(c.get("label") or "?") for c in film.log.get("clicks", [])]
    a.note = f"{what} recording of {dt.datetime.now():%Y-%m-%d %H:%M}" + (f", taps: {', '.join(labels[:20])}" if labels else "")
    if film.log:  # beside the video too, for use outside the project
        import json

        path.with_name("log.json").write_text(json.dumps(film.log, ensure_ascii=False, indent=1))
    if (before := st.doc.assets.get((how or {}).get("take_of") or "")) and (covers_for(st.doc, before) or before.private):
        a.take_of = before.id  # not shown until it was searched as well, see media/shown.py
    with st.edit(f"record {a.name}") as doc:
        doc.assets[a.id] = a
        track = log.save(st.folder, doc, a, film.log, how, film.pointer) if film.log else None
    eng.emit(type="project", project=st.doc.id, rev=st.rev)
    out: dict[str, Any] = {"asset": a.id, "name": a.name, "file": a.path, "duration": round(a.duration, 2)}
    if a.kind == "video":
        out.update({"size": f"{a.width}x{a.height}", "fps": a.fps})
    if film.log:
        out["taps"] = [{k: c[k] for k in ("t", "label", "x", "y") if k in c} for c in film.log["clicks"]]
        out["other_steps"] = [f"{x['t']:.2f}-{x['end']:.2f} {x['do']} {x['label']}".strip() for x in film.log["actions"] if x["do"] != "tap"][:40]
    if a.take_of:  # another take of something that has covers
        from ..core.private import quiet
        from ..ops.private import settings

        out.update({k: quiet(out[k], settings(st.doc, before)) for k in ("taps", "other_steps") if k in out})
    if track:
        out["pointer_track"] = track
    if film.smooth:
        out["pictures_per_second_while_scrolling"] = film.smooth
        if min(film.smooth) < SMOOTH:
            film.notes.append(f"A scroll shows only {min(film.smooth):.0f} different pictures a second instead of {SMOOTH} or more, so it may look jerky: the Mac was too busy. {AGAIN}")
    if film.notes:
        out["notes"] = film.notes
    return out


def _compare(st: ProjectStore, how: dict[str, Any], out: dict[str, Any]) -> dict[str, Any]:
    """What is different in a new take, and how to put it on the timeline."""
    old_id = how["take_of"]
    a, b = log.load(st.folder, old_id), log.load(st.folder, out["asset"])
    if a and b:
        both, missing = log.matches(a, b)
        out["same_steps"] = len(both)
        if missing:
            from ..core.private import quiet
            from ..ops.private import settings

            out["steps_missing_now"] = quiet(missing, settings(st.doc, st.doc.asset(old_id)))
    out["next"] = f'edit with {{"op":"new_take","asset":"{out["asset"]}"}} puts it in place of {old_id}; every step stays at its moment'
    return out


def _web(eng: Any, st: ProjectStore, what: str, o: dict[str, Any], steps: Any, url: str | None, name: str | None, how: dict[str, Any], **_: Any) -> Job:
    from . import web

    raw = steps if steps is not None else ([{"do": "open", "url": url}] if url else None)
    if raw is None:
        raise UserError("steps is missing", 'For example [{"do":"open","url":"https://example.com"},{"do":"tap","on":"More"},{"do":"scroll","to":"Pricing"}]')
    if url and isinstance(raw, list) and raw and raw[0].get("do") not in ("open", "goto") and "open" not in raw[0]:
        raw = [{"do": "open", "url": url}, *raw]
    todo = parse(raw)
    look = Look(**{**o, "setup": setup.parse(o["setup"])})
    look.screen()
    if look.setup.each_frame and not look.exact:
        raise UserError("setup.each_frame needs options.exact=true", "Only then does the page move picture by picture")
    if o["pace"] not in ("calm", "normal", "quick"):
        raise UserError(f"Unknown pace {o['pace']!r}", "calm, normal or quick")
    if not 10 <= look.fps <= 60:
        raise UserError("fps goes from 10 to 60")
    private(todo, look)
    title = name or f"web {o['size'] if o['size'] in SIZES else 'page'}"
    keep = {"what": what, "name": title, "steps": [s.model_dump(exclude_defaults=True, exclude_none=True) for s in todo], "options": o, **how}

    def go(j: Any) -> dict[str, Any]:
        folder = free_folder(st.folder / "recordings", title)
        try:
            film = web.record(todo, look, folder / "video.mp4", _tell(eng, j), j.cancel.is_set)
        finally:
            drop(folder)
        out = _keep(eng, st, film, folder / "video.mp4", what, keep, ["web", o["size"]])
        if film.shots:
            variant = {"on": "web", "locale": o["locale"], "size": o["size"], "dark": o["dark"]}
            about: list[str] = []
            out["shots"] = _import(eng, st, [(variant, q, _write(folder / "shots", q, variant, True)) for q in film.shots], title, True, None, look.screen()[3], about)
            out |= {"private": about} if about else {}
        if how:
            return _compare(st, how, out)
        out["next"] = "screen_polish on the clip zooms to the taps and marks them; look at the film with media_view first"
        return out

    return go


def _write(folder: Path, shot: log.Shot, variant: dict[str, Any], alone: bool) -> Path:
    """The picture as a file; its bytes are not kept in memory."""
    folder.mkdir(parents=True, exist_ok=True)
    base = re.sub(r"[^\w.-]+", "-", log.shot_name(shot.label, variant, alone)).strip("-.")[:90] or "shot"
    f, n = folder / f"{base}.png", 1
    while f.exists():
        n += 1
        f = folder / f"{base}-{n}.png"
    f.write_bytes(shot.png)
    shot.png = b""
    return f


def _import(eng: Any, st: ProjectStore, made: list[tuple[dict[str, Any], log.Shot, Path]], title: str, replace: bool, how: dict[str, Any] | None, touch: bool, notes: list[str] | None = None) -> list[str]:
    """Stills as assets. A shot that is made again keeps its asset, so everything that shows it shows the new picture."""
    from ..media.probe import probe

    alone, lines = len({tuple(v.items()) for v, _, _ in made}) == 1, []
    notes = notes if notes is not None else []
    with st.edit(f"shots {title}") as doc:
        for variant, shot, f in made:
            a = probe(f)
            before = next((q for q in log.shots(doc, shot.label, **variant) if q.info["shot"].get("set") == title), None)
            old = before if replace else None
            if before:
                notes += _under_covers(doc, before, a, st)
            if old:
                a.id = old.id
                for q in doc.assets.values():  # copies of the old picture are not copies of the new one
                    if q.derived_from == old.id:
                        q.covers, q.same_view = covers_for(doc, q), False
            a.name, a.note = log.shot_name(shot.label, variant, alone), f"still of a real {'page' if variant['on'] == 'web' else 'app'}, {dt.datetime.now():%Y-%m-%d %H:%M}"
            doc.assets[a.id] = a
            log.save_shot(st.folder, a, shot.label, variant, shot.boxes, how, set=title, scale=round(shot.scale, 4), element=shot.element, whole=shot.whole, touch=touch)
            lines.append(f"{a.id} {a.name} {a.width}x{a.height}, {len(shot.boxes)} boxes{', new picture in the same asset' if old else ''}")
    eng.emit(type="project", project=st.doc.id, rev=st.rev)
    return lines


def _under_covers(doc: Project, old: Asset, new: Asset, st: ProjectStore) -> list[str]:
    """A picture that is taken again is searched again when places of the old one are covered: they may be somewhere else now. Returns what to tell."""
    from ..ops.private import join, not_there, outdated, search

    before = covers_for(doc, old)
    was = next((q.private for q in alike(doc, old) if q.private), {})
    if not before and not was:
        return []
    said: list[str] = []
    hand = [c.model_copy(deep=True) for c in before if c.what == "place"]
    try:
        found, private, unsure = search(doc, old, new)
    except Exception as e:  # nothing is known about the new picture, so nothing of it is shown
        new.covers, new.private = [Cover(what="place", style="bar", color="#808080", paths=[[[0.0, 0.0, 0.0, 1.0, 1.0]]])], {}
        return [f"{old.name} had covered private places, and the new picture could not be searched ({str(e).splitlines()[0][:160]}): it is covered whole. media_tool hide_private on it, then op cover with remove opens the rest"]
    new.covers, _, _ = join(hand, found)
    new.private = private
    if lost := not_there(before, new.covers):
        said.append(f"{old.name}: covered before and not found in the new picture: {', '.join(lost[:12])}. Look whether it still shows them somewhere")
    if hand:
        said.append(f"{old.name}: {len(hand)} place(s) covered by hand kept their position in the picture. Look whether that is still right")
    if unsure:
        said.append(f"{old.name}: {len(unsure)} uncertain place(s) in the new picture: media_tool hide_private on it shows them")
    for f in outdated(doc, old):
        f.unlink(missing_ok=True)
    return [*said, f"{old.name}: its private places were searched again, {len(new.covers)} are covered"]


def _list(o: dict[str, Any], key: str) -> list[Any]:
    v = o[key] if isinstance(o[key], list) else [o[key]]
    if not v:
        raise UserError(f"options.{key} is empty")
    return list(dict.fromkeys(v))


def _same(a: dict[str, Any], b: dict[str, Any]) -> list[str]:
    """Why two variants that should differ give the same picture."""
    if a["size"] != b["size"]:
        return []
    if a["dark"] != b["dark"] and a["locale"] == b["locale"]:
        return ["Light and dark look the same: this page does not follow the system setting. Switch it yourself, with a step or with the value it stores (setup.local_storage)"]
    if a["locale"] != b["locale"] and a["dark"] == b["dark"]:
        return [f"{a['locale']} and {b['locale']} look the same: this page does not choose its language by the browser. Put it into the address or a step, for example \"{{{{lang}}}}\""]
    return []


def _stills(eng: Any, st: ProjectStore, what: str, o: dict[str, Any], steps: Any, url: str | None, name: str | None, **_: Any) -> Job:
    """Every shot of a list of steps in every language, size and theme."""
    from . import stills

    on = o["on"] or ("ios" if isinstance(steps, str) and steps.endswith((".yaml", ".yml")) else "web")
    if on not in ("web", "ios", "android"):
        raise UserError(f"No stills of {on!r}", "options.on is web, ios or android")
    if odd := [k for k in (ONLY_PHONE if on == "web" else ONLY_WEB) if o[k] != OPTIONS["stills"][k]]:
        raise UserError(f"options.{', '.join(sorted(odd))} is not for {on}", "web has sizes; ios and android have devices, by name")
    if on != "web":
        return _phone_stills(eng, st, on, {**o, "on": on}, steps, name)
    raw = steps if steps is not None else ([{"do": "open", "url": url}] if url else None)
    if raw is None:
        raise UserError("Nothing says what to take a picture of", 'For example url="https://example.com", or steps [{"do":"open","url":"..."},{"do":"shot","label":"home"}]')
    if isinstance(raw, str):
        raw = [s.model_dump(exclude_defaults=True, exclude_none=True) for s in parse(raw)]
    if url and raw and isinstance(raw[0], dict) and raw[0].get("do") not in ("open", "goto") and "open" not in raw[0]:
        raw = [{"do": "open", "url": url}, *raw]
    if not any(isinstance(q, dict) and (q.get("do") in ("shot", "screenshot", "still", "photo") or "shot" in q) for q in raw):
        raw = [*raw, {"do": "shot", "label": "page"}]
    themes, locales, sizes = _list(o, "themes"), _list(o, "locales"), _list(o, "sizes")
    if bad := set(themes) - {"light", "dark"}:
        raise UserError(f"No theme {', '.join(map(str, bad))}", "light, dark")
    jobs, variants = [], []
    base = setup.load(o["setup"])
    for locale in locales:
        lang = str(locale or "en").split("-")[0]
        said = o["words"].get(locale) or o["words"].get(lang) or {}
        for size in sizes:
            for theme in themes:
                variant = {"on": "web", "locale": locale, "size": size, "dark": theme == "dark"}
                words = {"locale": locale or "en", "lang": lang, "size": size, "theme": theme, **said}
                todo = parse(worded(raw, words))
                look = Look(size=size, dark=theme == "dark", locale=locale, timezone=o["timezone"], hide=o["hide"], touch=o["touch"], calm=True, exact=o["exact"], setup=setup.parse(worded(base[0], words, code=False), base[1]))
                look.screen()
                private(todo, look)
                variants.append(variant)
                jobs.append((" ".join(str(q) for q in (locale, size, theme if len(themes) > 1 else None) if q) if len(locales) * len(sizes) * len(themes) > 1 else "", todo, look))
    first = str(jobs[0][1][0].url)
    title = name or f"stills {urlsplit(first).netloc or Path(urlsplit(first).path).stem}"
    keep = {"what": what, "name": title, "steps": raw, "options": o}
    want = sum(s.do == "shot" for s in jobs[0][1])

    return _take_stills(eng, st, title, variants, want, o, keep, jobs[0][2].screen()[3], lambda folder, tell, cancelled, kept: stills.take(jobs, folder, tell, cancelled, kept))


def _phone_stills(eng: Any, st: ProjectStore, on: str, o: dict[str, Any], steps: Any, name: str | None) -> Job:
    """Every takeScreenshot of a flow, or the screen as it is, on every device and in every language and theme."""
    from . import ios, phones

    if steps is not None and not (isinstance(steps, str) and Path(steps).expanduser().is_file()):
        raise UserError(f"For {on}, steps is the path of a Maestro flow (.yaml) with takeScreenshot in it", "Without steps, the screen is taken as it is now, or of options.app after it has started")
    flow = Path(steps).expanduser().resolve() if steps else None
    ios.for_flow([*o["secrets"], *o["env"]])
    secrets.read(o["secrets"])
    themes, locales = o["themes"] if isinstance(o["themes"], list) else [o["themes"]], _list(o, "locales")
    if bad := set(themes) - {"light", "dark"}:
        raise UserError(f"No theme {', '.join(map(str, bad))}", "light, dark")
    if not flow and not o["app"] and locales != [None]:
        raise UserError("Nothing says which app should speak the other language", "Give options.app, or a flow that reads ${MAESTRO_LANG}")
    themes = themes if o["themes"] != OPTIONS["stills"]["themes"] else [None]  # unasked, the device stays as it is
    jobs, variants = [], []
    for who in phones.names(on, _list(o, "devices")):
        for locale in locales:
            said = o["words"].get(locale) or o["words"].get(str(locale or "en").split("-")[0]) or {}
            env = {**o["env"], **phones.flow_words(locale, said)}
            ios.for_flow(env)
            for theme in themes:
                variants.append({"on": on, "locale": locale, "size": who[1], "dark": theme == "dark"})
                jobs.append((" ".join(q for q in (who[1], locale, theme) if q), who, locale, None if theme is None else theme == "dark", env))
    title = name or f"stills {on} {flow.stem if flow else o['app'] or ''}".strip()
    keep = {"what": "stills", "name": title, "steps": str(flow) if flow else None, "options": o}
    want = len(re.findall(r"^\s*-\s*takeScreenshot\b", flow.read_text(), re.MULTILINE)) if flow else 1
    return _take_stills(eng, st, title, variants, want, o, keep, True, lambda folder, tell, cancelled, kept: phones.take(on, jobs, flow, "screen", o["app"], o["settle"], o["secrets"], o["clean_status_bar"], o["timeout"], folder, tell, cancelled, kept))


def _take_stills(eng: Any, st: ProjectStore, title: str, variants: list[dict[str, Any]], want: int, o: dict[str, Any], keep: dict[str, Any], touch: bool, take: Callable[..., None]) -> Job:
    """want: pictures in each variant."""

    def go(j: Any) -> dict[str, Any]:
        folder = free_folder(st.folder / "stills", title)
        made: list[tuple[dict[str, Any], log.Shot, Path]] = []
        notes: list[str] = []
        failed: list[str] = []
        seen: dict[int, dict[str, bytes]] = {}  # what every variant looks like

        def kept(i: int, film: log.Film) -> None:
            shots, said = _checked(film).shots, film.notes
            failed.extend([film.failed] if film.failed else [])
            seen[i] = {s.label: hashlib.sha1(s.png).digest() for s in shots}
            said = [*said, *(n for k in seen if k != i and seen[k] == seen[i] and shots for n in _same(variants[k], variants[i]))]
            made.extend((variants[i], s, _write(folder, s, variants[i], len(variants) == 1)) for s in shots)
            notes.extend(n for n in said if n not in notes)

        try:
            take(folder, _tell(eng, j), j.cancel.is_set, kept)
        except BaseException:
            shutil.rmtree(folder, ignore_errors=True)
            raise
        if not made:
            drop(folder)
            raise UserError(f"No picture was taken: {failed[0]}" if failed else "No picture was taken: every shot was skipped")
        about: list[str] = []
        out: dict[str, Any] = {"shots": _import(eng, st, made, title, o["replace"], keep, touch, about), "folder": str(folder)}
        if about:
            out["private"] = about
        if len(made) < want * len(variants):
            out["missing"] = f"{want * len(variants) - len(made)} of {want * len(variants)} pictures"
        if failed:
            out["failed"] = failed
        if notes:
            first = [n for n in notes if log.pressing(n)]
            out["notes"] = [*first, *(n for n in notes if n not in first)][: max(12, len(first))]
        return out

    return go


def _phone(eng: Any, st: ProjectStore, what: str, o: dict[str, Any], steps: Any, seconds: float | None, name: str | None, how: dict[str, Any], **_: Any) -> Job:
    from . import android, ios

    if steps is not None and not isinstance(steps, str):
        raise UserError(f"For {what}, steps is the path of a Maestro flow (.yaml)", 'Give every command a label; a label that starts with "off:" is carried out but not filmed. Or record without a flow: seconds=20')
    if not steps and not seconds:
        raise UserError("Nothing says how long to record", "Give steps=<path of a Maestro flow .yaml> or seconds=20")
    ios.for_flow([*o["secrets"], *o["env"]])
    secrets.read(o["secrets"])
    device = (ios.pick if what == "ios" else android.pick)(o["device"])[1]
    title = name or f"{what} {Path(steps).stem if steps else device}"
    keep = {"what": what, "name": title, "steps": str(Path(steps).expanduser().resolve()), "options": o, **how} if steps else None

    def go(j: Any) -> dict[str, Any]:
        folder = free_folder(st.folder / "recordings", title)
        try:
            film = (ios if what == "ios" else android).record(folder / "video.mp4", _tell(eng, j), j.cancel.is_set, o["device"], steps, seconds, o["secrets"], o["env"], o["still"], o["clean_status_bar"], o["fps"], o["timeout"])
        finally:
            drop(folder)
        out = _keep(eng, st, film, folder / "video.mp4", what, keep, [what, device])
        if film.shots:
            variant = {"on": what, "locale": None, "size": device, "dark": False}
            about: list[str] = []
            out["shots"] = _import(eng, st, [(variant, q, _write(folder / "shots", q, variant, True)) for q in film.shots], title, True, None, True, about)
            out |= {"private": about} if about else {}
        return _compare(st, how, out) if how else out

    return go


def _reading(eng: Any, st: ProjectStore, what: str, o: dict[str, Any], script: str | None, seconds: float | None, **_: Any) -> Job:
    if not script:
        raise UserError("script is missing", "script is the text to read aloud")
    page = prompter.write(st.folder / "teleprompter.html", script, o["wpm"], o["language"], 0, 0, o["mirror"])
    del seconds, what

    def go(j: Any) -> dict[str, Any]:
        _tell(eng, j)(0.5, "opening the page")
        if o["open"]:
            webbrowser.open(page.as_uri())
        return {"page": str(page), "takes": f"{prompter.seconds(script, o['wpm'])} s at {o['wpm']} words a minute", "keys": prompter.HINT["en"]}

    return go


def _mac(eng: Any, st: ProjectStore, what: str, o: dict[str, Any], seconds: float | None, script: str | None, name: str | None, **_: Any) -> Job:
    from . import mac

    if script and not seconds:
        seconds = prompter.seconds(script, o["wpm"])
    if not seconds or not 0.5 <= seconds <= 3600:
        raise UserError("How long should it record?", "Give seconds, from 0.5 to 3600. With script, the time it takes to read is used")
    length = float(seconds)

    def go(j: Any) -> dict[str, Any]:
        tell = _tell(eng, j)
        for q in (what, *(["camera"] if what == "screen" and o["camera"] else [])):
            mac.allow(q, tell)  # before the person gets ready
        folder = free_folder(st.folder / "recordings", name or what)
        out = folder / ("sound.wav" if what == "microphone" else "video.mp4")
        try:
            if script:
                begins = time.time() + o["countdown"]
                page = prompter.write(st.folder / "teleprompter.html", script, o["wpm"], o["language"], length, round(begins * 1000), o["mirror"])
                if o["open"]:
                    webbrowser.open(page.as_uri())
                while (left := begins - 0.5 - time.time()) > 0:
                    tell(0.0, f"starts in {left:.0f} s")
                    time.sleep(min(0.25, left))
            if what == "screen" and o["camera"]:
                beside = folder / "camera.mp4"
                both = mac.record_both(out, beside, length, tell, j.cancel.is_set, o["display"], o["region"], True if o["microphone"] is None else o["microphone"], o["fps"], o["show_pointer"], o["camera"])
                film, person = (log.leave({}, lambda f=f: f) for f in both)  # nothing private was given to it
                return _pair(eng, st, (film, out), (person, beside))
            if what == "screen":
                film = mac.record_screen(out, length, tell, j.cancel.is_set, o["display"], o["region"], o["microphone"], o["fps"], o["show_pointer"])
            elif what == "camera":
                film = mac.record_camera(out, length, tell, j.cancel.is_set, o["camera"], o["microphone"], o["fps"], o["size"])
            else:
                film = mac.record_voice(out, length, tell, j.cancel.is_set, o["microphone"])
        finally:
            drop(folder)
        return _keep(eng, st, log.leave({}, lambda: film), out, what, None, [what])

    return go


def _pair(eng: Any, st: ProjectStore, screen: tuple[log.Film, Path], camera: tuple[log.Film, Path]) -> dict[str, Any]:
    """Two recordings that began at the same moment; each knows the other."""
    a = _keep(eng, st, *screen, "screen", None, ["screen"])
    b = _keep(eng, st, *camera, "camera", None, ["camera"])
    with st.edit("camera beside the screen") as doc:
        one, two = doc.assets[a["asset"]], doc.assets[b["asset"]]
        two.name = f"{Path(one.name).stem} camera{Path(two.name).suffix}"
        one.info, two.info = {**one.info, "beside": two.id}, {**two.info, "beside": one.id}
    eng.emit(type="project", project=st.doc.id, rev=st.rev)
    return {**a, "camera": {**b, "name": two.name}, "next": f'edit with {{"op":"facecam","screen":"{a["asset"]}"}} puts both on the timeline, the camera in a corner; the sound is in the camera file'}


def _page(eng: Any, st: ProjectStore, what: str, o: dict[str, Any], url: str | None, name: str | None, **_: Any) -> Job:
    if not url:
        raise UserError("url is missing", "url is the address of the product page")

    def go(j: Any) -> dict[str, Any]:
        from ..media.probe import probe
        from . import page

        folder = free_folder(st.folder / "media", name or urlsplit(url if "://" in url else f"https://{url}").netloc or "page")
        try:
            got = page.collect(url, folder, _tell(eng, j), o["pictures"], o["hide"])
        except BaseException:
            shutil.rmtree(folder, ignore_errors=True)
            raise
        made = []
        with st.edit(f"material from {urlsplit(got['summary']['url']).netloc}") as doc:
            for f in got["files"]:
                a = probe(f["file"])
                kind = f["what"] if f["what"] in ("logo", "picture") else "screenshot"
                a.name, a.tags, a.note, a.source_url = f"{folder.name} {f['file'].name}", ["product_page", kind], f.get("alt") or f["what"], f.get("url") or got["summary"]["url"]
                doc.assets[a.id] = a
                made.append(f"{a.id} {f['what']} {a.width}x{a.height}" + (f" \"{f['alt']}\"" if f.get("alt") else ""))
        eng.emit(type="project", project=st.doc.id, rev=st.rev)
        return {"assets": made, "summary": got["summary"], **({"left_out": got["left_out"]} if got["left_out"] else {}), "folder": str(folder), "note": "Use pictures and texts only if you have the right to"}

    del what
    return go


def _guide(eng: Any, st: ProjectStore, what: str, o: dict[str, Any], asset: str | None, name: str | None, **_: Any) -> Job:
    if not asset:
        raise UserError("Which recording?", "Give asset=<a recording with a log>")
    a = st.doc.asset(asset)
    had = log.load(st.folder, a.id)
    if not had:
        raise UserError(f"{a.id} has no recording log", "Make the recording with this tool (what=\"web\", \"ios\" or \"screen\")")
    from ..core.private import in_line, quiet
    from ..ops.private import settings

    if hide := settings(st.doc, a) or a.private:  # what is covered in the pictures is not written out beside them
        had = {**had, "actions": [{k: v for k, v in q.items() if k != "text" or not in_line(str(v), str(q.get("label") or "").lower())[0]} for q in had.get("actions", [])]}
        had = {**had, **{k: quiet(had.get(k, []), hide) for k in ("actions", "clicks")}}
    title = o["title"] or name or Path(a.name).stem
    folder = Path(o["path"]).expanduser() if o["path"] else st.folder / "exports" / f"guide-{Path(a.name).stem}"
    if folder.suffix:
        raise UserError("path is a folder: the guide is several files")
    guide.free(folder)
    brand = next((c for c in st.doc.brand.get("colors", []) if isinstance(c, str) and len(c) == 7), None)
    del what

    def go(j: Any) -> dict[str, Any]:
        _tell(eng, j)(0.2, "taking the pictures")
        return guide.build(had, a.duration, lambda ts, w: frames(eng, st, a, ts, w), folder, title, o["language"], o["texts"], o["color"] or brand or "#FF3B30", o["end"])

    return go


def pictures(eng: Any, st: ProjectStore, r: dict[str, Any]) -> list[tuple[bytes, str]]:
    """A look at the result: the moment before every tap with its place marked, or the pages of a guide."""
    from PIL import Image

    from ..core.timecode import fmt
    from ..server import visual as vis
    from ..server.engine import jpeg

    if "steps" in r and "page" in r:
        fs = sorted((Path(r["folder"]) / "images").glob("step-*.jpg"))[:12]
        ims = [np.dstack([np.asarray(Image.open(f).convert("RGB")), np.full(Image.open(f).size[::-1], 255, np.uint8)]) for f in fs]
        return [(jpeg(vis.sheet(ims, [str(i) for i in range(1, len(fs) + 1)])), "image/jpeg")]
    if "shots" in r and "asset" not in r:
        ids = [q.split()[0] for q in r["shots"][:12]]
        small = []
        for i in ids:
            im = Image.fromarray((picture(shown(st.doc, st.doc.assets[i])) * 255 + 0.5).astype(np.uint8), "RGBA")
            im.thumbnail((700, 900))
            small.append(im)
        w, h = max(q.width for q in small), max(q.height for q in small)
        ims = []
        for q in small:  # whole and in shape; what is transparent shows as grey
            cell = Image.new("RGBA", (w, h), (128, 128, 128, 255))
            cell.alpha_composite(q, ((w - q.width) // 2, 0))
            ims.append(np.asarray(cell))
        return [(jpeg(vis.sheet(ims, [st.doc.assets[i].name[:34] for i in ids])), "image/jpeg")]
    a = st.doc.assets.get(r.get("asset", ""))
    if a is None or a.kind != "video":
        return []
    had = log.load(st.folder, a.id) or {}
    taps = had.get("clicks", [])[:10]
    ts = [0.0, *(max(0.0, c["t"] - 0.05) for c in taps), max(0.0, a.duration - 0.05)]
    try:
        got = frames(eng, st, a, ts, 640)
    except UserError as e:  # a new take of a recording with covers
        r["not_shown"] = str(e)
        return []
    marked = [got[0], *(guide.mark(im, c, "#FF3B30") for im, c in zip(got[1:-1], taps, strict=True)), got[-1]]
    return [(jpeg(vis.sheet(marked, ["start", *(f"{fmt(c['t'])} {c.get('label') or ''}"[:28] for c in taps), "end"])), "image/jpeg")]
