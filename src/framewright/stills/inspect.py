"""Look through a folder of store material before the upload: sizes, transparency, number, weight, languages, previews."""

from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..core.errors import UserError
from ..core.places import APP_PREVIEWS, PLACES, Place, find, of_size, picture_faults, video_faults
from .files import APPLE, PLAY, PLAY_FILES, PLAY_FOLDERS, SHORT

PICTURES = {".png", ".jpg", ".jpeg", ".webp", ".gif", ".heic", ".tif", ".tiff", ".bmp"}
VIDEOS = {".mp4", ".mov", ".m4v", ".webm", ".avi", ".mkv"}
CODES = {q.lower(): q for q in [*APPLE, *PLAY]}
SKIP = {"node_modules", ".git", "build", "dist", "Pods", "DerivedData"}
OURS = {"contact-sheet.jpg", "preview.png"}


@dataclass
class Item:
    path: Path
    rel: str
    w: int = 0
    h: int = 0
    lang: str = ""
    place: Place | None = None
    faults: list[tuple[str, str, str]] = field(default_factory=list)


def _lang(parts: list[str], stem: str) -> str:
    """The language named by a folder, or by the file itself: ro/01.png, 01-ro.png, feature_en.png."""
    for p in reversed(parts):
        if p.lower() in CODES:
            return CODES[p.lower()]
        if re.fullmatch(r"[a-z]{2}", p.lower()) and any(k.split("-")[0] == p.lower() for k in CODES):
            return p.lower()
    bits = re.split(r"[-_. ]+", stem)
    for b in (*reversed(bits[1:]), *([bits[0]] if len(bits) > 1 else [])):
        if re.fullmatch(r"[a-z]{2}", b) and any(k.split("-")[0].lower() == b for k in CODES):
            return b
    m = re.search(r"[-_.]([a-z]{2}-[A-Z]{2})\b", stem)
    return m.group(1) if m else ""


def _picture_place(rel: Path, w: int, h: int) -> Place | None:
    """What a picture is meant for: said by its folder or name, else by its exact size."""
    low = [q.lower() for q in rel.parts]
    for pid, folder in PLAY_FOLDERS.items():
        if folder.lower() in low:
            return PLACES[pid]
    stem = rel.stem.lower()
    for pid, name in PLAY_FILES.items():
        if stem == name.lower() and "images" in low:
            return PLACES[pid]
    for q in (*reversed(low[:-1]), stem):
        if q in PLACES:
            return PLACES[q]
        hit = next((pid for pid, s in SHORT.items() if q == s or q.startswith(s + "_")), None)
        if hit and not of_size(w, h):
            return PLACES[hit]
        if p := find(q):
            if p.kind != "picture":
                return None
            return next((e for e in of_size(w, h) if e.group == p.group and e.device == p.device), p)  # "iphone" means any iPhone size
    named = " ".join(low)
    exact = of_size(w, h)
    if exact:
        shop = "Google Play" if re.search(r"play|android", named) else "Steam" if "steam" in named else ""
        return next((p for p in exact if p.group == shop), exact[0])
    if re.search(r"feature.?graphic|feature", stem) and w > h:
        return PLACES["play_feature"]
    if re.search(r"\b(play|android)\b|play[-_]|android", named) and re.search(r"phone|tablet|screen|shot", named):
        return PLACES["play_tablet_10" if "tablet" in named else "play_phone"]
    if re.search(r"iphone|ios|6\.[1-9]", named):
        return PLACES["app_store_iphone"]
    if "ipad" in named:
        return PLACES["app_store_ipad"]
    return None


def _video_place(rel: Path, w: int, h: int) -> Place | None:
    named = str(rel).lower()
    exact = [p for p in (PLACES[k] for k in APP_PREVIEWS) if p.accepts(w, h)]
    if re.search(r"preview|iphone|ipad|app.?store|ios", named):
        want = "app_preview_ipad" if "ipad" in named else "app_preview_mac" if re.search(r"mac|desktop|tv", named) else "app_preview_iphone"
        return next((p for p in exact), PLACES[want])
    if exact and (w, h) not in ((1920, 1080), (3840, 2160)):
        return exact[0]
    if "steam" in named or "trailer" in named:
        return PLACES["steam_trailer"]
    if "linkedin" in named:
        return PLACES["linkedin_video"]
    return None


def _open(f: Path, it: Item) -> bool:
    """Facts of one picture. False when it is none of ours to judge."""
    from PIL import Image, UnidentifiedImageError

    try:
        with Image.open(f) as im:
            it.w, it.h = im.size
            it.place = _picture_place(Path(it.rel), it.w, it.h)
            if it.place is None:
                return False
            alpha = im.mode in ("RGBA", "LA", "PA") or "transparency" in im.info
            it.faults = picture_faults(it.place, it.w, it.h, alpha=alpha, mb=f.stat().st_size / 1e6, ext=f.suffix)
            if it.place.group in ("App Store", "Google Play") and im.mode == "CMYK":
                it.faults.append(("error", "is a CMYK picture", "convert it to RGB"))
    except (UnidentifiedImageError, OSError) as e:
        it.faults = [("error", f"cannot be opened: {str(e)[:80]}", "export it again")]
    return True


def _film(f: Path, it: Item) -> dict[str, Any] | None:
    from fractions import Fraction

    from ..media.probe import ffprobe_json

    d = ffprobe_json(str(f))
    v = next((s for s in d["streams"] if s["codec_type"] == "video"), None)
    if v is None:
        return None
    it.w, it.h = int(v["width"]), int(v["height"])
    if abs(int(float(next((q.get("rotation", 0) for q in v.get("side_data_list", []) if "rotation" in q), 0)))) % 180 == 90:
        it.w, it.h = it.h, it.w
    it.place = _video_place(Path(it.rel), it.w, it.h)
    if it.place is None:
        return None
    a = next((s for s in d["streams"] if s["codec_type"] == "audio"), None)
    fps = float(Fraction(v["avg_frame_rate"])) if v.get("avg_frame_rate", "0/0") != "0/0" else 0.0
    sec = float(d["format"].get("duration") or 0)
    size = f.stat().st_size / 1e6
    it.faults = video_faults(it.place, it.w, it.h, sec, fps, codec=v["codec_name"], channels=int(a["channels"]) if a else 0, mb=size, ext=f.suffix)
    return {"file": it.rel, "place": it.place.id, "size": f"{it.w}x{it.h}", "seconds": round(sec, 2), "fps": round(fps, 2), "codec": v["codec_name"], "sound": f"{a['codec_name']} {a['channels']} channels" if a else "none", "mb": round(size, 1), "mbps": round(size * 8 / sec, 1) if sec else 0}


def check_folder(folder: Path, languages: list[str] | None = None) -> dict[str, Any]:
    """Every problem a store would answer with a refusal, first; then what was found."""
    folder = folder.expanduser()
    if not folder.exists():
        raise UserError(f"Folder not found: {folder}")
    files = [folder] if folder.is_file() else sorted(f for f in folder.rglob("*") if f.is_file() and not f.name.startswith(".") and not SKIP & set(f.relative_to(folder).parts))
    base = folder.parent if folder.is_file() else folder
    if len(files) > 4000:
        raise UserError(f"{len(files)} files are too many for store material", "Name the folder that holds the screenshots, for example fastlane")
    items: list[Item] = []
    films: list[dict[str, Any]] = []
    unknown: list[str] = []
    issues: list[dict[str, str]] = []
    for f in files:
        rel = str(f.relative_to(base))
        ext = f.suffix.lower()
        if ext not in PICTURES | VIDEOS or f.name in OURS or re.search(r"\.(appiconset|imageset)/|/res/(mipmap|drawable)", "/" + rel):
            continue
        it = Item(f, rel, lang=_lang(list(Path(rel).parts[:-1]), f.stem))
        if ext in PICTURES:
            if not _open(f, it):
                unknown.append(f"{rel} {it.w}x{it.h}")
                continue
        else:
            facts = _film(f, it)
            if facts is None:
                unknown.append(f"{rel} {it.w}x{it.h}")
                continue
            films.append(facts)
        items.append(it)
        issues += [{"level": level, "what": f"{rel} {what}", "fix": fix} for level, what, fix in it.faults]
    if not items:
        raise UserError(f"No store material found in {folder}", ("Pictures whose place could not be told: " + ", ".join(unknown[:5]) + ". " if unknown else "") + "Folders or names say the place: screenshots/en-US, phoneScreenshots, play_feature, steam_header")
    sets: dict[tuple[str, str], list[Item]] = defaultdict(list)
    for it in items:
        if it.place:
            sets[(it.place.id, it.lang)].append(it)
    by_place: dict[str, dict[str, int]] = defaultdict(dict)
    for (pid, lang), got in sets.items():
        by_place[pid][lang] = len(got)
        p = PLACES[pid]
        if p.count and not p.count[0] <= len(got) <= p.count[1] and p.read:
            many = len(got) > p.count[1]
            issues.append({"level": "error" if many or p.count[0] <= 2 else "warning", "what": f"{pid}{f' {lang}' if lang else ''}: {len(got)} file(s), {p.group} takes {p.count[0]} to {p.count[1]}", "fix": "remove some" if many else "add more"})
        shapes = {(q.w, q.h) for q in got if p.accepts(q.w, q.h)}
        if len({w > h for w, h in shapes}) > 1:
            issues.append({"level": "warning", "what": f"{pid}{f' {lang}' if lang else ''} mixes upright and lying pictures", "fix": "the store shows one kind small; use one orientation"})
    # ---- languages: within one shop every place should speak all of them
    short = lambda q: q.split("-")[0].lower()  # noqa: E731
    for shop in sorted({PLACES[pid].group for pid in by_place}):
        spoken = {short(q): q for pid, d in by_place.items() if PLACES[pid].group == shop for q in d if q}
        want = {short(q): q for q in languages or []} or spoken
        for pid, d in by_place.items():
            if PLACES[pid].group != shop or not (languages or any(d)):
                continue
            have = {short(q) for q in d if q}
            if lost := [q for k, q in want.items() if k not in have]:
                issues.append({"level": "error" if languages else "warning", "what": f"{pid} has nothing in {', '.join(sorted(lost))}", "fix": "make them, or the store shows another language there"})
            counts = {q: n for q, n in d.items() if q}
            if len(set(counts.values())) > 1:
                issues.append({"level": "warning", "what": f"{pid} has a different number of pictures per language: {', '.join(f'{q} {n}' for q, n in sorted(counts.items()))}", "fix": "check that none is missing"})
    apple = {pid for pid in by_place if PLACES[pid].group == "App Store" and PLACES[pid].kind == "picture"}
    if apple & {p for p in PLACES if p.startswith("app_store_iphone")} and not apple & {"app_store_iphone", "app_store_iphone_medium", "app_store_iphone_65"}:
        issues.append({"level": "error", "what": "no iPhone picture in a size of a large or medium display", "fix": "make app_store_iphone and app_store_iphone_medium"})
    elif "app_store_iphone" in apple and "app_store_iphone_medium" not in apple:
        issues.append({"level": "info", "what": "no pictures for the medium iPhone display, which Apple's page names as the required one; it says scaled ones of the large display are used instead", "fix": "make app_store_iphone_medium (1206x2622) as well to be safe"})
    order = {"error": 0, "warning": 1, "info": 2}
    issues.sort(key=lambda q: order[q["level"]])
    bad, warn = (sum(q["level"] == k for q in issues) for k in ("error", "warning"))
    return {
        "verdict": f"{bad} thing(s) a store would refuse" if bad else "usable, see warnings" if warn else "ready to upload", "checked": len(items),
        "sets": [{"place": pid, "languages": {k or "no language named": n for k, n in sorted(d.items())}, "sizes": sorted({f"{q.w}x{q.h}" for (a, _), got in sets.items() if a == pid for q in got})} for pid, d in by_place.items()],
        "issues": issues[:60], **({"more_issues": len(issues) - 60} if len(issues) > 60 else {}), **({"previews": films} if films else {}), **({"not_recognised": unknown[:20]} if unknown else {}),
    }  # fmt: skip
