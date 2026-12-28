"""Where pictures for the stores are written, in which language folder, and which of our own older files may go."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

import numpy as np

from ..core.errors import UserError
from ..core.places import Place

# The language folders the upload tools know (fastlane deliver; Play Console), read on 2026-12-24.
APPLE = "ar-SA bn-BD ca cs da de-DE el en-AU en-CA en-GB en-US es-ES es-MX fi fr-CA fr-FR gu-IN he hi hr hu id it ja kn-IN ko ml-IN mr-IN ms nl-NL no or-IN pa-IN pl pt-BR pt-PT ro ru sk sl-SI sv ta-IN te-IN th tr uk ur-PK vi zh-Hans zh-Hant".split()
PLAY = (
    "af sq am ar hy-AM az-AZ bn-BD eu-ES be bg my-MM ca zh-HK zh-CN zh-TW hr cs-CZ da-DK nl-NL en-AU en-CA en-US en-GB en-IN en-SG en-ZA et fi-FI fr-CA fr-FR gl-ES ka-GE de-DE el-GR gu iw-IL hi-IN hu-HU is-IS id it-IT ja-JP "
    "kn-IN kk km-KH ko-KR ky-KG lo-LA lv lt mk-MK ms-MY ms ml-IN mr-IN mn-MN ne-NP no-NO fa pl-PL pt-BR pt-PT pa ro rm ru-RU sr si-LK sk sl es-419 es-ES es-US sw sv-SE ta-IN te-IN th tr-TR uk ur vi"
).split()
FIRST = {"en": "en-US", "es": "es-ES", "fr": "fr-FR", "pt": "pt-PT", "de": "de-DE", "nl": "nl-NL", "zh": "zh-Hans", "ms": "ms"}
SAME = {"zh-hans": "zh-CN", "zh-hant": "zh-TW", "zh-cn": "zh-Hans", "zh-tw": "zh-Hant", "zh": "zh-CN", "he": "iw-IL", "nb": "no-NO", "es-mx": "es-419", "es-419": "es-MX"}

PLAY_FOLDERS = {"play_phone": "phoneScreenshots", "play_tablet_7": "sevenInchScreenshots", "play_tablet_10": "tenInchScreenshots", "play_tv": "tvScreenshots", "play_wear": "wearScreenshots"}
PLAY_FILES = {"play_feature": "featureGraphic", "play_icon": "icon", "play_tv_banner": "tvBanner"}
SHORT = {"app_store_iphone": "iphone_6.9", "app_store_iphone_medium": "iphone_6.3", "app_store_iphone_65": "iphone_6.5", "app_store_ipad": "ipad_13", "app_store_ipad_11": "ipad_11"}


def locale(lang: str, known: list[str]) -> str | None:
    """The folder name a store uses for a language given as "ro", "en" or "pt-BR"."""
    q = lang.strip().replace("_", "-").lower()
    by = {k.lower(): k for k in known}
    for c in (q, SAME.get(q, "").lower(), FIRST.get(q, "").lower()):
        if c and c in by:
            return by[c]
    near = [k for k in known if k.split("-")[0].lower() == q.split("-")[0]]
    return near[0] if near and (len(near) == 1 or q == q.split("-")[0]) else None


def slug(s: str) -> str:
    import unicodedata

    plain = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]+", "_", plain.lower()).strip("_")[:40]


def where(p: Place, lang: str, number: int | None, name: str, ext: str, size: tuple[int, int] | None = None) -> str:
    """Path of one picture inside the output folder. number None: the only one of its kind. size: when it is not the usual one of the place."""
    own = f"_{size[0]}x{size[1]}" if size and size not in (p.size, p.size[::-1]) else ""
    label = f"{number:02d}" + (f"_{slug(name)}" if slug(name) else "") if number is not None else slug(name) or p.id
    if p.group == "App Store":
        at = locale(lang, APPLE)
        if at is None:
            raise UserError(f"The App Store has no language {lang!r}", f"It takes {', '.join(APPLE)}")
        return f"screenshots/{at}/{SHORT.get(p.id, p.id.removeprefix('app_store_'))}{own}_{label}.{ext}"
    if p.id in PLAY_FOLDERS or p.id in PLAY_FILES:
        at = locale(lang, PLAY)
        if at is None:
            raise UserError(f"Google Play has no language {lang!r}", f"It takes {', '.join(PLAY)}")
        base = f"metadata/android/{at}/images"
        return f"{base}/{PLAY_FILES[p.id]}.{ext}" if p.id in PLAY_FILES else f"{base}/{PLAY_FOLDERS[p.id]}/{label}.{ext}"
    return f"{p.id}/{lang}/{label}.{ext}" if number is not None else f"{p.id}/{lang}.{ext}"


def save(a: np.ndarray, path: Path, max_mb: float | None = None, quality: int = 93) -> Path:
    """Write an opaque RGB picture with an sRGB profile. A PNG over the weight limit becomes a JPEG."""
    from ..media.images import save_image

    f = np.ones((*a.shape[:2], 4), np.float32)
    f[..., :3] = a[..., :3].astype(np.float32) / 255
    tmp = path.with_name(f".{path.stem}.part{path.suffix}")  # half a picture never lies in a folder that is uploaded
    try:
        save_image(f, str(tmp), quality)
        if max_mb and tmp.stat().st_size > max_mb * 1e6 and path.suffix == ".png":
            tmp.unlink()
            path, tmp = path.with_suffix(".jpg"), tmp.with_suffix(".jpg")
            for q in (quality, 88, 82, 75, 65):
                save_image(f, str(tmp), q)
                if tmp.stat().st_size <= max_mb * 1e6:
                    break
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)
    return path


class Ledger:
    """What we wrote into a folder, so that a later run can take away its own leftovers and nothing else."""

    def __init__(self, folder: Path):
        self.folder = folder
        self.file = folder / ".framewright.json"
        try:
            self.had: dict[str, dict[str, Any]] = json.loads(self.file.read_text())["files"] if self.file.exists() else {}
        except (json.JSONDecodeError, KeyError, OSError):
            self.had = {}
        self.new: dict[str, dict[str, Any]] = {}

    @staticmethod
    def _print(f: Path) -> str:
        return hashlib.sha1(f.read_bytes()).hexdigest()

    def guard(self, paths: list[Path], replace: bool) -> None:
        """Nothing that somebody else made, or changed since, is overwritten by accident. paths: every file that may be written."""
        rels = {str(f.relative_to(self.folder)): f for f in paths}
        foreign = [rel for rel, f in rels.items() if f.exists() and self.had.get(rel, {}).get("sha1") != self._print(f)]
        if foreign and not replace:
            raise UserError(f"{len(foreign)} file(s) in {self.folder} are not from Framewright or were changed since: {', '.join(sorted(foreign)[:5])}", "Choose another output folder, or options.replace=true to write over them")

    def wrote(self, f: Path, group: str) -> None:
        self.new[str(f.relative_to(self.folder))] = {"sha1": self._print(f), "group": group}

    def keep(self) -> None:
        """Write down what is ours, also when the work was stopped half way: the next call must know its own files again."""
        if self.new:
            self.file.write_text(json.dumps({"written_by": "Framewright", "files": {**self.had, **self.new}}, indent=1))

    def finish(self) -> tuple[list[str], list[str]]:
        """(our own older pictures of the same sets that were removed, pictures of others in the folders we wrote to)"""
        groups = {v["group"] for v in self.new.values()}
        gone = []
        for rel, v in list(self.had.items()):
            f = self.folder / rel
            if rel in self.new or v["group"] not in groups:
                continue
            if f.is_file() and self._print(f) == v["sha1"]:  # changed by hand since: no longer ours
                f.unlink()
                gone.append(rel)
            self.had.pop(rel)
        ours = {**self.had, **self.new}
        self.keep()
        others = []
        for d in sorted({(self.folder / rel).parent for rel in self.new}):
            if d != self.folder:
                others += [str(q.relative_to(self.folder)) for q in sorted(d.iterdir()) if q.suffix.lower() in (".png", ".jpg", ".jpeg") and str(q.relative_to(self.folder)) not in ours]
        return gone, others
