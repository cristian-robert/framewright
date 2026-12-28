"""One table of the places a picture or video goes to and what each accepts. Sizes, file types, weight and length are kept here and nowhere else.

``read``: the numbers stand on the page behind ``url``, read on the date in ``checked``. Everything else is common knowledge that nobody confirmed:
it may guide a layout, but it never stops an export.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from .errors import UserError

READ = "2026-12-24"
SHOTS = "https://developer.apple.com/help/app-store-connect/reference/app-information/screenshot-specifications/"
PREVIEWS = "https://developer.apple.com/help/app-store-connect/reference/app-information/app-preview-specifications/"
PLAY = "https://support.google.com/googleplay/android-developer/answer/9866151"
STEAM = "https://partner.steamgames.com/doc/store/assets/standard"
STEAM_LIB = "https://partner.steamgames.com/doc/store/assets/libraryassets"
THUMB = "https://support.google.com/youtube/answer/72431"
LINKEDIN_ADS = "https://www.linkedin.com/help/lms/answer/a424737"
LINKEDIN_PAGE = "https://www.linkedin.com/help/linkedin/answer/a563309"
ITCH = "https://itch.io/docs/creators/getting-started"


@dataclass(frozen=True)
class Place:
    id: str
    group: str
    name: str
    kind: str  # picture | video | document
    sizes: tuple[tuple[int, int], ...]  # the first is the one to make, all are accepted
    types: tuple[str, ...] = ("png", "jpg")
    alpha: str = "allowed"  # no | allowed | needed
    turns: bool = False  # the same sizes lying on their side are accepted too
    device: str = ""  # what this shop shows here: phone, android, tablet, android_tablet, laptop, tv, watch
    count: tuple[int, int] | None = None
    max_mb: float | None = None
    sides: tuple[int, int] | None = None  # any size whose sides lie in this range is accepted
    max_ratio: float | None = None
    smallest: tuple[int, int] | None = None  # a smaller source is not enlarged beyond this
    seconds: tuple[float, float] | None = None
    max_fps: float | None = None
    mbps: tuple[float, float] | None = None
    sound: str = ""
    note: str = ""
    url: str = ""
    read: bool = False
    checked: str = ""
    also: tuple[str, ...] = ()  # other names people use

    @property
    def size(self) -> tuple[int, int]:
        return self.sizes[0]

    def accepts(self, w: int, h: int) -> bool:
        if (w, h) in self.sizes or self.turns and (h, w) in self.sizes:
            return True
        if self.sides:
            return min(w, h) >= self.sides[0] and max(w, h) <= self.sides[1] and (self.max_ratio is None or max(w, h) <= self.max_ratio * min(w, h) + 1)
        return False

    def line(self) -> dict[str, Any]:
        """The place as an agent reads it."""
        w, h = self.size
        out: dict[str, Any] = {"id": self.id, "category": self.group, "name": self.name, "size": f"{w}x{h}"}
        if len(self.sizes) > 1:
            out["also_accepted"] = ", ".join(f"{a}x{b}" for a, b in self.sizes[1:])
        if self.turns:
            out["orientation"] = "both"
        if self.sides:
            out["any_size"] = f"sides {self.sides[0]} to {self.sides[1]} px" + (f", long side at most {self.max_ratio:g} times the short one" if self.max_ratio else "")
        out["files"] = ", ".join(self.types)
        if self.alpha != "allowed":
            out["transparency"] = {"no": "not allowed", "needed": "wanted"}[self.alpha]
        for k in ("max_mb", "max_fps"):
            if getattr(self, k):
                out[k] = getattr(self, k)
        for k, unit in (("count", ""), ("seconds", " s"), ("mbps", " Mbps")):
            if v := getattr(self, k):
                out[k] = f"{v[0]:g} to {v[1]:g}{unit}"
        for k in ("sound", "note"):
            if v := getattr(self, k):
                out[k] = v
        out["source"] = f"{self.url}, read {self.checked}" if self.read else "UNCONFIRMED: not read on an official page"
        return out


PLACES: dict[str, Place] = {}


def _p(id: str, group: str, name: str, kind: str, sizes: Any, url: str = "", also: str = "", **k: Any) -> None:
    ss = tuple(sizes) if isinstance(sizes[0], tuple) else (sizes,)
    PLACES[id] = Place(id, group, name, kind, ss, url=url, read=bool(url), checked=READ if url else "", also=tuple(also.split()), **k)


# ---- App Store
_app: dict[str, Any] = {"alpha": "no", "count": (1, 10), "turns": True}
_p("app_store_iphone", "App Store", "iPhone, large display (6.9\")", "picture", [(1320, 2868), (1290, 2796), (1260, 2736)], SHOTS, "iphone iphone_6.9 iphone_69 ios app_store", device="phone", **_app,
   note="App Store Connect scales these down for smaller iPhones")  # fmt: skip
_p("app_store_iphone_medium", "App Store", "iPhone, medium display (iPhone 18 Pro, 17, 16, 15)", "picture", [(1206, 2622), (1179, 2556)], SHOTS, "iphone_medium iphone_6.3 iphone_63 iphone_6.1", device="phone", **_app,
   note="the one Apple's page names as required for iPhone; without it, scaled pictures of a larger display are shown")  # fmt: skip
_p("app_store_iphone_65", "App Store", "iPhone with Face ID, large display (6.5\")", "picture", [(1284, 2778), (1242, 2688)], SHOTS, "iphone_6.5 iphone_65", device="phone", **_app)
_p("app_store_iphone_duo", "App Store", "iPhone Duo, inner display", "picture", [(2007, 2853)], SHOTS, "iphone_duo foldable", device="tablet", **_app, note="required from April 2027 for apps built with the iOS 27.1 SDK")
_p("app_store_iphone_duo_outer", "App Store", "iPhone Duo, outer display", "picture", [(1398, 2034)], SHOTS, "iphone_duo_outer", device="phone", **_app)
_p("app_store_ipad", "App Store", "iPad 13\"", "picture", [(2064, 2752), (2048, 2732)], SHOTS, "ipad ipad_13 ipad_12.9", device="tablet", **_app, note="required when the app runs on iPad")
_p("app_store_ipad_11", "App Store", "iPad 11\"", "picture", [(1668, 2420), (1668, 2388), (1640, 2360), (1488, 2266), (1512, 2316)], SHOTS, "ipad_11", device="tablet", **_app)
_mac: dict[str, Any] = {"alpha": "no", "count": (1, 10)}
_p("app_store_mac", "App Store", "Mac", "picture", [(2880, 1800), (2560, 1600), (1440, 900), (1280, 800)], SHOTS, "mac macos mac_app_store", device="laptop", **_mac)
_p("app_store_tv", "App Store", "Apple TV", "picture", [(3840, 2160), (1920, 1080)], SHOTS, "apple_tv tvos", device="tv", **_mac)
_p("app_store_vision", "App Store", "Apple Vision Pro", "picture", [(3840, 2160)], SHOTS, "vision_pro visionos", device="tv", **_mac)
_p("app_store_watch", "App Store", "Apple Watch", "picture", [(422, 514), (410, 502), (416, 496), (396, 484), (368, 448), (312, 390)], SHOTS, "apple_watch watchos watch", device="watch", **_mac,
   note="one size for all languages")  # fmt: skip
_prev: dict[str, Any] = {"types": ("mp4", "mov", "m4v"), "alpha": "no", "count": (0, 3), "max_mb": 500, "seconds": (15, 30), "max_fps": 30, "mbps": (10, 12), "sound": "stereo track, AAC 256 kbps, 44.1 or 48 kHz"}
_note = "H.264 up to High Profile Level 4.0, or ProRes 422 HQ in .mov. The picture on the page is the frame at 5 s unless another is chosen. Only screen captures of the app, text and voice may be added (guideline 2.3.4)"
_p("app_preview_iphone", "App Store", "App preview, iPhone", "video", [(886, 1920)], PREVIEWS, "app_preview preview_iphone", turns=True, device="phone", **_prev, note=_note)
_p("app_preview_ipad", "App Store", "App preview, iPad", "video", [(1200, 1600)], PREVIEWS, "preview_ipad", turns=True, device="tablet", **_prev, note=_note)
_p("app_preview_mac", "App Store", "App preview, Mac and Apple TV", "video", [(1920, 1080)], PREVIEWS, "preview_mac app_preview_tv preview_tv", device="laptop", **_prev, note=_note)
_p("app_preview_vision", "App Store", "App preview, Apple Vision Pro", "video", [(3840, 2160)], PREVIEWS, "preview_vision", device="tv", **_prev, note=_note)

# ---- Google Play
_play: dict[str, Any] = {"alpha": "no", "max_mb": 8}
_p("play_phone", "Google Play", "Phone screenshots", "picture", [(1080, 1920)], PLAY, "android google_play play android_phone", device="android", turns=True, count=(2, 8), sides=(320, 3840), max_ratio=2.3, **_play,
   note="to be recommended with large pictures: 4 or more (games 3) of 1080x1920 or 1920x1080")  # fmt: skip
_p("play_tablet_7", "Google Play", "7-inch tablet screenshots", "picture", [(1440, 2560)], PLAY, "android_tablet_7", device="android_tablet", turns=True, count=(0, 8), sides=(1080, 7680), max_ratio=2.3, **_play)
_p("play_tablet_10", "Google Play", "10-inch tablet screenshots", "picture", [(1440, 2560)], PLAY, "play_tablet android_tablet android_tablet_10", device="android_tablet", turns=True, count=(4, 8), sides=(1080, 7680), max_ratio=2.3, **_play,
   note="9:16 or 16:9, 4 or more")  # fmt: skip
_p("play_chromebook", "Google Play", "Chromebook screenshots", "picture", [(2560, 1440)], PLAY, "chromebook", device="laptop", turns=True, count=(4, 8), sides=(1080, 7680), max_ratio=2.3, **_play)
_p("play_tv", "Google Play", "Android TV screenshots", "picture", [(1920, 1080)], PLAY, "android_tv", device="tv", count=(1, 8), sides=(320, 3840), **_play)
_p("play_tv_banner", "Google Play", "Android TV banner", "picture", [(1280, 720)], PLAY, "android_tv_banner", alpha="no")
_p("play_wear", "Google Play", "Wear OS screenshots", "picture", [(480, 480)], PLAY, "wear wear_os", device="watch", count=(1, 8), sides=(384, 3840), max_ratio=1, **_play, note="the bare interface: no device frame, no added text")
_p("play_feature", "Google Play", "Feature graphic", "picture", [(1024, 500)], PLAY, "google_play_feature feature_graphic", alpha="no", count=(1, 1))
_p("play_icon", "Google Play", "App icon", "picture", [(512, 512)], PLAY, "google_play_icon", types=("png",), count=(1, 1), max_mb=1.024, note="32-bit PNG, full square: Play rounds the corners itself")

# ---- Steam
_steam: dict[str, Any] = {"alpha": "no", "count": (1, 1)}
_p("steam_header", "Steam", "Header capsule", "picture", [(920, 430)], STEAM, **_steam, note="key art and the name of the game, no other words")
_p("steam_small", "Steam", "Small capsule", "picture", [(462, 174)], STEAM, "steam_small_capsule", **_steam, note="the name should nearly fill it: it is shown as small as 120x45")
_p("steam_main", "Steam", "Main capsule", "picture", [(1232, 706)], STEAM, "steam_main_capsule", **_steam)
_p("steam_vertical", "Steam", "Vertical capsule", "picture", [(748, 896)], STEAM, "steam_vertical_capsule", **_steam)
_p("steam_screenshot", "Steam", "Screenshots", "picture", [(1920, 1080)], STEAM, "steam_screenshots", alpha="no", count=(5, 99), sides=(1080, 7680), max_ratio=1.78, note="gameplay only: Steam allows no captions or marketing text on them")
_p("steam_background", "Steam", "Page background", "picture", [(1438, 810)], STEAM, alpha="no", count=(0, 1))
_p("steam_bundle", "Steam", "Bundle header", "picture", [(707, 232)], STEAM, alpha="no", count=(0, 1))
_p("steam_library", "Steam", "Library capsule", "picture", [(600, 900)], STEAM_LIB, "steam_library_capsule", **_steam)
_p("steam_library_header", "Steam", "Library header", "picture", [(920, 430)], STEAM_LIB, **_steam)
_p("steam_hero", "Steam", "Library hero", "picture", [(3840, 1240)], STEAM_LIB, "steam_library_hero", **_steam, note="no text; what matters stays inside the safe area of 860x380 in the middle of Steam's template")
_p("steam_logo", "Steam", "Library logo", "picture", [(1280, 720)], STEAM_LIB, "steam_library_logo", types=("png",), alpha="needed", count=(1, 1), note="1280 wide or 720 tall")
_p("steam_trailer", "Steam", "Trailer", "video", [(1920, 1080)], "https://partner.steamgames.com/doc/store/trailer", types=("mp4", "mov", "wmv"), max_fps=60, mbps=(5, 20), sound="AAC stereo 192 kbps")

# ---- launches and listings
_p("product_hunt_thumbnail", "Product Hunt", "Thumbnail", "picture", [(240, 240)], also="product_hunt_logo", types=("png", "jpg", "gif"), max_mb=2, count=(1, 1))
_p("product_hunt_gallery", "Product Hunt", "Gallery", "picture", [(1270, 760)], also="product_hunt", types=("png", "jpg", "gif"), count=(2, 99))
_p("itch_cover", "itch.io", "Cover", "picture", [(630, 500)], ITCH, "itch itch_io", types=("png", "jpg", "gif"), count=(1, 1), note="315x250 is the minimum, same shape")
_p("og_image", "Web", "Link preview (Open Graph)", "picture", [(1200, 630)], also="og open_graph social_card link_preview", types=("png", "jpg"), alpha="no")

# ---- YouTube
_p("youtube_thumbnail", "YouTube", "Thumbnail", "picture", [(3840, 2160)], THUMB, "thumbnail yt_thumbnail", types=("jpg", "png"), alpha="no", max_mb=50, smallest=(1280, 720), note="16:9, at least 640 px wide; 10 MB for podcasts from a phone")
_p("youtube_short_thumbnail", "YouTube", "Thumbnail of a Short", "picture", [(2160, 3840)], THUMB, "shorts_thumbnail shorts_cover", types=("jpg", "png"), alpha="no", max_mb=50, smallest=(1080, 1920), note="9:16, at least 640 px high")
_p("youtube_banner", "YouTube", "Channel banner", "picture", [(2560, 1440)])
_p("youtube_short", "YouTube", "Short", "picture", [(1080, 1920)])

# ---- Instagram, TikTok, Facebook, X, LinkedIn, Pinterest
_p("instagram_grid", "Instagram", "Post in the shape of the profile grid (3:4)", "picture", [(1080, 1440)], also="instagram_3x4 instagram_post")
_p("instagram_portrait", "Instagram", "Portrait post (4:5)", "picture", [(1080, 1350)])
_p("instagram_square", "Instagram", "Square post", "picture", [(1080, 1080)])
_p("instagram_landscape", "Instagram", "Landscape post", "picture", [(1080, 566)])
_p("instagram_story", "Instagram", "Story", "picture", [(1080, 1920)])
_p("instagram_profile", "Instagram", "Profile picture", "picture", [(320, 320)])
_p("tiktok", "TikTok", "Photo or cover", "picture", [(1080, 1920)])
_p("facebook_post", "Facebook", "Post with a link", "picture", [(1200, 630)])
_p("facebook_portrait", "Facebook", "Portrait post", "picture", [(1080, 1350)])
_p("facebook_cover", "Facebook", "Cover", "picture", [(1640, 624)])
_p("facebook_story", "Facebook", "Story", "picture", [(1080, 1920)])
_p("x_post", "X", "Post", "picture", [(1600, 900)])
_p("x_header", "X", "Header", "picture", [(1500, 500)])
_p("x_avatar", "X", "Profile picture", "picture", [(400, 400)])
_p("linkedin_post", "LinkedIn", "Post with a link", "picture", [(1200, 627)], LINKEDIN_PAGE)
_p("linkedin_square", "LinkedIn", "Square post", "picture", [(1200, 1200)])
_p("linkedin_banner", "LinkedIn", "Banner of a person", "picture", [(1584, 396)])
_p("linkedin_cover", "LinkedIn", "Cover of a company page", "picture", [(1512, 256)], LINKEDIN_PAGE, max_mb=3)
_p("linkedin_carousel", "LinkedIn", "Document post (carousel)", "document", [(1080, 1350), (1080, 1080)], "https://www.linkedin.com/help/linkedin/answer/a518909", "carousel", types=("pdf",), max_mb=100, count=(1, 300),
   note="limits are LinkedIn's; the page size is a habit, all pages must share one")  # fmt: skip
_p("linkedin_video", "LinkedIn", "Video", "video", [(1920, 1080), (1920, 1920), (1080, 1920), (1080, 1350)], LINKEDIN_ADS, types=("mp4",), max_mb=500, max_fps=30, seconds=(3, 900), sides=(360, 1920), max_ratio=1.78,
   note="sizes of ads, which are the strictest; posts take up to 4096x2304 and 5 GB")  # fmt: skip
_p("pinterest", "Pinterest", "Pin", "picture", [(1000, 1500)], "https://help.pinterest.com/en/business/article/pinterest-product-specs", max_mb=20)
_p("google_business", "Google", "Business profile photo", "picture", [(1200, 900)])

SHAPES: dict[str, tuple[int, int]] = {
    "16:9": (1920, 1080), "9:16": (1080, 1920), "1:1": (1080, 1080), "4:5": (1080, 1350), "4:3": (1440, 1080), "21:9": (2560, 1080), "4k": (3840, 2160), "2:3": (1000, 1500), "3:4": (1080, 1440),
    "4k_vertical": (2160, 3840), "a4_300dpi": (2480, 3508), "story": (1080, 1920), "square": (1080, 1080), "hd": (1920, 1080),
}  # fmt: skip


def _key(name: str) -> str:
    return re.sub(r"[\s\-]+", "_", name.strip().lower())


ALSO = {a: p.id for p in PLACES.values() for a in p.also}


def find(name: str) -> Place | None:
    k = _key(name)
    return PLACES.get(k) or PLACES.get(ALSO.get(k, ""))


def place(name: str) -> Place:
    p = find(name)
    if p is None:
        import difflib

        near = difflib.get_close_matches(_key(name), [*PLACES, *ALSO], 5, 0.4)
        raise UserError(f"Unknown place {name!r}", (f"Close: {', '.join(near)}. " if near else "") + 'catalog(kind="places") lists all with their sizes')
    return p


def named_size(name: str) -> tuple[int, int] | None:
    """Pixels for a shape ("4:5"), a place ("app_store_ipad") or None."""
    k = _key(name)
    if k in SHAPES:
        return SHAPES[k]
    p = find(k)
    return p.size if p else None


def of_size(w: int, h: int, kind: str = "picture") -> list[Place]:
    """Places whose own list of sizes has this one."""
    return [p for p in PLACES.values() if p.kind == kind and ((w, h) in p.sizes or p.turns and (h, w) in p.sizes)]


def listing() -> list[dict[str, Any]]:
    return [{**p.line(), "desc": p.name, "_tags": " ".join([p.kind, p.group, p.note, *p.also, "screenshot size format dimensions listing store"])} for p in PLACES.values()]


def table(group: str | None = None) -> str:
    """The list for help: one line per place."""
    out: list[str] = []
    last = ""
    for p in PLACES.values():
        if group and p.group.lower() != group.lower():
            continue
        if p.group != last:
            last = p.group
            out.append(p.group.upper())
        q = p.line()
        extra = [f"or {q['also_accepted']}" if "also_accepted" in q else "", "both orientations" if p.turns else "", q.get("any_size", ""), "/".join(p.types), "no transparency" if p.alpha == "no" else "transparent" if p.alpha == "needed" else ""]
        extra += [f"{p.count[0]}-{p.count[1]} pieces" if p.count and p.count[1] > 1 else "", f"max {p.max_mb:g} MB" if p.max_mb else "", f"{q['seconds']}" if p.seconds else "", f"max {p.max_fps:g} fps" if p.max_fps else "", p.sound, p.note]
        out.append(f"- {p.id} {p.size[0]}x{p.size[1]}: {p.name}; " + "; ".join(e for e in extra if e) + ("" if p.read else "; UNCONFIRMED"))
    return "\n".join(out)


# --------------------------------------------------------------------------- what is wrong with a file for a place

Fault = tuple[str, str, str]  # level, what, fix


def _size_fault(p: Place, w: int, h: int) -> Fault | None:
    if p.accepts(w, h):
        return None
    want = ", ".join(f"{a}x{b}" for a, b in p.sizes) + (" or turned" if p.turns and any(a != b for a, b in p.sizes) else "") + (f"; {p.line()['any_size']}" if p.sides else "")
    return ("error", f"{w}x{h} is not a size {p.group} takes for {p.name}", f"accepted: {want}")


def picture_faults(p: Place, w: int, h: int, *, alpha: bool | None = None, mb: float = 0.0, ext: str = "") -> list[Fault]:
    """What the place would refuse. A number that nobody confirmed is only worth a note."""
    out: list[Fault] = []
    if q := _size_fault(p, w, h):
        out.append(q)
    if alpha and p.alpha == "no":
        out.append(("error", "has transparency, which is not allowed here", "save it as an opaque RGB file"))
    if alpha is False and p.alpha == "needed":
        out.append(("warning", "has no transparent background", "save a PNG with alpha"))
    if p.max_mb and mb > p.max_mb:
        out.append(("error", f"weighs {mb:.1f} MB, at most {p.max_mb:g} MB", "save as JPEG, or with fewer colours"))
    if ext and ext.lower().lstrip(".").replace("jpeg", "jpg") not in p.types:
        out.append(("error", f"is a {ext.lstrip('.')} file", f"accepted: {', '.join(p.types)}"))
    return out if p.read else [("info", f"{what} (this limit is not confirmed)", fix) for _, what, fix in out]


def video_faults(p: Place, w: int, h: int, seconds: float, fps: float, *, codec: str = "", channels: int | None = None, mb: float = 0.0, ext: str = "") -> list[Fault]:
    """The same for a video. channels None: the sound is not known yet."""
    out: list[Fault] = []
    if q := _size_fault(p, w, h):
        out.append(q)
    if p.seconds and seconds < p.seconds[0] - 0.02:
        out.append(("error", f"is {seconds:.1f} s long, {p.group} takes {p.seconds[0]:g} to {p.seconds[1]:g} s", "make it longer"))
    if p.seconds and seconds > p.seconds[1] + 0.05:
        out.append(("error", f"is {seconds:.1f} s long, {p.group} takes {p.seconds[0]:g} to {p.seconds[1]:g} s", "cut it shorter"))
    if p.max_fps and fps > p.max_fps + 0.05:
        out.append(("error", f"has {fps:.3g} frames a second, at most {p.max_fps:g}", f"export with fps={p.max_fps:g}"))
    if p.max_mb and mb > p.max_mb:
        out.append(("error", f"weighs {mb:.0f} MB, at most {p.max_mb:g} MB", "export with target_mb"))
    if p.sound and channels is not None:
        if channels == 0:
            out.append(("error", "has no sound track", "silence is fine, but the stereo track must be there: export with silent_audio=true"))
        elif channels != 2:
            out.append(("error", f"has {channels} sound channel{'s' if channels > 1 else ''} instead of stereo", "export again with a stereo mix"))
    if p.id.startswith("app_preview") and codec and codec not in ("h264", "prores"):
        out.append(("error", f"is {codec}, the App Store takes H.264 or ProRes 422 HQ", 'export with preset "app_preview"'))
    if ext and ext.lower().lstrip(".") not in p.types:
        out.append(("error", f"is a {ext.lstrip('.')} file", f"accepted: {', '.join(p.types)}"))
    return out if p.read else [("info", f"{what} (this limit is not confirmed)", fix) for _, what, fix in out]


APP_PREVIEWS = ("app_preview_iphone", "app_preview_ipad", "app_preview_mac", "app_preview_vision")


def app_preview(w: int, h: int, name: str | None = None) -> tuple[Place, tuple[int, int]]:
    """The app preview a picture of this shape belongs to, and its exact size. A shape that is off by more than a hair is refused:
    the App Store takes these sizes only, and squeezing an app is no answer."""
    import math

    cands = [place(name)] if name else [PLACES[k] for k in APP_PREVIEWS]
    if name and cands[0].id not in APP_PREVIEWS:
        raise UserError(f"{name} is not an app preview", f"Use {', '.join(APP_PREVIEWS)}")
    best = min(((abs(math.log(w / h * b / a)), p, (a, b)) for p in cands for q in p.sizes for a, b in ((q, q[::-1]) if p.turns else (q,))), key=lambda t: t[0])
    if best[0] > 0.012:
        a, b = best[2]
        ways = "; ".join(f"{p.name.split(', ')[1]} {p.size[0]}x{p.size[1]}" + (f" or {p.size[1]}x{p.size[0]}" if p.turns else "") for p in cands)
        raise UserError(
            f"{w}x{h} has not the shape of an app preview ({ways})",
            f'Make a copy in that shape first: {{"op":"add_sequence","copy_of":"<sequence>","name":"Preview","id":"preview"}}, then on it {{"op":"resize","width":{a},"height":{b}}}, look at it, and export that sequence',
        )
    return best[1], best[2]
