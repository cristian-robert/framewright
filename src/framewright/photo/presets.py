"""Named recipes. Each is a plain list of steps, so its result can be repeated or adjusted by hand."""

from __future__ import annotations

from typing import Any

PRESETS: dict[str, dict[str, Any]] = {}


def _add(name: str, group: str, desc: str, *edits: dict[str, Any], arg: tuple[str, int, str] | None = None) -> None:
    """arg: (what it is, index of the step it goes to, parameter)."""
    PRESETS[name] = {"group": group, "desc": desc, "edits": list(edits), **({"arg": arg} if arg else {})}


# products
_add("product_white", "product", "Cut-out on pure white with a soft shadow and even margins",
     {"do": "auto", "strength": 0.5, "white_balance": False}, {"do": "remove_background", "replace": "#FFFFFF", "shadow": "soft", "margin": 0.12}, {"do": "sharpen", "amount": 35})
_add("product_shadow", "product", "Cut-out on light grey, standing on its shadow",
     {"do": "auto", "strength": 0.5, "white_balance": False}, {"do": "remove_background", "replace": ["#FAFAFA", "#E6E7EA"], "shadow": "contact", "margin": 0.2}, {"do": "sharpen", "amount": 35})
_add("product_transparent", "product", "Tight transparent PNG cut-out", {"do": "remove_background", "margin": 0.02}, {"do": "convert", "format": "png"})
_add("ecommerce_square", "product", "2000 px square on white, product fills 80%, under 500 KB",
     {"do": "auto", "strength": 0.5, "white_balance": False}, {"do": "remove_background", "replace": "#FFFFFF", "shadow": "soft", "margin": 0.125, "aspect": "1:1"},
     {"do": "resize", "width": 2000, "height": 2000}, {"do": "sharpen", "amount": 30}, {"do": "convert", "format": "jpg", "quality": 92, "max_kb": 500})
# people
_add("portrait_natural", "portrait", "Light balance and very light skin retouching",
     {"do": "auto", "strength": 0.7}, {"do": "retouch", "skin": 0.25, "tone": 0.2, "eyes": 0.2, "teeth": 0.2, "under_eyes": 0.25}, {"do": "sharpen", "amount": 25})
_add("portrait_pro", "portrait", "Studio finish: retouched skin, clear eyes, sculpted light, soft background",
     {"do": "auto", "strength": 0.8}, {"do": "retouch", "skin": 0.45, "tone": 0.4, "eyes": 0.45, "teeth": 0.4, "under_eyes": 0.45}, {"do": "dodge_burn", "sculpt": 0.18},
     {"do": "background", "mode": "darken", "amount": 14}, {"do": "sharpen", "amount": 30}, {"do": "adjust", "vignette": -12})
_add("portrait_bw", "portrait", "Black and white portrait with bright skin",
     {"do": "auto", "strength": 0.7, "white_balance": False}, {"do": "retouch", "skin": 0.25, "tone": 0, "eyes": 0.3, "teeth": 0.2, "under_eyes": 0.3}, {"do": "black_white", "mix": "portrait", "contrast": 22}, {"do": "adjust", "clarity": 10, "grain": 14, "vignette": -16})
_add("linkedin_headshot", "portrait", "Square head and shoulders, clean blurred background, 800 px",
     {"do": "auto", "strength": 0.7}, {"do": "retouch", "skin": 0.3, "tone": 0.25, "eyes": 0.3, "teeth": 0.3, "under_eyes": 0.35}, {"do": "background", "mode": "blur", "amount": 28},
     {"do": "crop", "aspect": "1:1", "focus": "face", "margin": 0.35}, {"do": "resize", "width": 800, "height": 800, "fit": "cover"}, {"do": "sharpen", "amount": 25}, {"do": "convert", "format": "jpg", "quality": 92})
_add("passport", "portrait", "ID photo on white: passport:eu, us, uk, ca, in, cn, jp, au, br, or a size such as passport:40x60 (mm)",
     {"do": "white_balance", "mode": "auto", "strength": 0.6}, {"do": "passport", "country": "eu"}, {"do": "convert", "format": "jpg", "quality": 95}, arg=("country or WIDTHxHEIGHT in mm", 1, "country|size_mm"))
_add("profile_circle", "portrait", "Round transparent avatar, 512 px", {"do": "auto", "strength": 0.7}, {"do": "crop", "aspect": "1:1", "focus": "auto", "margin": 0.3}, {"do": "resize", "width": 512, "height": 512, "fit": "cover"}, {"do": "rounded", "radius": 0.5}, {"do": "convert", "format": "png"})
_add("blur_background", "portrait", "Subject sharp, background out of focus", {"do": "background", "mode": "blur", "amount": 50})
# places
_add("landscape_pop", "place", "Deeper sky, open shadows, crisp detail",
     {"do": "auto", "strength": 0.9}, {"do": "adjust", "highlights": -22, "shadows": 16, "clarity": 18, "dehaze": 14, "vibrance": 16}, {"do": "hsl", "blue": {"sat": 8, "lum": -10}, "green": {"hue": 6, "sat": -4, "lum": 4}}, {"do": "sharpen", "amount": 45}, {"do": "adjust", "vignette": -8})
_add("golden_hour", "place", "Warm low sun", {"do": "auto", "strength": 0.7, "white_balance": False}, {"do": "adjust", "temperature": 22, "tint": 4, "highlights": -14, "shadows": 10, "vibrance": 8}, {"do": "color_grade", "highlights": {"hue": 42, "sat": 16}, "shadows": {"hue": 265, "sat": 7}})
_add("real_estate", "place", "Bright, straight rooms and facades: upright walls, neutral light, open shadows",
     {"do": "perspective", "mode": "buildings"}, {"do": "auto", "strength": 1.0}, {"do": "adjust", "exposure": 0.18, "highlights": -32, "shadows": 30, "clarity": 10, "vibrance": 6}, {"do": "sharpen", "amount": 40})
_add("architecture", "place", "Upright lines, strong structure, quiet colour", {"do": "perspective", "mode": "buildings"}, {"do": "auto", "strength": 0.8}, {"do": "adjust", "clarity": 26, "texture": 14, "saturation": -14, "highlights": -18}, {"do": "sharpen", "amount": 50})
_add("night_clean", "place", "Night shots: noise out, lamps under control, deep but open blacks", {"do": "denoise", "auto": True}, {"do": "adjust", "exposure": 0.5, "highlights": -40, "shadows": 18, "blacks": -10, "clarity": 8, "vibrance": 8}, {"do": "white_balance", "mode": "auto", "strength": 0.45}, {"do": "sharpen", "amount": 25, "masking": 65})
_add("hdr_natural", "place", "More detail in light and shade without the HDR look", {"do": "auto", "strength": 0.6}, {"do": "adjust", "highlights": -45, "shadows": 42, "clarity": 16, "vibrance": 6, "blacks": -10})
_add("miniature", "place", "Tilt-shift: a toy-like street or landscape", {"do": "auto", "strength": 0.6}, {"do": "effect", "type": "tilt_shift"})
# food
_add("food_warm", "food", "Appetising: warm, bright, fresh colours", {"do": "auto", "strength": 0.8}, {"do": "adjust", "temperature": 9, "exposure": 0.12, "clarity": 10, "texture": 14, "vibrance": 14, "shadows": 10}, {"do": "hsl", "orange": {"sat": 8, "lum": 4}, "red": {"sat": 6}, "green": {"hue": 5, "sat": 6}}, {"do": "sharpen", "amount": 35})
# looks
_add("black_white_classic", "look", "Rich black and white with fine grain", {"do": "auto", "strength": 0.8, "white_balance": False}, {"do": "black_white", "mix": "orange_filter", "contrast": 28}, {"do": "adjust", "clarity": 14, "grain": 18, "vignette": -10})
_add("film_fade", "look", "Faded colour film: soft contrast, lifted blacks, grain", {"do": "auto", "strength": 0.6}, {"do": "look", "name": "portrait_400", "amount": 0.75}, {"do": "curves", "preset": "matte"}, {"do": "adjust", "grain": 22, "saturation": -6})
_add("cinematic", "look", "Teal shadows, warm skin, gentle contrast", {"do": "auto", "strength": 0.6}, {"do": "look", "name": "modern_blockbuster", "amount": 0.6}, {"do": "adjust", "vignette": -16, "highlights": -12})
_add("bright_airy", "look", "Light, soft and clean", {"do": "auto", "strength": 0.8}, {"do": "adjust", "exposure": 0.55, "highlights": -18, "shadows": 34, "contrast": -10, "saturation": -4}, {"do": "look", "name": "bright_airy", "amount": 0.5})
_add("moody", "look", "Dark, quiet and textured", {"do": "auto", "strength": 0.5}, {"do": "adjust", "exposure": -0.3, "contrast": 12, "highlights": -28, "saturation": -14, "clarity": 12, "vignette": -26}, {"do": "color_grade", "shadows": {"hue": 205, "sat": 14}, "highlights": {"hue": 38, "sat": 8}})
_add("vintage", "look", "Seventies print with a white border", {"do": "auto", "strength": 0.5}, {"do": "look", "name": "seventies", "amount": 0.8}, {"do": "adjust", "grain": 26, "vignette": -18}, {"do": "frame", "width": 0.045, "color": "#F6F1E7"})
_add("polaroid", "look", "Square instant photo", {"do": "crop", "aspect": "1:1"}, {"do": "look", "name": "faded_memory", "amount": 0.6}, {"do": "adjust", "grain": 14}, {"do": "frame", "style": "polaroid", "color": "#FBF9F4"})
_add("duotone_poster", "look", "Two-colour poster", {"do": "auto", "strength": 0.8, "white_balance": False}, {"do": "look", "name": "duo_midnight_coral"}, {"do": "adjust", "grain": 14})
# social
_add("quick_fix", "social", "Level it, balance it, sharpen it", {"do": "straighten"}, {"do": "auto"}, {"do": "sharpen", "amount": 35})
_add("instagram_portrait", "social", "1080x1350 around the subject", {"do": "auto", "strength": 0.8}, {"do": "resize", "width": 1080, "height": 1350, "fit": "cover"}, {"do": "adjust", "clarity": 6, "vibrance": 6}, {"do": "convert", "format": "jpg", "quality": 92})
_add("instagram_square", "social", "1080x1080 around the subject", {"do": "auto", "strength": 0.8}, {"do": "resize", "width": 1080, "height": 1080, "fit": "cover"}, {"do": "adjust", "clarity": 6, "vibrance": 6}, {"do": "convert", "format": "jpg", "quality": 92})
_add("instagram_story", "social", "1080x1920; the whole photo over its own blurred background", {"do": "auto", "strength": 0.8}, {"do": "canvas", "width": 1080, "height": 1920, "fill": "blur"}, {"do": "convert", "format": "jpg", "quality": 92})
_add("youtube_thumbnail_punch", "social", "Up to 3840x2160 as YouTube recommends, strong colour and a bright subject", {"do": "auto"}, {"do": "resize", "width": 3840, "height": 2160, "fit": "cover", "upscale": False}, {"do": "local", "mask": "subject", "adjust": {"exposure": 0.22, "clarity": 12}}, {"do": "local", "mask": "background", "adjust": {"exposure": -0.32, "saturation": -6}}, {"do": "adjust", "vibrance": 24, "contrast": 12, "sharpen": 45}, {"do": "convert", "format": "jpg", "quality": 92, "max_kb": 50000})
_add("social_pack", "social", "Files for Instagram, stories, Facebook, X, LinkedIn and Pinterest in one go", {"do": "auto", "strength": 0.8}, {"do": "sizes", "platforms": "social"}, {"do": "convert", "format": "jpg", "quality": 92})
# old and flat things
_add("old_photo_restore", "restore", "Scanned prints: dust and scratches out, faded colour back, softer grain", {"do": "dust"}, {"do": "denoise", "auto": True}, {"do": "levels", "auto": True, "per_channel": True, "clip": 0.3}, {"do": "adjust", "contrast": 6, "vibrance": 10, "clarity": 8}, {"do": "sharpen", "amount": 45})
_add("document_scan", "document", "A photographed page, flattened and white", {"do": "perspective", "mode": "document"}, {"do": "clean_paper", "mode": "color"}, {"do": "sharpen", "amount": 60, "masking": 20})
_add("receipt", "document", "Receipt: flat, grey, readable, small file", {"do": "perspective", "mode": "document"}, {"do": "clean_paper", "mode": "gray", "contrast": 0.8}, {"do": "resize", "long_side": 1800, "upscale": False}, {"do": "sharpen", "amount": 70, "masking": 15}, {"do": "convert", "format": "jpg", "quality": 80, "max_kb": 400})
_add("whiteboard", "document", "Whiteboard: flat, clean white, strong pen colours", {"do": "perspective", "mode": "document"}, {"do": "clean_paper", "mode": "color", "saturation": 1.7, "contrast": 0.8, "strength": 1}, {"do": "sharpen", "amount": 50, "masking": 20})
_add("screenshot_mockup", "document", "Screenshot with rounded corners and a shadow on a gradient; screenshot_mockup:#A,#B sets the colours", {"do": "rounded", "radius": 0.025}, {"do": "shadow", "opacity": 0.38, "blur": 70, "distance": 26}, {"do": "canvas", "padding": 0.05, "fill": ["#6A5AF9", "#C65BCF", "#F98B88"], "angle": 35}, arg=("colours, comma separated", 2, "fill"))
# delivery
_add("web_optimised", "delivery", "At most 2000 px, WebP, no metadata, under 350 KB", {"do": "resize", "long_side": 2000, "upscale": False}, {"do": "strip_metadata"}, {"do": "convert", "format": "webp", "quality": 84, "max_kb": 350})
_add("email_small", "delivery", "1600 px JPEG under 600 KB", {"do": "resize", "long_side": 1600, "upscale": False}, {"do": "convert", "format": "jpg", "quality": 86, "max_kb": 600})
_add("print_a4_300dpi", "delivery", "A4 at 300 dpi, cropped to the paper, sharpened for print", {"do": "crop", "aspect": "original"}, {"do": "dpi", "dpi": 300}, {"do": "sharpen", "amount": 60}, {"do": "convert", "format": "jpg", "quality": 97})
_add("print_10x15", "delivery", "10x15 cm print at 300 dpi", {"do": "crop", "aspect": "original"}, {"do": "dpi", "dpi": 300}, {"do": "sharpen", "amount": 60}, {"do": "convert", "format": "jpg", "quality": 96})
PAPER = {"print_a4_300dpi": (210.0, 297.0), "print_10x15": (101.6, 152.4)}


def recipe(name: str, w: int, h: int) -> list[dict[str, Any]]:
    """The steps of a preset for a picture of this shape. ``name`` may carry an argument after a colon."""
    from ..core.errors import UserError
    from . import recipes
    from .schema import _close

    base, _, arg = name.strip().partition(":")
    key = base.lower().replace("-", "_").replace(" ", "_").replace("optimized", "optimised")
    if key not in PRESETS:
        mine = recipes.own()
        if (k := recipes.key(name)) in mine:
            return [dict(e) if isinstance(e, dict) else {"do": e} for e in mine[k]["edits"]]
        raise UserError(f"Unknown photo preset {name!r}", f"Close: {_close(key, [*mine, *PRESETS]) or 'none'}. " + (f"Yours: {', '.join(mine)}. " if mine else "") + f"Built in: {', '.join(PRESETS)}")
    pr = PRESETS[key]
    edits = [dict(e) for e in pr["edits"]]
    if key in PAPER:
        a, b = PAPER[key] if h >= w else PAPER[key][::-1]
        edits[0]["aspect"] = a / b
        edits[1] |= {"width_mm": a, "height_mm": b}
    if arg:
        if "arg" not in pr:
            raise UserError(f"Preset {key} takes no argument, got {arg!r}")
        _, i, par = pr["arg"]
        arg = arg.strip()
        if key == "passport":
            edits[i] = {"do": "passport", **({"size_mm": arg} if "x" in arg.lower() and arg[0].isdigit() else {"country": arg.lower()})}
        else:
            v = [c.strip() for c in arg.split(",")]
            edits[i][par] = v if len(v) > 1 else v[0]
    return edits


def known(name: str) -> bool:
    from . import recipes

    return name in PRESETS or recipes.key(name) in recipes.own()


def listing() -> list[dict[str, Any]]:
    from . import recipes

    return [{"id": k, "group": v["group"], "desc": v["desc"], "steps": [e["do"] if isinstance(e, dict) else e for e in v["edits"]]} for k, v in {**recipes.own(), **PRESETS}.items()]
