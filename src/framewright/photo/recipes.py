"""Own recipes: lists of steps saved under a name, and Lightroom / Camera Raw .xmp presets turned into such lists.

One JSON file per recipe in custom/photo of the home folder. Built-in names cannot be replaced.
"""

from __future__ import annotations

import json
import re
import unicodedata
from pathlib import Path
from typing import Any
from xml.etree import ElementTree as ET

from ..core.errors import UserError
from ..core.paths import sub
from .schema import REQUIRED, T, check, step

Edits = list[dict[str, Any]]


def folder() -> Path:
    return sub("custom", "photo")


def key(name: str) -> str:
    s = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z0-9]+", "_", s).strip("_")


def own() -> dict[str, dict[str, Any]]:
    """Every saved recipe: {"name", "desc", "edits", "from"}. A file that cannot be read is left out."""
    out = {}
    for f in sorted(folder().glob("*.json")):
        try:
            d = json.loads(f.read_text())
            if isinstance(d.get("edits"), list):
                out[f.stem] = {"group": "yours", "desc": str(d.get("desc") or ""), "edits": d["edits"], "name": str(d.get("name") or f.stem)}
        except (OSError, ValueError, AttributeError):
            continue
    return out


def save(name: str, edits: Edits, desc: str = "", source: str | None = None) -> dict[str, Any]:
    from .presets import PRESETS
    from .schema import STEPS

    k = key(name)
    if not k:
        raise UserError(f"{name!r} is not a usable name", "Use letters and digits, for example warm_shop")
    if k in PRESETS or k in STEPS:
        raise UserError(f"{k} is the name of a built-in {'preset' if k in PRESETS else 'step'}", "Choose another name")
    if not edits:
        raise UserError(f"There are no steps to save as {k}", 'Put save_preset after the steps it should keep, or give it "edits": [...]')
    for i, e in enumerate(edits):
        if isinstance(e, dict) and e.get("do") == "preset":
            if key(str(e.get("name"))) == k:
                raise UserError(f"The recipe {k} cannot contain itself")
        else:
            check(e, f"edits[{i}]")
    f = folder() / f"{k}.json"
    was = f.exists()
    f.write_text(json.dumps({"name": name, "desc": desc, "edits": edits, **({"from": source} if source else {})}, indent=1, ensure_ascii=False))
    return {"preset": k, "steps": len(edits), "file": str(f), **({"replaced": True} if was else {})}


def remove(name: str) -> dict[str, Any]:
    from .presets import PRESETS

    k = key(name)
    f = folder() / f"{k}.json"
    if not f.exists():
        raise UserError(f"There is no saved recipe {name!r}", "Built-in presets cannot be removed" if k in PRESETS else f"Saved: {', '.join(own()) or 'none'}")
    f.unlink()
    return {"removed": k}


# --------------------------------------------------------------------------- the actions


def _never(p: Any, o: dict[str, Any]) -> str:
    raise UserError("Recipe actions do not run inside another step")


step("save_preset", "recipes", "Keep steps under a name, usable everywhere as a preset. Saves the steps before it in this call, or its own edits. With input \"\" nothing is edited, only saved", {
    "name": T("str", REQUIRED), "desc": T("str", ""), "edits": T("list", []),
})(_never)  # fmt: skip
step("import_preset", "recipes", "Turn a Lightroom or Camera Raw preset (.xmp file, or a folder of them) into a recipe; the answer lists what could not be carried over", {
    "path": T("str", REQUIRED), "name": T("str", desc="default: the preset's own name"),
}, alias={"file": "path"})(_never)  # fmt: skip
step("delete_preset", "recipes", "Remove one of your own recipes", {"name": T("str", REQUIRED)})(_never)
step("list_presets", "recipes", "All presets, yours first, with their steps", {})(_never)


def split(edits: list[Any], preset: str | None) -> tuple[list[Any], list[dict[str, Any]]]:
    """Runs the recipe actions of a call. Returns the steps that remain for the pictures, and what the actions did."""
    from .schema import find

    rest: list[Any] = []
    did: list[dict[str, Any]] = []
    for i, e in enumerate(edits):
        name = e.get("do") if isinstance(e, dict) else e
        if not isinstance(name, str) or name == "preset" or key(name) not in ("save_preset", "import_preset", "delete_preset", "list_presets"):
            rest.append(e)
            continue
        s, o = check(e, f"edits[{i}]")
        assert s is find(name)
        if s.id == "save_preset":
            before = [{"do": "preset", "name": preset}] if preset else []
            keep = o["edits"] or [*before, *({"do": x} if isinstance(x, str) else x for x in rest)]
            did.append(save(o["name"], [{"do": x} if isinstance(x, str) else x for x in keep], o["desc"]))
        elif s.id == "import_preset":
            did += import_xmp(o["path"], o["name"])
        elif s.id == "delete_preset":
            did.append(remove(o["name"]))
        else:
            from .presets import listing

            did.append({"presets": listing()})
    return rest, did


# --------------------------------------------------------------------------- Lightroom and Camera Raw

CRS = "{http://ns.adobe.com/camera-raw-settings/1.0/}"
RDF = "{http://www.w3.org/1999/02/22-rdf-syntax-ns#}"
HUES = {"Red": "red", "Orange": "orange", "Yellow": "yellow", "Green": "green", "Aqua": "aqua", "Blue": "blue", "Purple": "purple", "Magenta": "magenta"}
SLIDERS = {
    "Exposure2012": "exposure", "Contrast2012": "contrast", "Highlights2012": "highlights", "Shadows2012": "shadows", "Whites2012": "whites", "Blacks2012": "blacks",
    "IncrementalTemperature": "temperature", "IncrementalTint": "tint", "Vibrance": "vibrance", "Saturation": "saturation", "Clarity2012": "clarity", "Texture": "texture", "Dehaze": "dehaze",
}  # fmt: skip
OLD = {"Exposure": ("exposure", 1.0, 0.0), "Contrast": ("contrast", 0.6, 25.0), "HighlightRecovery": ("highlights", -0.7, 0.0), "FillLight": ("shadows", 0.8, 0.0), "Shadows": ("blacks", -0.8, 5.0), "Brightness": ("exposure", 0.012, 50.0), "Clarity": ("clarity", 1.0, 0.0)}  # processes of 2003 and 2010: (slider, factor, its neutral value)
CURVE_NAMES = {"Medium Contrast": "medium_contrast", "Strong Contrast": "strong_contrast"}
# Says nothing about the picture, or belongs to a slider that is reported on its own.
QUIET = {
    "Version", "ProcessVersion", "PresetType", "Cluster", "UUID", "Copyright", "ContactInfo", "Name", "ShortName", "SortName", "Group", "Description", "HasSettings", "HasCrop", "AlreadyApplied", "RawFileName",
    "CameraModelRestriction", "WhiteBalance", "Treatment", "ToneCurveName", "ToneCurveName2012", "LensProfileSetup", "LensProfileDigest", "CameraProfileDigest", "CompatibleVersion", "RequiresRGBTables", "HDREditMode", "ShowInPresets",
    "ShowInQuickActions", "AsShotTemperature", "AsShotTint", "AutoWhiteVersion", "CropConstrainToWarp", "CropConstrainToUnitSquare", "UprightVersion", "UprightPreview", "UprightCenterMode", "UprightCenterNormX", "UprightCenterNormY", "UprightFocalMode",
    "UprightFocalLength35mm", "UprightFourSegmentsCount", "OverrideLookVignette", "DefringePurpleHueLo", "DefringePurpleHueHi", "DefringeGreenHueLo", "DefringeGreenHueHi", "SharpenDetail", "LuminanceNoiseReductionDetail", "LuminanceNoiseReductionContrast",
    "ColorNoiseReductionDetail", "ColorNoiseReductionSmoothness", "PerspectiveScale", "CurveRefineSaturation", "PostCropVignetteStyle", "PostCropVignetteHighlightContrast", "CropTop", "CropLeft", "CropBottom", "CropRight", "CropAngle", "LensProfileName",
    "LensProfileFilename", "LensProfileChromaticAberrationScale", "LensProfileDistortionScale", "LensProfileVignettingScale", "LookName",
}  # fmt: skip
WORDS = {
    "LensProfileEnable": "lens profile (use the lens_correction step)", "AutoLateralCA": "removal of colour fringes (lens_correction, defringe)", "DefringePurpleAmount": "purple defringe (lens_correction, defringe)", "DefringeGreenAmount": "green defringe (lens_correction, defringe)",
    "LensManualDistortionAmount": "manual lens distortion (lens_correction, distortion)", "VignetteAmount": "lens vignetting (lens_correction, vignetting)", "CameraProfile": "camera profile", "PerspectiveUpright": "upright correction (perspective step)",
    "MaskGroupBasedCorrections": "local masks (local step)", "GradientBasedCorrections": "graduated filters (local step, linear mask)", "CircularGradientBasedCorrections": "radial filters (local step, radial mask)", "PaintBasedCorrections": "brush corrections (local step, brush mask)",
    "RetouchAreas": "spot removal (heal step)", "RetouchInfo": "spot removal (heal step)", "RedEyeInfo": "red eye correction (red_eye step)", "PointColors": "point colour", "EnhanceDenoiseLumaAmount": "AI denoise (denoise step)", "RGBTable": "the colour table of a profile", "LensBlur": "lens blur (lens_blur step)",
}  # fmt: skip


def _local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _value(e: ET.Element) -> Any:
    """Text, a list, or a nested structure of one XMP property."""
    for kind in ("Seq", "Bag"):
        if (q := e.find(RDF + kind)) is not None:
            return [(li.text or "").strip() if not len(li) and not li.attrib else "item" for li in q.findall(RDF + "li")]
    if (alt := e.find(RDF + "Alt")) is not None:
        return next(((li.text or "").strip() for li in alt.findall(RDF + "li")), "")
    d = e.find(RDF + "Description")
    if d is not None or len(e) or any(k.startswith(CRS) for k in e.attrib):
        return _props(d if d is not None else e)
    return (e.text or "").strip()


def _props(d: ET.Element) -> dict[str, Any]:
    out: dict[str, Any] = {_local(k): v for k, v in d.attrib.items() if k.startswith(CRS)}
    out |= {_local(c.tag): _value(c) for c in d if c.tag.startswith(CRS)}
    return out


def read_xmp(path: Path) -> dict[str, Any]:
    """The Camera Raw settings of an .xmp preset or sidecar."""
    raw = path.read_bytes()
    plain = raw.replace(b"\0", b"").upper()  # also catches UTF-16
    if b"<!DOCTYPE" in plain or b"<!ENTITY" in plain:  # entities are the one way an XML file can attack its reader
        raise UserError(f"{path.name} is not a plain XMP file")
    try:
        root = ET.fromstring(raw.strip(b"\0 \r\n\t"))
    except ET.ParseError as e:
        raise UserError(f"{path.name} cannot be read as XMP: {e}") from None
    out: dict[str, Any] = {}
    for d in root.iter(RDF + "RDF"):
        for q in d.findall(RDF + "Description"):
            out |= _props(q)
    if not out:
        raise UserError(f"{path.name} holds no Lightroom or Camera Raw settings", "Export the preset from Lightroom (right-click, Export) as .xmp")
    return out


class _Settings:
    """Hands out settings and remembers which ones were used."""

    def __init__(self, d: dict[str, Any]):
        self.d = d
        self.used: set[str] = set()

    def num(self, k: str, neutral: float = 0.0) -> float:
        self.used.add(k)
        try:
            return float(str(self.d.get(k, neutral)).replace("+", ""))
        except ValueError:
            return neutral

    def flag(self, k: str) -> bool:
        self.used.add(k)
        return str(self.d.get(k, "")).lower() == "true"

    def points(self, k: str) -> list[list[float]] | None:
        """A point curve in 0..255, or None when it is missing or a straight line."""
        self.used.add(k)
        try:
            q = [[float(x) for x in str(s).split(",")] for s in self.d.get(k) or []]
        except ValueError:
            return None
        return None if len(q) < 2 or any(len(p) != 2 for p in q) or all(abs(a - b) < 0.5 for a, b in q) and q[0][0] == 0 and q[-1][0] == 255 else q


def _parametric(s: _Settings) -> list[list[float]] | None:
    """Lightroom's four region sliders as a point curve: each lifts the middle of its region by up to an eighth of the range."""
    amount = [s.num(f"Parametric{n}") for n in ("Shadows", "Darks", "Lights", "Highlights")]
    a, b, c = (s.num(f"Parametric{n}Split", v) for n, v in (("Shadow", 25), ("Midtone", 50), ("Highlight", 75)))
    if not any(amount):
        return None
    xs = [a / 2, (a + b) / 2, (b + c) / 2, (c + 100) / 2]
    width = [a, b - a, c - b, 100 - c]
    pts = [[0.0, 0.0]] + [[x / 100, x / 100 + v / 100 * min(0.125, w / 200)] for x, v, w in zip(xs, amount, width)] + [[1.0, 1.0]]
    for i in range(1, len(pts)):  # a tone curve never turns back
        pts[i][1] = min(1.0, max(pts[i][1], pts[i - 1][1] + 0.002))
    return [[round(x, 4), round(y, 4)] for x, y in pts]


def _clip(v: float, lo: float = -100, hi: float = 100) -> float:
    return round(min(hi, max(lo, v)), 3)


def convert(d: dict[str, Any]) -> tuple[Edits, list[str], list[str]]:
    """Camera Raw settings -> steps, notes about approximations, settings that were lost."""
    s = _Settings(d)
    edits: Edits = []
    near: list[str] = []

    noise, chroma = s.num("LuminanceSmoothing"), s.num("ColorNoiseReduction", 0)
    if noise or chroma > 25:  # 25 is what Lightroom gives every raw file
        edits.append({"do": "denoise", "amount": _clip(noise, 0), "color": _clip(max(chroma, 0), 0)})
    basic = {ours: s.num(theirs) for theirs, ours in SLIDERS.items()}
    if not any(k in d for k in ("Exposure2012", "Contrast2012", "Highlights2012", "Shadows2012", "Whites2012", "Blacks2012")):
        for theirs, (ours, f, zero) in OLD.items():
            if theirs in d and (v := s.num(theirs, zero) - zero):
                basic[ours] += v * f
                near.append(f"{theirs} {d[theirs]} comes from an older Lightroom process and became {ours} {basic[ours]:+.2g}")
    else:
        s.used |= set(OLD)
    if "Temperature" in d and str(d.get("WhiteBalance", "")) != "As Shot":
        k = max(2000.0, s.num("Temperature", 5500))
        basic["temperature"] += (1e6 / 5500 - 1e6 / k) / 95 * 100
        basic["tint"] += (s.num("Tint", 10) - 10) * 0.6
        near.append(f"White balance {k:.0f} K is absolute in Lightroom; here it became temperature {_clip(basic['temperature']):+.0f} and tint {_clip(basic['tint']):+.0f}, counted from daylight (5500 K)")
    s.used |= {"Temperature", "Tint"}
    lim = {"exposure": (-5.0, 5.0)}
    basic = {k: v2 for k, v in basic.items() if abs(v2 := _clip(v, *lim.get(k, (-100, 100)))) >= 0.01}
    if basic:
        edits.append({"do": "adjust", **basic})
    cal = {ours: s.num(theirs) for theirs, ours in (("RedHue", "red_hue"), ("RedSaturation", "red_sat"), ("GreenHue", "green_hue"), ("GreenSaturation", "green_sat"), ("BlueHue", "blue_hue"), ("BlueSaturation", "blue_sat"), ("ShadowTint", "shadow_tint"))}
    if any(cal.values()):
        edits.append({"do": "effect", "type": "calibration", "params": {k: _clip(v) for k, v in cal.items() if v}})
    if par := _parametric(s):
        edits.append({"do": "curves", "luma": par})
        near.append("The region sliders of the tone curve became a point curve")
    new = "ToneCurvePV2012" in d or "ToneCurveName2012" in d
    curve = {ours: q for theirs, ours in (("", "master"), ("Red", "red"), ("Green", "green"), ("Blue", "blue")) if (q := s.points(f"ToneCurve{'PV2012' if new else ''}{theirs}"))}
    if curve:
        edits.append({"do": "curves", **curve})
    elif (c := CURVE_NAMES.get(str(d.get("ToneCurveName2012" if new else "ToneCurveName")))) and "ToneCurvePV2012" not in d:
        edits.append({"do": "curves", "preset": c})
    s.used |= {k for k in d if k.startswith("ToneCurve")}
    grey = s.flag("ConvertToGrayscale") or d.get("Treatment") == "Black & White"
    hsl = {ours: {n: _clip(v) for n, word in (("hue", "Hue"), ("sat", "Saturation"), ("lum", "Luminance")) if (v := s.num(f"{word}Adjustment{theirs}"))} for theirs, ours in HUES.items()}
    mix = {theirs: s.num(f"GrayMixer{theirs}") for theirs in HUES}
    if grey:
        base = {"reds": 45, "yellows": 65, "greens": 42, "cyans": 58, "blues": 20, "magentas": 75}
        shift = {"reds": (mix["Red"] + mix["Orange"]) / 2, "yellows": (mix["Yellow"] + mix["Orange"]) / 2, "greens": mix["Green"], "cyans": mix["Aqua"], "blues": (mix["Blue"] * 2 + mix["Purple"]) / 3, "magentas": (mix["Magenta"] * 2 + mix["Purple"]) / 3}
        edits.append({"do": "black_white", "contrast": 0, **{k: _clip(base[k] + shift[k] * 0.8, -200, 300) for k in base}})
        if any(mix.values()):
            near.append("The black and white mixer has eight colours in Lightroom and six here: orange and purple were shared among their neighbours")
    elif any(hsl.values()):
        edits.append({"do": "hsl", **{k: v for k, v in hsl.items() if v}})
    tone: dict[str, Any] = {}
    for part, hue, sat, lum in (("shadows", "SplitToningShadowHue", "SplitToningShadowSaturation", "ColorGradeShadowLum"), ("midtones", "ColorGradeMidtoneHue", "ColorGradeMidtoneSat", "ColorGradeMidtoneLum"), ("highlights", "SplitToningHighlightHue", "SplitToningHighlightSaturation", "ColorGradeHighlightLum"), ("global", "ColorGradeGlobalHue", "ColorGradeGlobalSat", "ColorGradeGlobalLum")):
        h, a, b = s.num(hue), s.num(sat), s.num(lum)
        if a or b:
            tone[part] = {"hue": h % 360, "sat": _clip(a, 0), **({"lum": _clip(b)} if b else {})}
    blend, bal = s.num("ColorGradeBlending", 50), s.num("SplitToningBalance")
    if tone:
        edits.append({"do": "color_grade", **tone, "blending": _clip(blend, 0), "balance": _clip(bal)})
    sharp, radius, mask = s.num("Sharpness"), s.num("SharpenRadius", 1.0), s.num("SharpenEdgeMasking")
    if sharp:
        edits.append({"do": "sharpen", "amount": _clip(sharp, 0, 150), "radius": _clip(radius, 0.5, 3), "masking": _clip(mask, 0)})
    v, middle, feather, rnd = s.num("PostCropVignetteAmount"), s.num("PostCropVignetteMidpoint", 50), s.num("PostCropVignetteFeather", 50), s.num("PostCropVignetteRoundness")
    if v:
        edits.append({"do": "effect", "type": "vignette", "params": {"amount": _clip(-v / 100 * 0.62, -1, 1), "size": _clip(0.45 * (0.5 + middle / 100), 0, 1.5), "softness": _clip(feather / 50, 0.05, 1.5), "roundness": _clip(0.35 + rnd / 100 * (0.65 if rnd > 0 else 0.35), 0, 1)}})
    g, size, rough = s.num("GrainAmount"), s.num("GrainSize", 25), s.num("GrainFrequency", 50)
    if g:
        edits.append({"do": "effect", "type": "film_grain", "params": {"amount": _clip(g / 100 * 0.7, 0, 1), "size": _clip(1.6 * (0.6 + size / 62.5), 0.6, 10), "roughness": _clip(rough / 100, 0, 1), "fps": 0}})
    return edits, near, _lost(s)


def _lost(s: _Settings) -> list[str]:
    out = []
    for k, v in s.d.items():
        if k in s.used or k in QUIET or k.startswith("Supports") or v in ("", "0", "+0", "0.0", "0.00", "+0.00", "False", "false", "None", [], {}):
            continue
        if k == "Look" and isinstance(v, dict):
            if v.get("Name") not in (None, "", "Adobe Color", "Adobe Standard"):
                out.append(f"profile {v['Name']!r} (its colour table is not in the file; a similar look: catalog kind=\"luts\")")
            continue
        if k == "CameraProfile" and str(v) in ("Adobe Standard", "Embedded", "Default Color"):
            continue
        shown = f"{len(v)}" if isinstance(v, list) else "" if isinstance(v, dict) or str(v).lower() in ("true", "1") else str(v)[:40]
        out.append(f"{WORDS.get(k, k)}{f': {shown}' if shown else ''}")
    crop = s.d.get("HasCrop")
    if str(crop).lower() == "true":
        out.append("crop (crop step)")
    return out


def import_xmp(path: str, name: str | None = None) -> list[dict[str, Any]]:
    p = Path(path).expanduser()
    if p.is_dir():
        files = sorted(f for f in p.rglob("*.xmp") if not f.name.startswith("."))
        if not files:
            raise UserError(f"No .xmp files in {p}")
        if name:
            raise UserError("A folder of presets keeps their own names", "Leave name out, or import one file")
    elif p.is_file():
        files = [p]
    else:
        raise UserError(f"File not found: {p}")
    if files[0].suffix.lower() != ".xmp":
        raise UserError(f"{p.name} is not an .xmp preset", "Old .lrtemplate files: Lightroom converts them to .xmp when it opens them")
    out = []
    for f in files:
        try:
            d = read_xmp(f)
            edits, near, lost = convert(d)
            title = name or str(d.get("Name") or f.stem)
            if not edits:
                raise UserError(f"{f.name} changes nothing that has a counterpart here", f"It sets: {', '.join(lost) or 'nothing'}")
            if key(title) in _taken():
                title += " preset"
            r = save(title, edits, str(d.get("Description") or f"imported from {f.name}"), f.name)
            out.append({**r, "steps": edits, **({"approximate": near} if near else {}), "not_carried_over": lost})
        except UserError as e:
            if len(files) == 1:
                raise
            out.append({"file": f.name, "error": str(e)})
    return out


def _taken() -> set[str]:
    from .presets import PRESETS
    from .schema import STEPS

    return set(PRESETS) | set(STEPS)
