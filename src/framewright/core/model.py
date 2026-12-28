"""The project document. Plain JSON on disk, validated here.

Coordinates are canvas pixels with the origin top-left, y down. Times are seconds. Rotation is degrees clockwise.
"Anim" fields accept constants, keyframes or expressions (see anim.py).
"""

from __future__ import annotations

import secrets
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from .errors import UserError

Anim = Any  # number | [x, y] | "50%" | colour | {"kf": [...]} | {"expr": "..."}


def new_id(prefix: str) -> str:
    return f"{prefix}_{secrets.token_hex(4)}"  # with 3 bytes two of 1,000 clips were the same once in 30 projects


class Base(BaseModel):
    model_config = ConfigDict(extra="forbid", validate_assignment=False, populate_by_name=True)


class Effect(Base):
    id: str = Field(default_factory=lambda: new_id("fx"))
    type: str
    params: dict[str, Any] = {}
    enabled: bool = True
    mix: Anim = 1.0
    post: bool = Field(default=False, description="Apply after the clip is placed on the canvas instead of in the clip's own space")
    masks: list[Mask] = []
    start: float | None = Field(default=None, description="Clip-local start; effect is off before it")
    end: float | None = Field(default=None, description="Clip-local end; effect is off after it")


class Mask(Base):
    """A mask in clip space. Positions are fractions of the clip (0..1), so masks survive resizing."""

    id: str = Field(default_factory=lambda: new_id("mk"))
    type: Literal["rect", "ellipse", "path", "linear", "radial", "luma", "color", "asset", "text", "brush", "split", "star", "heart"]
    x: Anim = 0.5
    y: Anim = 0.5
    w: Anim = 0.5
    h: Anim = 0.5
    rotation: Anim = 0.0
    radius: Anim = Field(default=0.0, description="Corner radius for rect, as a fraction of the short side (0..0.5)")
    points: Anim = Field(default=None, description="path: [[x,y],...] or [[x,y,inx,iny,outx,outy],...]; brush: strokes")
    d: str | None = Field(default=None, description="path: SVG path data in 0..1 units")
    smooth: bool = Field(default=False, description="path: smooth curve through the points")
    feather: Anim = Field(default=0.0, description="Softness in canvas px")
    expand: Anim = Field(default=0.0, description="Grow (+) or shrink (-) in canvas px")
    opacity: Anim = 1.0
    invert: bool = False
    mode: Literal["add", "subtract", "intersect", "difference"] = "add"
    asset: str | None = Field(default=None, description="asset: matte video or image id (luma or alpha is used)")
    channel: Literal["auto", "luma", "alpha"] = "auto"
    low: Anim = 0.0
    high: Anim = 1.0
    softness: Anim = 0.1
    color: Anim = None
    tolerance: Anim = 0.15
    text: str | None = None
    font: str | None = None
    track: str | None = Field(default=None, description="Motion-track data id the mask follows")


class Transition(Base):
    type: str = "crossfade"
    duration: float = 0.5
    align: float = Field(default=0.5, ge=0, le=1, description="0.5 = centred on the cut, 0 = starts at the cut, 1 = ends at the cut")
    ease: str = "linear"
    params: dict[str, Any] = {}
    audio: bool = Field(default=True, description="Crossfade the audio over the same time")


class AnimPreset(Base):
    """In / out / loop animation from the library."""

    type: str
    duration: float = 0.5
    ease: str | None = None
    delay: float = 0.0
    params: dict[str, Any] = {}
    unit: Literal["all", "line", "word", "char"] = "all"
    stagger: float | None = Field(default=None, description="Seconds between units; default spreads the units over the duration")
    order: Literal["forward", "backward", "center", "edges", "random"] = "forward"


class Matte(Base):
    clip: str | None = None
    asset: str | None = None
    mode: Literal["auto", "alpha", "luma"] = "auto"  # auto: brightness for black and white mattes, alpha for everything else
    invert: bool = False


class AudioFx(Base):
    id: str = Field(default_factory=lambda: new_id("ax"))
    type: str
    params: dict[str, Any] = {}
    enabled: bool = True
    mix: float = 1.0


class AudioProps(Base):
    gain_db: Anim = 0.0
    pan: Anim = Field(default=0.0, description="-1 left .. 1 right")
    mute: bool = False
    fade_in: float = 0.0
    fade_out: float = 0.0
    fade_curve: Literal["linear", "equal_power", "exp", "log", "s"] = "equal_power"
    lead: float = Field(default=0.0, description="Audio starts this many seconds before the picture (J-cut)")
    tail: float = Field(default=0.0, description="Audio continues this many seconds after the picture (L-cut)")
    pitch: Anim = Field(default=0.0, description="Semitones")
    keep_pitch: bool = Field(default=True, description="Keep pitch when speed changes")
    fx: list[AudioFx] = []
    channel: Literal["stereo", "left", "right", "mono", "swap"] = "stereo"
    stream: int = 0


class Transform(Base):
    x: Anim = "50%"
    y: Anim = "50%"
    scale: Anim = 1.0
    rotation: Anim = 0.0
    anchor: Anim = Field(default=[0.5, 0.5], description="Pivot inside the layer, 0..1")
    rotate_x: Anim = 0.0
    rotate_y: Anim = 0.0
    z: Anim = Field(default=0.0, description="Depth in px; positive is closer")
    perspective: Anim = Field(default=1200.0, description="Camera distance in px")
    skew_x: Anim = 0.0
    skew_y: Anim = 0.0
    flip_h: bool = False
    flip_v: bool = False
    corners: Anim = Field(default=None, description="Corner pin: [[x,y] x4] canvas px, TL TR BR BL")


class Crop(Base):
    left: Anim = 0.0
    top: Anim = 0.0
    right: Anim = 0.0
    bottom: Anim = 0.0


class View(Base):
    """Pan and zoom of the picture inside its own box. Size, corners, border, crop and shadow stay where they are."""

    zoom: Anim = 1.0
    x: Anim = Field(default=0.5, description="Point of the picture shown in the middle of the box, 0..1")
    y: Anim = 0.5
    top: float = Field(default=0.0, ge=0, lt=0.5, description="Share of the picture at its top that stays put at normal size while the rest zooms: a recorded status bar")
    bottom: float = Field(default=0.0, ge=0, lt=0.5, description="The same at the bottom")


class Device(Base):
    """A drawn device around the clip's box. The picture keeps its size and place; everything here lies outside it. Set it with op device."""

    type: Literal["phone", "tablet", "laptop", "browser", "window"] = "phone"
    color: str = Field(default="graphite", description="Metal or body: graphite, black, silver, white, gold, blue, or any colour")
    dark: bool = Field(default=False, description="browser, window: dark bar")
    address: str = Field(default="", description="browser: text in the address field")
    cutout: Literal["none", "island", "hole"] = Field(default="none", description="phone: camera opening in the status bar")
    top: float = Field(default=0.0, ge=0, le=1, description="Screen added above the picture, times its short side")
    bottom: float = Field(default=0.0, ge=0, le=1, description="Screen added below the picture")
    side: float = Field(default=0.0, ge=0, le=1, description="Screen added left and right of the picture")
    status: str = Field(default="", description="Time shown in the added status bar; empty = no status bar drawn")
    home: bool = Field(default=False, description="phone, tablet: draw the bar for the home gesture in the added screen below")
    top_color: Anim = "#FFFFFF"
    bottom_color: Anim = "#FFFFFF"


class Border(Base):
    width: Anim = 0.0
    color: Anim = "#FFFFFF"


class MotionBlur(Base):
    samples: int = Field(default=16, ge=2, le=32)
    shutter: float = Field(default=180.0, ge=1, le=720)


class Background(Base):
    """Fills the canvas behind a clip that does not cover it."""

    type: Literal["blur", "color", "gradient", "asset", "mirror", "edge"] = Field(default="blur", description="edge: the picture goes on past its own border, for plain walls and skies; amount = how much of its rim is used for that, px")
    amount: float = 60
    color: str = "#000000"
    colors: list[str] = []
    angle: float = 90
    dim: float = 0.15
    asset: str | None = None


class Retime(Base):
    """How clip time maps to source time."""

    speed: float = Field(default=1.0, gt=0, le=1000)
    ramp: list[Any] | None = Field(default=None, description="[[clip_time, speed], ...] speed keyframes, integrated into a smooth ramp")
    remap: Anim = Field(default=None, description="Keyframes of source time (seconds) over clip time; overrides speed and ramp")
    reverse: bool = False
    freeze: float | None = Field(default=None, description="Hold this source time (seconds)")
    sampling: Literal["nearest", "blend", "flow"] = Field(default="nearest", description="In-between frames when slowed: nearest, blended, or optical flow")
    loop: bool = False


# --------------------------------------------------------------------------- text


class Stroke(Base):
    color: Anim = "#000000"
    width: Anim = 6.0
    position: Literal["outside", "center", "inside"] = "outside"
    blur: float = 0.0
    dx: float = 0.0
    dy: float = 0.0


class Shadow(Base):
    color: Anim = "#000000A0"
    blur: Anim = 12.0
    dx: Anim = 0.0
    dy: Anim = 6.0
    spread: float = 0.0


class Gradient(Base):
    type: Literal["linear", "radial", "sweep"] = "linear"
    colors: list[str]
    stops: list[float] | None = None
    angle: Anim = Field(default=90.0, description="Degrees; 0 = left to right, 90 = top to bottom")
    center: list[float] = [0.5, 0.5]
    radius: float = 0.7
    per: Literal["block", "line", "char"] = "block"


class TextBox(Base):
    color: Anim = "#000000C0"
    gradient: Gradient | None = None
    pad_x: float = 24
    pad_y: float = 12
    radius: float = 16
    mode: Literal["block", "line", "word"] = "block"
    grow: bool = Field(default=False, description="line: only as long as the words that have arrived")
    stroke: Stroke | None = None
    skew: float = 0
    dx: float = 0
    dy: float = 0


class Span(Base):
    """Style override for part of the text."""

    match: str | None = Field(default=None, description="Style every occurrence of this text")
    start: int | None = None
    end: int | None = None
    color: Anim = None
    gradient: Gradient | None = None
    font: str | None = None
    weight: int | None = None
    italic: bool | None = None
    size: float | None = Field(default=None, description="Multiplier of the base size")
    underline: bool | None = None
    strike: bool | None = None
    highlight: str | None = Field(default=None, description="Marker colour behind the text")
    baseline: float = 0.0
    strokes: list[Stroke] | None = None


class TextSpec(Base):
    text: str = ""
    font: str = "Inter"
    weight: int = 700
    italic: bool = False
    size: Anim = 80.0
    color: Anim = "#FFFFFF"
    gradient: Gradient | None = None
    align: Literal["left", "center", "right", "justify"] = "center"
    line_height: float = 1.12
    letter_spacing: Anim = Field(default=0.0, description="em")
    word_spacing: float = 0.0
    max_width: Anim = Field(default="86%", description="Wrap width: px or % of the canvas; null = no wrapping")
    max_lines: int | None = None
    fit: bool = Field(default=False, description="Shrink the size until the text fits max_width x max_height")
    max_height: Anim = None
    balance: bool = Field(default=True, description="Even out line lengths when wrapping")
    case: Literal["none", "upper", "lower", "title"] = "none"
    strokes: list[Stroke] = []
    shadows: list[Shadow] = []
    glow: Shadow | None = None
    box: TextBox | None = None
    spans: list[Span] = []
    underline: bool = False
    strike: bool = False
    curve: Anim = Field(default=0.0, description="Bend: degrees of arc the line covers, + up, - down")
    path: str | None = Field(default=None, description="SVG path the text follows (canvas px)")
    vertical: bool = False
    extrude: dict[str, Any] | None = Field(default=None, description="Fake 3D depth: {depth, angle, color}")
    features: list[str] = Field(default=[], description='OpenType features, e.g. "tnum", "ss01"')
    counter: dict[str, Any] | None = Field(default=None, description="Animated number: {from, to, duration, decimals, prefix, suffix, ease, sep, point}; {n} in text. roll=true turns the digits like wheels from one value to the other")
    typewriter: dict[str, Any] | None = Field(default=None, description="{cps, cursor, start}")
    texture: str | None = Field(default=None, description="Image/video asset shown through the letters")
    live: dict[str, Any] | None = Field(default=None, description="{} or options {start, drop, track, date_format}: the text updates itself, with {timecode} {frame} {source_timecode} {source_frame} {clip} {file} {date} {time} {elapsed} {remaining} {length} filled in")


# --------------------------------------------------------------------------- captions


class Word(Base):
    t0: float
    t1: float
    text: str
    speaker: str | None = None
    emph: bool = False
    emoji: str | None = None


class CaptionSpec(Base):
    source: Literal["timeline", "words", "cues"] = Field(
        default="timeline", description="timeline: follow the transcripts of the clips under it, so captions stay in sync after any cut"
    )
    tracks: list[str] | None = Field(default=None, description="Only follow speech on these tracks")
    words: list[Word] = []
    cues: list[Word] = []
    lang: str | None = Field(default=None, description="Use this translated transcript")
    style: str = "clean"
    overrides: dict[str, Any] = Field(default={}, description="Any caption style field")
    max_words: int | None = None
    max_chars: int | None = None
    max_lines: int | None = None
    min_gap: float = Field(default=0.6, description="A pause longer than this starts a new page")
    keywords: list[str] = Field(default=[], description="Words or phrases to emphasise")
    keep: list[str] = Field(default=[], description="Phrases that stay together on one page")
    breaks: list[float] = Field(default=[], description="Sequence times where a new page starts")
    speaker_colors: dict[str, str] = {}
    hide: list[list[float]] = Field(default=[], description="[[start, end], ...] sequence times where captions are hidden")
    censor: list[str] = []


# --------------------------------------------------------------------------- shapes and others


class PathOp(Base):
    """Changes the outline of a shape. Operators run in order, each on the result of the one before."""

    type: Literal["union", "subtract", "intersect", "exclude", "offset", "round", "pucker_bloat", "zigzag", "twist", "morph"]
    enabled: bool = True
    amount: Anim = Field(default=None, description="offset px (- shrinks); round: radius px; pucker_bloat -100..100; zigzag: height px; twist: degrees; morph 0..1")
    shape: ShapeSpec | None = Field(default=None, description="union, subtract, intersect, exclude, morph: the second shape; w and h default to the first one's")
    x: Anim = Field(default=0.0, description="Second shape: px from the centre of the first")
    y: Anim = 0.0
    rotation: Anim = 0.0
    scale: Anim = 1.0
    ridges: Anim = Field(default=4, description="zigzag: steps between two corners")
    smooth: bool = Field(default=False, description="zigzag: waves instead of points")
    join: Literal["miter", "round", "bevel"] = Field(default="round", description="offset: corners")


class ShapeSpec(Base):
    shape: Literal[
        "rect", "ellipse", "polygon", "star", "line", "arrow", "path", "heart", "triangle", "ring", "arc", "pie", "bubble", "cross",
        "check", "bracket", "underline", "circle_mark", "progress_bar", "progress_ring", "grid", "burst",
    ] = "rect"  # fmt: skip
    w: Anim = 400.0
    h: Anim = 200.0
    fill: Anim = "#FFFFFF"
    gradient: Gradient | None = None
    stroke: Anim = None
    stroke_width: Anim = 0.0
    radius: Anim = 0.0
    sides: Anim = 5
    inner: Anim = Field(default=0.5, description="Star/ring inner radius ratio")
    d: str | dict[str, Any] | None = Field(default=None, description="SVG path data (px); keyframes of path data morph")
    points: list[list[float]] | dict[str, Any] | None = Field(default=None, description="line/arrow/path points in px relative to the shape box; keyframes morph")
    operators: list[PathOp] = Field(default=[], description="Shape operators in order: merge with other shapes, offset, round, pucker_bloat, zigzag, twist, morph")
    trim: Anim = Field(default=[0.0, 1.0], description="Draw only this part of the outline [from, to]")
    trim_offset: Anim = 0.0
    dash: list[float] | None = None
    dash_offset: Anim = 0.0
    cap: Literal["butt", "round", "square"] = "round"
    join: Literal["miter", "round", "bevel"] = "round"
    head: float = Field(default=4.0, description="Arrow head size, times the stroke width")
    progress: Anim = 1.0
    start_angle: Anim = -90.0
    sweep: Anim = 360.0
    sketch: float = Field(default=0.0, description="Hand-drawn wobble amount (px)")
    repeat: dict[str, Any] | None = Field(default=None, description="Repeater: {count, dx, dy, rotation, scale, opacity}")
    wiggle: dict[str, Any] | None = Field(default=None, description="Wiggle path: {amount, detail, speed}")
    shadows: list[Shadow] = []

    @model_validator(mode="before")
    @classmethod
    def _second_size(cls, d: Any) -> Any:
        """A second shape without a size takes the first one's."""
        if isinstance(d, dict) and d.get("operators"):
            size = {k: d.get(k, cls.model_fields[k].default) for k in ("w", "h")}
            d = {**d, "operators": [{**o, "shape": {**size, **({"shape": o["shape"]} if isinstance(o["shape"], str) else o["shape"])}} if isinstance(o, dict) and isinstance(o.get("shape"), (dict, str)) else o for o in d["operators"]]}
        return d


class ChartSpec(Base):
    """A chart that keeps its data. Everything drawn is worked out from the rows at every frame, so the picture cannot differ from the numbers."""

    type: Literal["bar", "column", "line", "area", "donut", "progress", "number", "table", "race"] = "bar"
    title: str = ""
    note: str = Field(default="", description="Smaller line under the title")
    source: str = Field(default="", description="Small print at the foot: where the numbers come from")
    columns: list[str] = Field(default=[], description="Names of the columns; the first one names the rows")
    rows: list[list[Any]] = Field(default=[], description="One list per row: its name, then a number (or null) per column")
    formats: dict[str, dict[str, Any]] = Field(default={}, description="What the data itself says about a column: {column: {decimals, money, percent, unit}}")
    format: dict[str, Any] = Field(default={}, description='How numbers are written: {"money":"RON","decimals":2}, {"percent":true}, {"unit":"km"}, or one of these per column: {"revenue":{"money":"EUR"}}')
    file: dict[str, Any] | None = Field(default=None, description="Where the rows came from: {path, label, values, last, decimal}; op update_charts reads it again")
    words: dict[str, str] = Field(default={}, description="Shown instead of what the data says: row and column names in another language")
    lang: str = Field(default="en", description="Language of numbers and dates: 1.299,50 (ro) or 1,299.50 (en)")
    compact: bool | None = Field(default=None, description="Short large numbers: 12,9 mii, 3.4M; null = only where the full number has no room")
    sort: Literal["none", "desc", "asc"] = "none"
    top: int | None = Field(default=None, ge=1, description="Only the largest N; a donut adds the rest as one part")
    highlight: str | int | None = Field(default=None, description="The row or column that matters: its name, its number (0 = first, -1 = last), max, min, first or last. The others go grey")
    goal: float | None = Field(default=None, description="Target: a line across the chart, or 100 % of a progress bar")
    goal_label: str = ""
    base: float | None = Field(default=None, description="line: where the axis starts. Bars, columns and areas always start at zero")
    stacked: bool = False
    previous: float | None = Field(default=None, description="number: what the change is measured against; default the row before the last")
    versus: str = Field(default="", description="number: words after the change, e.g. vs last week")
    good: Literal["up", "down", "none"] | dict[str, Literal["up", "down", "none"]] = Field(default="none", description='Which direction of change is good news, green or red; per figure: {"orders":"up","returns":"down"}')
    ring: bool = Field(default=False, description="progress: a ring instead of a bar")
    colors: list[str] = Field(default=[], description="First the main colour, then one per further series")
    theme: Literal["dark", "light"] = "dark"
    panel: str | None = Field(default=None, description="Colour of the card behind the chart; null = none")
    ground: str | None = Field(default=None, description="Without a card: the colour the chart stands on, for contrast")
    font: str = "Inter"
    head_font: str | None = None
    text_scale: float = Field(default=1.0, gt=0.3, le=3)
    intro: float = Field(default=1.4, ge=0, le=20, description="Seconds the chart takes to draw itself; 0 = there at once")


class SlideSpec(Base):
    """A slide of text that lays itself out: sizes, line breaks and gaps are worked out from the words and the room, in every shape."""

    layout: Literal["title", "points", "text", "quote", "number", "compare", "agenda"] = "points"
    heading: str = Field(default="", description="*word* shows a word in the main colour, in every text of a slide")
    kicker: str = Field(default="", description="Small line above the heading")
    text: str = Field(default="", description="title: the line under it; text: the paragraph; quote: the quotation; number: what the number means")
    number: str = ""
    author: str = ""
    items: list[Any] = Field(default=[], description='points: "text" or ["Title", "detail"]; agenda: ["09:00", "Opening"]')
    columns: list[dict[str, Any]] = Field(default=[], description='compare: [{"heading":"Before","items":[...]}, {"heading":"After","items":[...]}]')
    numbered: bool = False
    page: str = Field(default="", description="Small, bottom right, e.g. 2/5")
    reveal: list[float] = Field(default=[], description="Clip seconds at which the items appear one after the other; empty = together")
    colors: list[str] = Field(default=[], description="Main colour")
    theme: Literal["dark", "light"] = "dark"
    ground: str | None = Field(default="#101114", description="Colour behind the text, with alpha over footage; null = none")
    font: str = "Inter"
    head_font: str | None = None
    align: Literal["left", "center"] = "left"
    text_scale: float = Field(default=1.0, gt=0.3, le=3)
    intro: float = Field(default=0.9, ge=0, le=20)


class Side(Base):
    """One of the two pictures of a comparison."""

    asset: str = Field(description="Picture or video")
    src_in: float = Field(default=0.0, description="Source time shown at the clip's first frame")
    label: str = ""


class CompareSpec(Base):
    """Two pictures of the same thing, laid over each other point by point. One clip draws both, the divider, its handle and the labels, so they cannot run apart."""

    before: Side
    after: Side
    style: Literal["slide", "side", "cross"] = Field(default="slide", description="slide: a divider wipes from one to the other; side: next to or above each other; cross: one fades into the other")
    motion: Literal["sweep", "reveal", "loop", "still"] = Field(default="sweep", description="sweep: before, over to after, back to the middle; reveal: before to after, once; loop: there and back without end; still: the divider rests in the middle")
    position: Anim = Field(default=None, description="Where the divider is, 0..1, instead of motion: 1 = all before, 0 = all after")
    upright: bool | None = Field(default=None, description="true: the divider stands and moves sideways, or the pictures stand next to each other; false: it lies, or they are stacked; null = by the shape (side only)")
    warp: list[list[float]] | None = Field(default=None, description="Where a point of the before picture lies in the after picture: 3x3, both in 0..1")
    area: list[float] = Field(default=[0.0, 0.0, 1.0, 1.0], description="Part of the before picture that both show: left, top, right, bottom")
    focus: list[float] = Field(default=[0.5, 0.5], description="Point of the picture that stays in view when the shape crops it")
    line: float = Field(default=7.0, ge=0, le=80, description="Width of the divider, px on a 1080 canvas; 0 = none")
    line_color: str = "#FFFFFF"
    handle: bool = True
    colors: list[str] = Field(default=["#101114E0", "#FFFFFF"], description="Grounds of the two labels")
    font: str = "Inter"
    label_size: float = Field(default=46.0, gt=8, le=300)
    gap: float = Field(default=16.0, ge=0, description="side: space between the two")


class GeneratorSpec(Base):
    type: str = Field(description="Generator id from the catalog, or 'glsl' with code")
    params: dict[str, Any] = {}
    code: str | None = Field(default=None, description="GLSL: vec4 generate(vec2 uv)")


class HtmlSpec(Base):
    html: str | None = None
    path: str | None = None
    url: str | None = None
    width: int | None = None
    height: int | None = None
    fps: float | None = None
    transparent: bool = True
    vars: dict[str, Any] = {}
    scene: dict[str, Any] | None = Field(default=None, description="A 3D scene, see op scene3d")
    lottie: dict[str, Any] | None = Field(default=None, description="A Lottie file: {path, text: {layer: words}, colors: {colour or layer: colour}}, see op lottie")

    @model_validator(mode="after")
    def _local(self) -> HtmlSpec:
        if self.url and self.url.startswith(("/", "~/")):  # a file on this Mac, given as url
            self.path, self.url = str(Path(self.url).expanduser()), None
        return self


class Tie(Base):
    """A moment that belongs to a spoken word and goes where the word goes."""

    at: str = Field(description='The word, e.g. "@publish", "@publish#2.end+0.2"')
    near: str = Field(default="", description="The words before | after it, to know it again among several")


class Drawn(Base):
    """One piece of a clip that was cut. A chart, a slide, a comparison, typed text or a loop goes on in it instead of beginning again."""

    gone: float = Field(description="Seconds of the drawing that lie before this piece")
    whole: float = Field(description="Length of the clip before it was cut")
    of: str = Field(description="The clip it was cut from, whose random pattern it keeps")


ClipKind = Literal[
    "video", "image", "audio", "text", "captions", "shape", "solid", "gradient", "adjustment", "sequence", "generator", "html", "svg", "null", "chart", "compare", "slide",
]  # fmt: skip


class Clip(Base):
    id: str = Field(default_factory=lambda: new_id("c"))
    kind: ClipKind
    name: str | None = None
    start: float = 0.0
    duration: float = 3.0
    drawn: Drawn | None = Field(default=None, description="Set by a cut: where in its drawing this piece begins. null: at the beginning")
    enabled: bool = True
    note: str | None = None
    label: str | None = None
    group: str | None = Field(default=None, description="Clips with the same group move together")
    ties: dict[str, Tie] = Field(default={}, description="start, end or a field that is tied to a spoken word; set by giving a time as \"@word\"")

    asset: str | None = None
    sequence: str | None = None
    src_in: float = Field(default=0.0, description="Source time shown at the clip's first frame")
    retime: Retime = Field(default_factory=Retime)

    fit: Literal["contain", "cover", "fill", "none"] = "contain"
    size: Anim = Field(default=None, description="Explicit [w, h] px before scale (null keeps aspect: [w, null])")
    transform: Transform = Field(default_factory=Transform)
    crop: Crop = Field(default_factory=Crop)
    view: View | None = Field(default=None, description="Zoom inside the clip's own box: {zoom, x, y}; op zoom sets it for clips in a window")
    radius: Anim = Field(default=0.0, description="Corner radius px")
    border: Border | None = None
    device: Device | None = Field(default=None, description="Drawn phone, tablet, laptop, browser or window around the picture, see op device")
    opacity: Anim = 1.0
    blend: str = "normal"
    background: Background | None = None
    masks: list[Mask] = []
    effects: list[Effect] = []
    matte: Matte | None = None
    motion_blur: MotionBlur | None = None
    parent: str | None = Field(default=None, description="Clip whose transform this one inherits")
    follow: dict[str, Any] | None = Field(default=None, description="Follow motion-track data: {track, offset, scale, rotation, smooth}, or a fixed point of another clip's picture: {clip, point: [x, y] 0..1}. inside=true hides it while that point is outside the visible part, zoom=true lets it grow with the picture")
    beside: str | None = Field(default=None, description="Recording this camera picture runs in step with, set by op facecam: cuts, trims and speed of that clip are made here too. null lets it go")
    shot: str | None = Field(default=None, description="Clip this overlay belongs to: slides, pushes and other moving transitions take it along. Unset: an overlay that lies within one shot belongs to it. \"none\": it stays in place")

    anim_in: AnimPreset | None = None
    anim_out: AnimPreset | None = None
    anim_loop: AnimPreset | None = None
    transition_in: Transition | None = Field(default=None, description="Transition from the previous clip on the track (or from nothing)")
    transition_out: Transition | None = Field(default=None, description="Transition to nothing at the end")

    audio: AudioProps = Field(default_factory=AudioProps)
    text: TextSpec | None = None
    captions: CaptionSpec | None = None
    shape: ShapeSpec | None = None
    color: Anim = Field(default=None, description="Solid colour")
    gradient: Gradient | None = None
    generator: GeneratorSpec | None = None
    html: HtmlSpec | None = None
    chart: ChartSpec | None = None
    compare: CompareSpec | None = None
    slide: SlideSpec | None = None
    made: dict[str, Any] | None = Field(default=None, description="On one clip of a designed title: how op title made the group, so that it can be made again with other words")

    @property
    def end(self) -> float:
        return self.start + self.duration

    def files(self) -> list[str]:
        """Ids of all media this clip shows or plays, also as a mask, a matte, one side of a comparison or a picture in a 3D scene."""
        two = [self.compare.before.asset, self.compare.after.asset] if self.compare else []
        s = self.html.scene if self.html and self.html.scene else {}
        scene = [v for v in (s.get("environment"), *(o.get("image") for o in s.get("objects") or [])) if isinstance(v, str) and "/" not in v]
        return [q for q in (self.asset, *two, self.matte.asset if self.matte else None, *(m.asset for m in self.masks), self.text.texture if self.text else None, *scene) if q]

    @model_validator(mode="after")
    def _defaults(self) -> Clip:
        if self.kind == "text" and self.text is None:
            self.text = TextSpec()
        if self.kind == "captions" and self.captions is None:
            self.captions = CaptionSpec()
        if self.kind == "shape" and self.shape is None:
            self.shape = ShapeSpec()
        if self.kind == "compare" and self.compare is None:
            raise ValueError("a comparison needs before and after, see op before_after")
        if self.kind == "slide" and self.slide is None:
            self.slide = SlideSpec()
        if self.kind == "chart" and self.chart is None:
            self.chart = ChartSpec()
        if self.kind == "solid" and self.color is None:
            self.color = "#000000"
        return self


class Track(Base):
    id: str = Field(default_factory=lambda: new_id("t"))
    type: Literal["video", "audio"] = "video"
    name: str = ""
    muted: bool = False
    hidden: bool = False
    solo: bool = False
    locked: bool = False
    opacity: Anim = 1.0
    blend: str = "normal"
    effects: list[Effect] = []
    gain_db: Anim = 0.0
    pan: Anim = 0.0
    audio_fx: list[AudioFx] = []
    bus: str | None = Field(default=None, description="Send to this audio bus (dialogue, music, sfx, ...)")
    sends: dict[str, Anim] = Field(default={}, description="Also send a copy to other buses at a level in dB, for a shared reverb or echo: {\"room\": -12}")
    surround: str | dict[str, Any] | None = Field(default=None, description="Place in a 5.1 mix: voice, music, effects, ambience, front, rear or {x, y}; default by bus")
    pinned: bool = Field(default=False, description="Ignore the sequence camera (for captions, logos, UI)")
    duck: dict[str, Any] | None = Field(
        default=None, description="Auto-duck under other tracks: {under: [track ids or bus names], target_db (measured distance under the voice) or amount_db (fixed), attack, release, threshold_db}"
    )
    clips: list[Clip] = []


class Bus(Base):
    name: str
    gain_db: Anim = 0.0
    fx: list[AudioFx] = []
    mute: bool = False


class Marker(Base):
    id: str = Field(default_factory=lambda: new_id("m"))
    t: float
    duration: float = 0.0
    name: str = ""
    color: str = "#0A84FF"
    kind: Literal["marker", "chapter", "beat", "todo", "comment"] = "marker"
    note: str = ""
    tie: Tie | None = None


class Camera(Base):
    """A 2D/2.5D camera over the whole sequence. Clips with z move with parallax."""

    x: Anim = Field(default="50%", description="Canvas point the camera looks at")
    y: Anim = "50%"
    zoom: Anim = 1.0
    rotation: Anim = 0.0
    shake: Anim = Field(default=0.0, description="Handheld shake amount in px")
    motion_blur: MotionBlur | None = None
    rotate_x: Anim = Field(default=0.0, description="Tilt in degrees: the whole scene turns as one, above 0 it is seen from higher up")
    rotate_y: Anim = Field(default=0.0, description="Orbit in degrees, above 0 the scene is seen from the left")
    depth: bool = Field(default=False, description="One shared space for all layers: transform.z gives parallax when the camera moves. Always on with rotate_x or rotate_y")
    perspective: Anim = Field(default=1200.0, description="Distance of the camera in px, for depth and focus; smaller = stronger perspective")
    aperture: Anim = Field(default=0.0, description="Depth of field: px of blur for every 1000 px away from the focus; 0 = everything sharp, 40 = strong")
    focus: Anim = Field(default=0.0, description="The transform.z that is sharp")

    def deep(self) -> bool:
        return self.depth or self.rotate_x != 0 or self.rotate_y != 0


class Sequence(Base):
    @field_validator("fps")
    @classmethod
    def _exact_rate(cls, v: float) -> float:
        """29.97 means 30000/1001."""
        if not 1 <= v <= 240:
            raise ValueError("fps must be between 1 and 240")
        n = round(v * 1.001)
        return n / 1.001 if abs(v - n / 1.001) < 0.004 and abs(v - round(v)) > 1e-6 else v

    id: str = Field(default_factory=lambda: new_id("s"))
    name: str = "Main"
    width: int = 1920
    height: int = 1080
    fps: float = 30.0
    own_rate: bool = Field(default=True, description="false: nobody chose fps, so the first footage on the timeline decides it")
    background: str = "#000000"
    duration: float | None = Field(default=None, description="Fixed length; null = end of the last clip")
    tracks: list[Track] = []
    markers: list[Marker] = []
    buses: list[Bus] = []
    master_fx: list[AudioFx] = []
    master_gain_db: Anim = 0.0
    loudness: float | None = Field(default=-14.0, description="Integrated LUFS the export is normalised to; null = leave as mixed")
    true_peak: float = -1.0
    effects: list[Effect] = Field(default=[], description="Effects over the whole picture")
    camera: Camera | None = None
    loops: bool = Field(default=False, description="Made to repeat: check measures whether the last frame leads into the first")
    version_of: dict[str, Any] | None = Field(default=None, description="Set on a language version: the sequence it was made from, its language and its texts")

    def end(self) -> float:
        if self.duration:
            return self.duration
        return max((c.end for t in self.tracks for c in t.clips if c.enabled), default=0.0)

    def find(self, clip_id: str) -> tuple[Track, Clip] | None:
        for t in self.tracks:
            for c in t.clips:
                if c.id == clip_id:
                    return t, c
        return None


class Cover(Base):
    """A place in a recording or picture that must not be seen. It is part of the media: every clip that shows the media shows the cover,
    under all zooms, devices, cuts and speeds. Apart from faces nothing of what is below goes into it, so it cannot be undone."""

    id: str = Field(default_factory=lambda: new_id("pv"))
    what: str = Field(default="place", description="email, phone, card, iban, id, key, address, name, word, face, or place = given by hand")
    hint: str = Field(default="", description="First letters of what is below, to know it again")
    style: Literal["blur", "pixels", "bar", "text"] = "blur"
    color: str | None = Field(default=None, description="bar: its colour; null = the colour of the page around it")
    ink: str = Field(default="#404040", description="Colour of the letters below, for blur, pixels and text")
    even: bool = Field(default=True, description="The page around it has one colour")
    say: str = Field(default="", description="text: the invented words")
    size: float = Field(default=0.0, description="text: size of the invented letters as a share of the picture's height; 0 = by the place")
    paths: list[list[list[float]]] = Field(default=[], description="Pieces of [[t, x0, y0, x1, y1], ...]: source seconds and shares of the picture")
    sure: bool = True


class Asset(Base):
    id: str = Field(default_factory=lambda: new_id("a"))
    kind: Literal["video", "image", "audio", "svg", "matte", "lut", "font", "data", "psd", "lottie"]
    path: str
    name: str = ""
    duration: float = 0.0
    width: int = 0
    height: int = 0
    fps: float = 0.0
    has_audio: bool = False
    has_alpha: bool = False
    rotation: int = 0
    size_bytes: int = 0
    mtime: float = 0.0
    info: dict[str, Any] = {}
    color: dict[str, Any] = Field(default={}, description="Input colour handling: {space: auto|rec709|srgb|slog3|vlog|logc3|logc4|clog3|applelog|flog2|dlog|hlg|pq}")
    interpret: dict[str, Any] = Field(default={}, description="How to read the file when its own label is wrong: {fps, alpha: straight|premultiplied|ignore, pixel_aspect}")
    tags: list[str] = []
    note: str = ""
    derived_from: str | None = None
    same_view: bool | None = Field(default=None, description="Made from derived_from: whether everything in it is at the same place at the same time, so that covers hold for both files")
    moment: float | None = Field(default=None, description="A picture taken out of the film derived_from at this second")
    take_of: str | None = Field(default=None, description="The recording or still that this one is a newer take of")
    drawn: list[str] = Field(default=[], description="Covers of derived_from that are part of this file's picture, because it was made from the covered one")
    source_url: str | None = None
    licence: str | None = None
    covers: list[Cover] = Field(default=[], description="Private places that are covered wherever this media shows, see media_tool hide_private and op cover")
    private: dict[str, Any] = Field(default={}, description="What was looked for when it was last searched for private data")


VIDEO_FONT = "TikTok Sans"  # what words in a new video are set in when nobody chooses


class Project(Base):
    version: int = 1
    id: str
    name: str
    created: str = ""
    active: str = ""
    kind: Literal["video", "photo"] = "video"
    assets: dict[str, Asset] = {}
    sequences: dict[str, Sequence] = {}
    tracks_data: dict[str, dict[str, Any]] = Field(default={}, description="Motion-tracking results by id")
    brand: dict[str, Any] = Field(default={}, description="Brand kit: colors, fonts, logo asset, caption style")
    font: str | None = Field(default=None, description="The font of words nobody chose one for. New videos: TikTok Sans; none: Inter. Fonts of the brand kit go first")
    notes: str = ""

    def words_font(self) -> str | None:
        """The font of plain words: that of the brand kit, else the one new videos start with. None in projects that are older than this choice."""
        kit = self.brand.get("fonts") if self.font and self.brand else None
        kit = {"body": kit} if isinstance(kit, str) else {"body": kit[-1]} if isinstance(kit, (list, tuple)) and kit else kit if isinstance(kit, dict) else {}
        own = next((kit[k] for k in ("body", "text", "secondary", "heading", "display", "title") if kit.get(k)), None)
        return str(own.get("family")) if isinstance(own, dict) and own.get("family") else own if isinstance(own, str) else self.font

    def seq(self, sid: str | None = None) -> Sequence:
        key = sid or self.active
        if key in self.sequences:
            return self.sequences[key]
        for s in self.sequences.values():
            if s.name == key:
                return s
        raise UserError(f"No sequence {key!r}", f"Sequences: {', '.join(f'{s.id} ({s.name})' for s in self.sequences.values())}")

    def asset(self, aid: str) -> Asset:
        if aid in self.assets:
            return self.assets[aid]
        for a in self.assets.values():
            if a.name == aid:
                return a
        near = ", ".join(f"{a.id} ({a.name})" for a in list(self.assets.values())[:20])
        raise UserError(f"No asset {aid!r}", f"Import it with media_import. Known assets: {near or 'none'}")


Effect.model_rebuild()
PathOp.model_rebuild()
Clip.model_rebuild()


def explain(e: ValidationError) -> str:
    """Short validation message an agent can act on."""
    out = []
    for err in e.errors()[:6]:
        loc = ".".join(str(p) for p in err["loc"])
        msg = err["msg"]
        if err["type"] == "extra_forbidden":
            msg = "unknown field"
        out.append(f"{loc}: {msg}" + (f" (got {err['input']!r})" if err["type"] != "extra_forbidden" and len(repr(err["input"])) < 80 else ""))
    return "; ".join(out)


def fields_of(cls: type[BaseModel]) -> str:
    return ", ".join(cls.model_fields)
