"""Whole looks for a video: what they look like, when to take them, and the steps as batches that run.

The steps are data. The help prints them, the tests run them on a made-up speech, and the picture in the catalogue is made with them, so what is
written here is what comes out.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

D = dict[str, Any]


@dataclass
class Step:
    title: str
    why: str = ""
    calls: list[str] = field(default_factory=list)  # other tools, as text
    ops: list[D] = field(default_factory=list)  # one batch for edit


@dataclass
class Style:
    id: str
    name: str
    desc: str
    tags: str
    look: str
    when: str
    shape: str
    needs: str
    speech: str  # the example the steps are written for; "<speaker>", "<clip 1>" stand for asset ids
    steps: list[Step]
    rules: list[str]
    mistakes: list[str]
    stills: list[str]  # moments of the example that show it
    captions: str = ""


PREPARE = 'project_create(format="{0}") without fps: the timeline takes the rate of the first footage. media_import, media_transcribe, and correct what was misheard: transcript_edit(replace={{...}}).'
LAST = Step(
    "Judge", "Every frame of the first second and of each change of picture, then the words letter by letter.",
    ['view(range=[0, 1], count=12), then a range over every cut and title', "listen()", 'check(platform="tiktok") for a post, "tiktok_ad" for an ad; every warning fixed or meant'],
)  # fmt: skip

STYLES: dict[str, Style] = {}


def _add(s: Style) -> None:
    STYLES[s.id] = s


_add(Style(
    "plate", "Line and Plate", "A person talks: a bold white line and one serif word on a coloured plate stand behind the head, numbers roll, lists open beside the speaker in a window",
    "talking head person speaker selfie recording vertical short reel tiktok explain teach clean calm behind head serif titles",
    "Calm and exact. One bold white line rises word by word as it is said; under it one narrow serif word lands on a plate, the only strong colour in the picture. Both stand behind the head. "
    "Everything else that is said is a small caption beside the face, or under the chin when the face fills the picture. Numbers roll from what people know to what is meant. For a list the speaker shrinks into a window and the items open on their words.",
    "One person explains, tells or teaches. Not for jokes and not for pure screen recordings.", "9:16, 15 to 60 s; also 4:5",
    "One recording of a person who talks. A matte (media_tool remove_background) and the face (detect_faces). Nothing else.",
    "Most people edit for five days. It used to cost 300 euros and now it costs 90. There are only three steps: film, cut, publish. And then you go to sleep.",
    [
        Step("Prepare", PREPARE.format("9:16"), ['media_tool(tool="detect_faces", asset="<speaker>")', 'media_tool(tool="remove_background", asset="<speaker>"): the whole file, once; every later cut and title finds it', '720p footage of a person: help("enlarge") first']),
        Step("Cut", "One shot per thought, each from the first word of a thought to the first word of the next. Second takes, false starts and pauses go.", ops=[
            {"op": "add", "asset": "<speaker>", "src_in": "@Most people -0.08", "src_out": "@It used -0.06", "name": "one"},
            {"op": "add", "asset": "<speaker>", "src_in": "@It used -0.06", "src_out": "@There are -0.06", "name": "two"},
            {"op": "add", "asset": "<speaker>", "src_in": "@There are -0.06", "src_out": "@And then -0.06", "name": "three"},
            {"op": "add", "asset": "<speaker>", "src_in": "@And then -0.06", "name": "four"},
        ]),
        Step("Frame", "The face a little below the middle, so that a title has room above (y 0.53; 0.56 to 0.58 for a selfie whose face fills the picture); where the footage ends above the head, its edge is carried on. A shot that becomes a window needs no room. A slow push in each shot; the size changes from shot to shot by nothing, or by 1.6 times and more (width). A little less colour and a calmer sky, so that white letters stand out and the plate is the only loud thing; before the titles, so that the cut-out person gets it too.", ops=[
            {"op": "frame_face", "clip": ["one", "two", "four"], "y": 0.53, "push": 0.05},
            {"op": "frame_face", "clip": "three", "push": 0.05, "room": False},
            {"op": "add_effect", "clip": ["one", "two", "three", "four"], "effect": "basic_correction", "params": {"saturation": -14, "highlights": -45, "exposure": -0.2}},
        ]),
        Step("One big thing per scene", "The two to four words a person would remember, a number, or a list. The words find their own moments; behind=true puts them behind the head and looks for the place where the head hides no letter.", ops=[
            {"op": "title", "template": "plate", "at": "@edit", "duration": "@It used -0.06", "text": {"top": "edit for", "low": "five days"}, "colors": ["#2E5BFF"], "behind": True},
            {"op": "title", "template": "rolling_number", "at": "@300", "duration": "@There are -0.06", "text": {"from": "300 €", "to": "90 €"}, "colors": ["#2E5BFF"], "position": [0.5, 0.19], "behind": True},
            {"op": "window", "at": "@film -0.4", "until": "@publish.end+0.3", "clip": "three", "place": "top"},
            {"op": "title", "template": "opening_list", "at": "@film", "duration": "@publish.end+0.3", "text": {"items": ["Film", "Cut", "Publish"]}, "colors": ["#2E5BFF"]},
        ]),
        Step("Everything else is small", "Captions leave out the words that a title shows already.", ops=[{"op": "captions", "style": "beside_face"}]),
        Step("The end of a promo", "The last two seconds belong to the name and one thing to do. Said or not: words nobody says come with the one before.", [
            '{"op":"title","template":"plate","at":"@sleep.end+0.1","duration":"end","text":{"top":"Your name","low":"yours.com"},"behind":true}, over the last shot while the person still looks at you; or an end card: catalog(kind="titles", query="end card")',
        ]),
        Step("Sound", "Quiet, and only where something visibly happens. Music 17 dB under the voice: media_tool music_compose, then op music.", ops=[
            {"op": "sound", "name": "click_soft", "at": ["@film", "@cut", "@publish"], "gain_db": -20},
        ]),
        LAST,
    ],
    [
        "One title per scene, one to four words, the strongest first. A scene without a title is a good scene too: the last one here is the calm moment.",
        "One bright colour, the plate; the brand colour if there is one.",
        "No word twice: what stands in a title is not in the captions; they leave it out by themselves.",
        "A device works once. The second rolling number has to mean something, the third is a template.",
        "Every movement explains: a price falls, a list opens. If it only decorates, take it out.",
        "People who want loud captions: captions(style=\"hormozi\", keywords=[...]) instead of beside_face, and then no plate in the same scene.",
    ],
    [
        "The head hides a letter: read \"placed\" in the answer; frame the person lower, or use shorter words.",
        "White words on white clothes or a bright window: move the title, or darken the footage.",
        "Everything big, so nothing is.",
        "The face at 1.2 times its size after a cut: it reads as a mistake. A close selfie keeps one size in all shots; a window between two of them hides the jump.",
        "A zoom that ends in empty space, whooshes on every cut, a second bright colour.",
    ],
    ["@five days.end", "@90.end+0.2", "@cut.end", "@sleep"], "beside_face",
))  # fmt: skip


_add(Style(
    "editorial", "Editorial", "A person talks fast: one huge condensed word per beat in white or red with a softer serif half, black and white inserts, split screens, whips and zooms",
    "talking head person speaker vertical short reel tiktok bold loud fast magazine big words red black white b-roll inserts energetic story",
    "Loud and quick, like a magazine cover that moves. One huge condensed word per beat, white or red, that builds up from its letters, with a small lead-in above or a softer serif half below, stacked in the middle of the picture. "
    "Inserts are black and white; colour is the exception that means something. Sometimes the footage is above and the speaker below. A light print raster, dark corners and grain lie over everything.",
    "Opinions, stories, provocations, with inserts that show what is said. Not for calm teaching, and not when there is no footage for the inserts.", "9:16, 15 to 90 s",
    "One recording of a person who talks, and 3 to 8 short clips or screen recordings that show the very thing that is said.",
    "Nobody tells you this. The first three seconds decide everything. People swipe on silence. So start in the middle, and never say hello.",
    [
        Step("Prepare", PREPARE.format("9:16"), ['media_tool(tool="detect_faces", asset="<speaker>")', "media_view every insert: choose the second in which something moves"]),
        Step("Cut the speaker", "0.14 s inside a sentence, 0.22 s after one, no breaths. The speaker is the spine and never disappears for longer than a few seconds.", ops=[
            {"op": "add", "asset": "<speaker>", "src_in": "@Nobody -0.08", "src_out": "@The first -0.05", "name": "one"},
            {"op": "add", "asset": "<speaker>", "src_in": "@The first -0.05", "src_out": "@People -0.05", "name": "two"},
            {"op": "add", "asset": "<speaker>", "src_in": "@People -0.05", "src_out": "@So start -0.05", "name": "three"},
            {"op": "add", "asset": "<speaker>", "src_in": "@So start -0.05", "name": "four"},
            {"op": "frame_face", "clip": ["one", "four"], "y": 0.4, "push": 0.04},
        ]),
        Step("Inserts", "Each shows its sentence. One as a split screen while the face matters, one full; black and white, moving, 0.8 to 3.5 s.", ops=[
            {"op": "add", "asset": "<clip 1>", "track": "v2", "at": "@The first -0.05", "duration": "@People -0.05", "src_in": 0.4, "name": "insert one"},
            {"op": "layout", "type": "split_v", "clip": ["insert one", "two"], "focus": [[0.5, 0.4], [0.5, 0.3]]},
            {"op": "zoom", "clip": "insert one", "style": "ken_burns", "to": 1.1},
            {"op": "add", "asset": "<clip 2>", "track": "v2", "at": "@People -0.05", "duration": "@So start -0.05", "src_in": 0.4, "fit": "cover", "name": "insert two"},
            {"op": "zoom", "clip": "insert two", "style": "ken_burns", "to": 1.08},
            {"op": "add_effect", "clip": ["insert one", "insert two"], "effect": "black_white", "params": {"contrast": 0.42, "tint": "#EDE6DE", "tint_amount": 0.12}},
        ]),
        Step("One huge word per beat", "The most loaded word of the beat. Under the chin of a face (y 0.67), in the middle of an insert without one (0.5), on the seam of a split screen (0.47); x 0.44 there, because the apps put their buttons on the right. Red once or twice, on the turn.", ops=[
            {"op": "title", "template": "huge_word", "at": "@Nobody", "duration": "@The first -0.05", "text": {"word": "nobody", "soft": "tells you this"}, "position": [0.44, 0.67]},
            {"op": "title", "template": "huge_word", "at": "@The first", "duration": "@People -0.05", "text": {"lead": "the first three", "word": "seconds"}, "position": [0.44, 0.47]},
            {"op": "title", "template": "huge_word", "at": "@People", "duration": "@So start -0.05", "text": {"lead": "people", "word": "swipe", "soft": "on silence"}, "params": {"tone": "accent"}, "position": [0.44, 0.67]},
            {"op": "title", "template": "huge_word", "at": "@So start", "duration": "@and never", "text": {"lead": "start in the", "word": "middle"}, "position": [0.44, 0.67]},
        ]),
        Step("Camera moves between shots", "A whip and a zoom, never the same twice in a row, and plain cuts between them. On the speaker's track: the insert that begins there comes along.", ops=[
            {"op": "transition", "type": "whip_pan", "clip": "two", "duration": 0.25},
            {"op": "transition", "type": "smooth_zoom_in", "clip": "three", "duration": 0.3},
        ]),
        Step("Print over everything", "Light: it is felt, not seen.", ops=[
            {"op": "add_effect", "sequence": True, "effect": "halftone", "params": {"size": 7, "original_color": 1, "contrast": 1.0, "softness": 0.6}, "mix": 0.13},
            {"op": "add_effect", "sequence": True, "effect": "vignette", "params": {"amount": 0.36, "size": 0.85}},
            {"op": "add_effect", "sequence": True, "effect": "film_grain", "params": {"amount": 0.22}},
        ]),
        LAST,
    ],
    [
        "Text is quoted, never paraphrased: the viewer reads what they hear.",
        "One huge word per beat, a stack of at most two of its three parts over a face, nothing in the lowest quarter.",
        "Something changes every 2 to 4 s, and one stretch of 1 to 2 s has only the face.",
        "Black and white is the rule, colour the exception: at most one insert in three.",
        "An insert that only fits the topic is worse than the speaker's face.",
    ],
    [
        "The word stands on the mouth or the chin: position y 0.66 or lower over a speaker.",
        "Every word huge, or every beat red.",
        "Inserts that stand still: give each a slow zoom, and start it where something happens.",
        "Whip, whip, whip.",
        "Halftone so strong that the skin looks dirty: mix 0.15 at most.",
        "No sound: a whoosh that peaks on the whip, music 17 dB under the voice (media_tool music_compose, then op music).",
    ],
    ["@tells", "@seconds.end+0.2", "@swipe.end+0.1", "@middle.end"],
))  # fmt: skip


_add(Style(
    "glass", "Glass", "A voice without a face: every clip floats in a rounded glass frame over its own light, a grid floor runs behind lists, pages with typed text or one giant word",
    "voiceover voice-over narration voice memo podcast no face documentary explainer 16:9 landscape youtube wide frames screen recordings clips",
    "A dark room. Every clip floats in a frame with round corners and a thin glowing edge, over its own blurred light, and the camera goes slowly in. One line of the speech runs below it, and its key word turns over into the accent colour as it is said. "
    "When points are listed, a glowing grid floor runs towards the viewer behind the frame. Between the clips stand pages: a typed question, one giant word, or photo cards.",
    "A voice-over, a voice memo or a podcast part, with clips, screen recordings or pictures but no speaker on screen.", "16:9, 20 s to 3 min",
    'A voice: the person\'s own recording, or media_tool tts (costs their ElevenLabs credits, ask first). Clips or screen recordings, 1.5 to 4 s of each; none yet: record(what="web"), or help("make") for where clips come from.',
    "An idea is not enough. You need three things: a plan, a team, and time. Most people skip the plan. That costs you everything.",
    [
        Step("Prepare", PREPARE.format("16:9") + " The voice decides every time, so it comes first, without its pauses.", ops=[
            {"op": "add_track", "type": "audio", "id": "voice", "bus": "dialogue"},
            {"op": "add", "asset": "<voice>", "track": "voice", "at": 0, "src_in": 0, "src_out": "@everything.end+0.8", "name": "voice"},
        ]),
        Step("An opening page", "The question or the claim, typed while it is said. Six words at most.", ops=[
            {"op": "add", "color": "#08090C", "track": "v1", "at": 0, "duration": "@You need -0.05", "name": "page"},
            {"op": "title", "template": "type_on", "at": 0, "duration": "@You need -0.05", "text": "An idea is not enough.", "colors": ["#CFF3FF", "#F4F6F5", "#08090C"], "scale": 1.25},
        ]),
        Step("Clips behind glass", "One clip per thought, cut on its first word. Behind a list the grid floor first, on the track below; then the frame leaves out its own light.", ops=[
            {"op": "add", "generator": {"type": "grid_floor"}, "track": "v1", "at": "@You need -0.05", "duration": "@Most people -0.05"},
            {"op": "add", "asset": "<clip 1>", "track": "v2", "at": "@You need -0.05", "duration": "@Most people -0.05", "src_in": 0, "name": "clip one"},
            {"op": "add", "asset": "<clip 2>", "track": "v2", "at": "@Most people -0.05", "duration": "@That costs -0.05", "src_in": 0, "name": "clip two"},
            {"op": "glass", "clip": ["clip one", "clip two"], "ratio": 1.6},
        ]),
        Step("One giant word", "For the thing everything leads to, past the middle. The page begins with the cut, like every shot, and hides the captions by itself.", ops=[
            {"op": "title", "template": "huge_word", "at": "@That costs -0.05", "duration": "@everything.end+0.8", "text": {"lead": "that costs you", "word": "everything"}, "params": {"page": True}},
        ]),
        Step("The line below", "keywords turn over on their word: one per sentence, and every point of a list.", ops=[{"op": "captions", "style": "spread", "keywords": ["plan,", "team,", "time."]}]),
        Step("Sound", "Quiet, on what is seen: keys while a page types, a low hit under the giant word. Music 17 dB under the voice: media_tool music_compose, then op music.", ops=[
            {"op": "sound", "name": "hit_deep", "at": "@everything", "gain_db": -16, "align": "peak"},
        ]),
        Step("Photo cards, when people, products or places are listed", "Each lands on its name, straight or turned by 4 degrees, at different heights.", ['{"op":"add","asset":"<picture>","track":"v3","at":"@Ana -0.2","duration":"@next -0.05","size":[340,410],"x":420,"y":400,"rotation":-4,"border":{"width":14,"color":"#F4F1EA"},"anim_in":{"type":"zoom_out","duration":0.2,"params":{"scale":1.1}}}']),
        LAST,
    ],
    [
        "The voice is the clock: every cut on the first sound of a word or a frame before it, never faster or slower speech.",
        "The picture shows what is said at that moment. Two sentences may share one clip, never the same second of it.",
        "Text in a screen recording is readable, or the frame goes closer: glass(ratio=1.6, focus=[x, y]).",
        "One accent colour for key words, the edge light stays cold and thin.",
        "One giant word in a film, two at most.",
    ],
    [
        "Captions over the recording's own text: they stand below the frame.",
        "A page that waits empty for its word: begin the title closer to it.",
        "The same second of a clip twice.",
        "Clips that end before the thought does: the last frame stands still, and everybody sees it.",
    ],
    ["@enough", "@team.end", "@skip.end", "@everything.end+0.2"], "spread",
))  # fmt: skip


def listing() -> list[D]:
    return [{"id": s.id, "name": s.name, "desc": s.desc, "shape": s.shape, "needs": s.needs, "next": f'help("style:{s.id}")', "tags": s.tags} for s in STYLES.values()]


def page(sid: str) -> str:
    """Everything about one style, with the steps as they are given to edit."""
    s = STYLES[sid]
    out = [
        f"STYLE {s.id.upper()}: {s.desc}.", f"LOOKS LIKE: {s.look}", f"TAKE IT WHEN: {s.when} Shape: {s.shape}.", f"NEEDS: {s.needs}",
        f"STEPS, written for this example: \"{s.speech}\" Put in your own words, assets and colours. Times are spoken words (help(\"words\")); start a word within about 0.05 s of a cut.",
    ]  # fmt: skip
    for i, q in enumerate(s.steps, 1):
        out.append(f"{i}. {q.title}. {q.why}".rstrip())
        out += [f"   {c}" for c in q.calls]
        if q.ops:
            out.append("   edit ops=[\n" + ",\n".join("     " + json.dumps(o, ensure_ascii=False) for o in q.ops) + "]")
    out.append("RULES\n" + "\n".join(f"- {r}" for r in s.rules))
    out.append("TYPICAL MISTAKES\n" + "\n".join(f"- {r}" for r in s.mistakes))
    return "\n".join(out)
