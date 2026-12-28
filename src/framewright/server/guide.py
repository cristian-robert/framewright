"""help(topic): what an agent needs to know, in small pieces."""

from __future__ import annotations

import re
import unicodedata

from ..core.errors import UserError
from ..library.video_styles import STYLES

START = """FRAMEWRIGHT IN ONE PAGE
1. project_create(name, format) -> project id. Pass it to every call.
2. media_import(paths). Files stay where they are. No footage yet of the app or site? record(what="web"|"ios") films it.
3. Look before cutting: media_view (contact sheets), media_transcribe (speech with word times), media_tool describe_shots / scene_detect / beat_detect. For many files: media_view with several assets.
4. edit(project, ops=[...]): one atomic, undoable batch. Later ops may use "$0", "$1" for clips made by earlier ops. The reply lists exactly what changed. show=[times] returns frames right away.
   Slow tools (upscale, denoise_video, inpaint): cut first, then media_tool(used_only=true) and op replace, which keeps the source position.
   Clips made by AI are mostly 720p at 24 fps. Leave the project at the 24 fps it takes from them, play 30 fps recordings beside them at speed 0.8, and enlarge people with SeedVR2, not with upscale: help("enlarge").
5. Judge: view(times or range+count) for the picture, listen() for the sound, check() for mistakes. Fix. Repeat. This is where quality comes from; one pass is never enough. Names, addresses or numbers of real people in a recording: help("private").
6. export(preset). export_still for images. viewer() gives the person a live page; viewer(project) tells what they point at there and which notes they left ("this one is too small").

A NEW VIDEO: help("make") says what can be made from what there is, and what has to come from elsewhere; help("styles") has whole looks as steps that run.
THE JOB: help("app store"), help("carousel"), help("shorts from a call"), help("weekly numbers"), help("game trailer"), help("ad in all formats"), help("client changes"), help("before after"), help("app demo"): say it in your own words and get a recipe of a few lines. help("recipes") names them all.

THE TIMELINE
- Tracks stack: later video tracks draw on top. v1 "Main" holds the story, v2+ overlays, titles, b-roll. Audio tracks carry a bus: dialogue, music, sfx.
- A video clip carries its own sound. J/L cuts: set audio.lead / audio.tail. detach_audio only when you must cut sound separately.
- Sound put in with replace_audio stays linked: trim, split, roll, slip and speed on the picture carry it along.
- Clips on one track never overlap. A transition uses unused source around the cut and does not change the length.
- The lowest video track in use is the main track; colours, gradients or patterns under the shots are a backdrop, and the track of the shots leads. When a clip there gets shorter, longer or is removed with ripple=true, later clips on every track follow, so all stays in sync. A change on an overlay or sound track moves nothing else (ripple=true: later clips of that track). Voices are never shortened by this; a warning says when one had to wait. What follows a clip (taps, pointer, labels) is cut, moved and removed with it.
- Voice-over or talking video: give times as spoken words, "at":"@publish" (help("words")); those edits follow the voice when it changes.
- Captions with source "timeline" are computed from transcripts through the cuts: cut freely, they stay right.
- Real 3D (extruded text, shapes, .glb models, lights, a moving camera): op scene3d.
- Coordinates: canvas px, origin top-left, y down; "50%" works. x,y = where the clip's anchor (centre by default) sits. scale 1 = fitted size.
- Relative to what is there: "scale":"+20%", "size":"x1.5", "x":"+40px", "gain_db":"-6 dB". Give clips names (name="logo"): they work as clip= in every version, and edit(sequence="all") changes all versions at once.
- Any number or colour can be animated: {"kf": [[t, value, ease], ...]} in clip seconds, {"from":a,"to":b,"ease":..}, or {"expr":"value + wiggle(2,10)","value":540}.
- Selectors for clip: id, name, [ids], "all", "main" (the main track), "last", "track:v2", "kind:text", "at:3.5", "asset:a_1", "name:logo", comma = and.

FIND THINGS: catalog(kind) for effects, transitions, generators, luts, animations, caption_styles, titles, video_styles, fonts, audio_effects, sfx, music_styles, media_tools, export_presets. Use query="..." and preview=true. id="..." shows parameters.
MORE HELP: help("make"), help("styles"), help("ops") (all operations by task), help("op:<name>"), help("recipes"), help("taste"), help("clip_fields"), help("animation"), help("text"), help("charts"), help("slides"), help("compare"), help("captions"), help("languages"), help("colour"), help("audio"), help("masks"), help("tracking"), help("html"), help("glsl"), help("record"), help("private"), help("words"), help("enlarge"), help("photo"), help("store") for app stores, icons and listings, help("sizes"), help("export"), help("troubleshooting")."""

TASTE = """CRAFT RULES (what separates an edit from an assembly)
Story first
- Know the one sentence the viewer should leave with. Cut everything that does not serve it.
- Open on the strongest moment. Short form: something happening, readable or audible within the first second; no logo intro, no "hi guys".
- Cut on action, on a look, at the end of a thought, or on the beat. Not in the middle of a word; leave 2-4 frames of air before speech.
- Talking video: remove silences and false starts (remove_silence keep 0.1-0.15, remove_fillers), then hide jump cuts with b-roll, a clear step closer (auto_zoom) or nothing at all.
- Every cut has a reason you can name: a new thought, a place, a proof, a breath. No reason, no cut.
Rhythm
- Vary shot length. Around 1.5-3 s per shot for short form, 3-6 s for explainers, longer when the picture earns it.
- Beats: beat_sync on every 2nd or 4th beat; every single beat is exhausting. Put the biggest visual change on the drop.
- One calm moment of 1-2 s in which only the person or the picture is there, and one big moment past the middle. Everything loud is nothing loud.
Transitions
- The straight cut is the default. Use one family of transitions per video, never the same move or entrance twice in a row, only where place, time or energy changes. 0.2-0.5 s for whips and zooms, 0.5-1 s for dissolves. Pair movement with a whoosh that peaks on the cut.
Text
- A graphic draws what is said: the price falls, the list opens, the button is pressed. A label that repeats the word is the last choice.
- An element belongs to its word: it has arrived when the word is said or up to 2 frames before, never after. "at":"@word" with an entrance starts too late by the length of the entrance: "@word -0.3". Titles plate, huge_word, rolling_number and opening_list do this by themselves.
- One idea on screen at a time, on screen long enough to read twice (about 3 words per second, never under 0.8 s).
- Words nobody chose a font for are TikTok Sans in a video (Inter in a photo project); fonts of the brand kit go first: project_history(action="brand"). Two typefaces at most, clear size steps (about 1 : 0.6 : 0.4). Big text 90-160 px on a 1080 short side, body 44-60, nothing under 32.
- Keep text off faces and inside the safe area (view guides=["tiktok"] etc.). Contrast from a shadow, stroke or box, not all three.
- Captions: 2-4 words per page for energetic short form, up to 2 lines for calm or wide video. Emphasise a word only when it carries the point.
Motion
- Ease everything: arrive with out_* eases (out_cubic, out_quint, spring), leave with in_*, move across with in_out_*. Linear only for constant drift.
- Animate one or two properties, overlap starts by 60-120 ms, let things settle and hold. If everything moves, nothing is noticed.
- A held shot still moves: the camera, the footage or something in the picture. Stills and screens: a slow zoom of 6 to 12 %. A person: a slow push of 3 to 8 %, or a cut to 1.6 times the size and more (op frame_face); in between it reads as a mistake. Count the size in before you zoom: help("enlarge"). Add motion_blur to fast moves.
Colour
- Correct before styling: exposure and white balance per shot (view scopes=true), match neighbouring shots, then one look over everything at 40-70 %.
- Skin sits near the skin line on the vectorscope. Keep blacks at 2-5, whites under 97 unless it is a light source.
Sound (half of the quality)
- Clean the voice first (enhance_speech or voice_isolate), level clips (match_loudness), then music 14-20 dB under speech with ducking.
- Sound effects only for things that move or appear, quieter than you think (-12 to -20 dB). Fade every music end.
- Export at -14 LUFS for social and web, -16 podcast, -23 broadcast (handled by presets).
Finish
- Watch it as a viewer: view(range, count=12) over each transition, first second and last second; listen(); check(platform=...), which also measures the pace: at most 15 % of a short may stand still, no rest over 0.8 s, 2.2 words a second or more, sound within 0.2 s. End on a deliberate last frame, not on dead air."""

ANIM = """ANIMATION
Presets: {"op":"animate","clip":"c_1","intro":"pop","outro":"fade","loop":"float"}; text can animate per char/word/line: {"intro":{"type":"word_rise","duration":0.9,"stagger":0.06}}.
catalog(kind="animations") lists all; preview=true shows them.
Linked clips: clip("title").x|y|scale|rotation|z|opacity reads another clip at the same moment, as seen: {"expr":"clip(\"box\").x + 80"}.
Depth: give clips transform.z (px, + is closer) and add a camera: they move with parallax. camera rotate_x / rotate_y turn the scene; {"op":"focus","on":"title","at":2,"duration":0.8} pulls focus, the rest blurs.
Shapes: {"op":"shape_operator","clip":"c_1","type":"morph","shape":"heart","amount":{"from":0,"to":1}}; also union, subtract, intersect, exclude, offset, round, pucker_bloat, zigzag, twist. merge_shapes joins shape clips.
Particles: {"op":"add","generator":{"type":"emitter","params":{"preset":"confetti_cannon"}}}; keyframed x, y leave a trail.
Lottie: import the .json or .lottie and add it like any asset; {"op":"lottie","clip":"c_1","text":{"Title":"Hi"},"colors":{"#FF0000":"#0A84FF"}}; without changes it lists what can be replaced.
Keyframes: {"op":"keyframe","clip":"c_1","field":"scale","keys":[[0,1,"out_expo"],[0.6,1.3]]} sets the whole animation of the field; t+v adds one keyframe. Fields: any path, e.g. transform.rotation, opacity, crop.left, effects.glow.params.radius, text.letter_spacing, shape.trim, masks.0.x, audio.gain_db.
Ease belongs to the segment that starts at that key: linear, hold, smooth, smoother, in_/out_/in_out_ + sine|quad|cubic|quart|quint|expo|circ|back|elastic|bounce, spring(stiffness,damping,mass), cubic-bezier(x1,y1,x2,y2), steps(n).
"loop": "loop" | "pingpong" | "offset"; "interp": "spline" for smooth paths through many points.
Expressions: t (clip s), T (sequence s), p (0..1), dur, frame, value, w, h; sin cos abs min max clamp linear(x,a,b,c,d) ease(x,a,b,c,d,"out_cubic") wiggle(freq,amp) noise(x) shake(freq,amp) random(seed) loop(period) pingpong(period); audio("bass"|"sub"|"lowmid"|"mid"|"high"|"treble"|"level"|"beat") 0..1 from the mix.
Zoom: {"op":"zoom","clip":"c_1","to":1.3,"start":2,"end":5,"focus":[0.6,0.35],"style":"smooth|punch|ken_burns"}; of="picture" when the focus comes from a tool. A clip in a window or device zooms inside it.
Titles and cards that lie within one shot travel with it through slides, pushes, spins and zooms; shot="none" (or a pinned track) keeps one in place, shot="<clip id>" ties it to a shot in every transition.
Moved, reordered, slid or slipped, a clip takes along what hangs on it: follow={"clip"} marks, sounds of taps, shot="<clip id>", its facecam. What only lies above it stays.
Camera over the whole sequence: {"op":"camera","zoom":{"from":1,"to":1.1},"shake":6}; tracks with pinned=true ignore it; clips with transform.z move with parallax.
Parenting: set parent=<clip id> so a clip inherits another's movement (kind "null" makes an invisible controller). motion_blur={"samples":16,"shutter":180}."""

TEXT = """TEXT CLIPS
{"op":"add","text":"Hello","at":1,"duration":3,"font":"Montserrat","weight":900,"size":110,"position":"lower_third","anim_in":"word_rise"}
or text={...}: text, font, weight, italic, size, color, gradient{colors,angle,per}, align, line_height, letter_spacing (em), max_width ("86%"), fit + max_height (shrink to fit), case, strokes[{color,width,position}], shadows[{color,blur,dx,dy}], glow{color,blur}, box{color,pad_x,pad_y,radius,mode:block|line|word}, spans[{match:"word",color,font,size,highlight}], curve (degrees), path (SVG), extrude{depth,angle,color}, counter{from,to,duration,prefix,suffix,decimals}, typewriter{cps,cursor}, texture (asset shown through letters), underline, features.
Emoji, right-to-left and Asian scripts work. Any Google Fonts family downloads on first use; catalog(kind="fonts", query=...).
Designed titles: {"op":"title","template":"...","at":2,"text":{...}}; see catalog(kind="titles", preview=true). They arrive as grouped, editable clips.
QR code: {"op":"qr_code","data":"https://...","position":"bottom_right","rounding":1,"logo":"a_3"}; vector, read back by a decoder before it is placed. Leave it on screen 4 s or more.
BURNED-IN TEXT IN OTHER WORDS: media_tool burned_text (to="ro" also translates offline; your own words are usually better), media_tool remove_text(items=[1,2]), {"op":"replace_text","texts":{"1":"new words"}}. It says "hard" where the picture behind has to be made up: look at those frames, or set plate="#RRGGBB".
Text behind a person: media_tool remove_background on the footage, then {"op":"behind_subject","clip":"<text>","matte":"<matte asset>"}."""

LANG = """ONE FILM, SEVERAL LANGUAGES
1. interchange(project, action="export", path="~/film-texts", options={"texts":["en","de"]}) writes every text of all sequences: titles, texts, captions and speech lines, chart names, labels, html pages, chapters. Per language one .json and the same as .csv; each text once, with where it stands and about how many characters have room.
2. Translate: fill in "translation" yourself in the .json (or let a person do the .csv). Numbers, prices, dates and links are filled in already.
3. interchange(project, action="import", path="~/film-texts", options={"texts":true}) makes main-en, main-de ... Titles are made again for the new words, other texts shrink a little; numbers and dates take the language's form. The reply names what is missing, too long, or says other numbers than the original: correct the file, import again.
4. view each one, then export(versions="languages") renders the original and all languages in one job.
The original changed? Do 1 again with the same folder: finished translations stay, only new and changed texts are open ("earlier" shows the old wording). Then 3 again: an import replaces only what the file translates, and undo takes it back, translated captions included. check() says when a version is behind its original.
A version changed by hand is left alone unless replace=true; options={"texts":true,"into":"<sequence>"} puts the words into an existing sequence, for example a dubbed one. The voice itself: dub(project, to="en")."""

COMPARE = """BEFORE AND AFTER, OLD AND NEW, TWO VERSIONS
{"op":"before_after","before":"a_1","after":"a_2"}: two pictures or two videos, laid on each other point by point, with a divider that sweeps by itself (before, over to after, back to the middle), handle and labels. One clip, so nothing runs apart after a trim, a speed change or in another shape.
style: slide, side (next to or above each other), cross (fade). motion: sweep, reveal (ends on after), loop, still; "position":{"kf":[["@old",1],["@new",0.2]]} moves the divider with the voice.
Wide pictures on a vertical canvas: focus=[x,y] keeps the part that changed in view, or style="side". Read the reply: "aligned" says how far they were apart, or that they do not show the same thing.
Two takes of the same action: give each its own start, {"asset":"a_1","src_in":2.4}. The older title before_after draws only a line and two labels."""

SLIDES = """SLIDES OF TEXT, CAROUSELS, PRESENTATIONS
{"op":"slides","pages":true,"slides":[{"heading":"Five things *clients* ask","kicker":"Guide"},{"heading":"Why they return","items":["Fresh every morning","Same-day delivery"]},{"text":"The flowers last two weeks.","author":"Ana Pop"},{"number":"3 of 4","text":"new clients come through a friend"},{"heading":"Before and now","columns":[{"heading":"Before","items":["Paper"]},{"heading":"Now","items":["App"]}]},{"heading":"Today","items":[["09:00","Opening"]]}]}
Sizes, line breaks and gaps come from the words, in every canvas shape; the reply gives text_px (40 or more is good on a phone) and names a slide with too much text. One thought per slide, a heading that says the point, at most five items.
Points on their spoken word: "reveal":["@fresh","@delivery"]. Carousel: canvas 4:5 or 1:1, then export_still(time=<still of each slide>).
A single designed title over footage (lower third, quote card, hook, checklist): op title, catalog(kind="titles"). Numbers from data: op chart."""

CHARTS = """CHARTS, NUMBERS, DATA
{"op":"chart","type":"bar","data":{"Mon":12,"Tue":15},"title":"Orders","highlight":"max"}; data also from a file: "data":"/path/week.csv","label":"week","values":["orders"],"last":8.
Which one: a ranking or long names = bar; a few steps in time = column; a trend = line; one figure and how it moved = number (versus="vs last week", good="up"); towards a target = progress; up to 6 parts of a whole = donut; exact values side by side = table; who leads over time = race. One message per chart: highlight what the voice says, say it in the title.
One clip keeps the data, so bars and numbers cannot drift apart: also in templates (a chart is a slot: "sales":"12;15;9"), copies and other shapes.
Change: {"op":"chart","clip":"<id>","data":{...}} or any other field. The file has new numbers: {"op":"update_charts"} reads it again for all sequences; check says when a chart is behind its file.
Numbers: lang="ro" writes 1.299,50 lei, lang="en" 1,299.50; format={"money":"EUR","decimals":2}, {"percent":true}, or per column. Bars and areas start at zero; a line may not, and then says so.
Reading a file: 1.299,50 lei, €1,299.50, 1,2 milioane, 12% are numbers; empty, "-" and "n.a." are missing and drawn as missing, never as 0. A cell that is neither ("~120", 340 EUR among lei) is refused by name. Phone numbers, codes, versions, years and dates stay text. With dates or years the oldest row comes first, so last=8 and type="number" take the newest. Read the warnings: columns left out, 1.299 or 03/04/2026 where two readings are possible.
The reply gives text_px (32 or more reads on a phone) and notes on anything that had no room."""

CAP = """CAPTIONS
media_transcribe first (vocabulary=[names]). Then {"op":"captions","style":"hormozi"}; run it again to restyle. catalog(kind="caption_styles", preview=true).
Options: max_words, keywords=[words or phrases to emphasise], keep=[phrases that stay on one page], breaks=[times where a new page starts], overrides={"size":90,"y":0.65,"color":"#fff","active":{"color":"#0f0","scale":1.1,"box":"#7C3AED"},"font":"Inter"}, speaker_colors, tracks.
Wrong word? transcript_edit(asset, replace={"wrong":"right"}); captions follow. Emoji: transcript_edit(emoji={"money":"💸"}).
Translate: write the translation yourself with transcript_edit(translation={"language":"ro","lines":[[t0,t1,"..."]]}) or media_tool translate_transcript, then captions(lang="ro").
From a file: captions(srt="/path/file.srt"). Export: interchange(action="export", path="x.srt"|".vtt"|".ass"), or export(options={"subtitles":true}) for a soft track.
hide_captions(start,end) during full-screen titles. Reusable house style: project_history(action="brand", value={"caption_styles":{"mine":{"based_on":"hormozi","size":80}}}) then style="mine"."""

COLOUR = """COLOUR
1. Read: view(times=[t], scopes=true) returns black/white point, median, cast, clipping. 2. Correct per clip. 3. Match shots. 4. One look on top.
Correct: {"op":"add_effect","clip":"c_1","effect":"basic_correction","params":{"exposure":0.3,"temperature":10,"contrast":12,"highlights":-20,"shadows":15}}; also color_wheels, curves (points [[0,0],[0.5,0.55],[1,1]]), hue_curves, hsl_mixer, levels, hsl_secondary (qualify one colour).
Log footage: assets with a log profile need colour space: set with edit op {"op":"set_asset","asset":"a_1","color_space":"slog3"} (slog3, vlog, logc3, logc4, clog3, applelog, flog2, dlog, hlg, pq, rec2020, p3).
Looks: {"op":"look","clip":"all","name":"...","amount":0.6}; catalog(kind="luts", preview=true, on="<project>:<time>") previews them on your own frame. Own LUT: media_import a .cube, use its asset id.
Local grades: any effect accepts masks (power windows) and mix; an adjustment clip ({"op":"add","kind":"adjustment",...}) grades everything below it for its duration.
Another program's LUT expects log? Put the effect color_space_transform {from: rec709, to: logc3} before the lut effect. To hand a grade over: interchange export to .cube with options.clip; it lists what a LUT cannot hold (masks, keyframes, vignette, grain, glow).
Match: media_tool color_stats on both shots, then effect color_match / color_wheels; compare with view(times=[a,b])."""

AUDIO = """SOUND
Levels in dB: {"op":"set","clip":"c_1","gain_db":-6}; automation with keyframes. fade: {"op":"fade","clip":"c_1","audio_in":0.5,"audio_out":2}.
Show the sound: {"op":"visualizer","style":"bars|mirrored|podcast|line|waveform|voice_message|round|scope","source":"mix|voice|music|<track>"}.
One cough, ring or squeak: find it with listen(start, end), then {"op":"repair_sound","t0":3.48,"t1":3.92}; add f0 and f1 (Hz) to keep the voice beside it. Leave 0.02 s of room at both ends.
One reverb or echo for several tracks: set_bus(name="room", fx=["reverb"]), then set_track(track, sends={"room":-12}).
5.1 surround: export(preset="surround") or options {"audio_channels":"5.1"}. Voices go to the centre, music to the front with a soft copy behind, effects around; set_track(surround="ambience") or {"x":1,"y":-1} places a track, keyframes move it. listen(surround=true) shows the six levels.
Can people follow the words over the music? listen(clarity=true) transcribes the finished mix and lists what gets lost.
Voice: media_tool enhance_speech / voice_isolate makes a cleaned file; put it in with {"op":"replace_audio","clip":"c_1","asset":"<new>"}. Or add_audio_effect: podcast_voice, deesser, compressor, denoise, parametric eq...
Voice-over: media_tool tts(text, voice, language) with a voice of the owner's ElevenLabs account; it costs characters. catalog(kind="voices") lists the voices, {"voices":{"ro":"<name>"}} in the brand kit keeps one per language. Write normally: 1.299,99 lei, 24.12.2026, 18:30 and SMS are read out, captions keep what you wrote. A paragraph is said in one go; only a paragraph that changed is paid for again, speed is free. plan_only=true tells the price; above 1000 characters repeat the call with the spend=<number> it names. Read check.doubtful, and let a person listen once.
How to say a name: project_history(action="brand", value={"pronounce":{"plyro":"pliro"}}), or pronounce={...} for one call; IPA works too: "/ˈpliro/". No key yet: the owner runs `framewright key add elevenlabs` in a terminal. Never ask for a key in the chat.
Dubbing: dub(project, to="ro", plan_only=true) lists the sentences with their time and the price, free; then dub(project, to="ro", lines=[your text for each]) makes a new sequence with ElevenLabs voices, the old music and effects, and captions in that language. Better wording first, voices after: every changed line is paid for.
Music: media_import a track, or media_tool music_compose(style, duration) makes a licence-free bed. {"op":"music","asset":"a_9"} trims, fades and sets the level: 17 dB under speech, 9 in the pauses, measured.
Ducking: {"op":"duck","track":"a1"} keeps the track 17 dB under the voice, measured on the sound (target_db to change it, amount_db for a fixed dip). Listens to dialogue = video tracks and the dialogue bus.
Effects: {"op":"sound","name":"whoosh_fast","at":[3.2,7],"align":"peak","gain_db":-10}; catalog(kind="sfx", query="impact").
J/L cut: {"op":"set","clip":"c_2","audio.lead":0.4}. Split sound off: detach_audio. Match clip loudness: match_loudness. Stems/karaoke: media_tool separate_stems.
Plug-ins: audio effect vst3 / au with params.path runs any plug-in installed on this Mac.
Judge with listen(): voice_over_music_db and loudness are measured, waveforms show clicks, holes and masked words."""

WORDS = """TIMES AS SPOKEN WORDS
Wherever a time goes, name what is said at that moment: "@publish" = the start of that word or phrase ("@we tested it"), "@publish.end" = its end, "@publish#2" = the second time it is said, "@publish.end+0.2" or "@publish -3f" = beside it. Capitals, accents and punctuation don't matter. Needs media_transcribe; voices made with tts have their words already.
{"op":"add","asset":"a_1","track":"v1","at":"@our own","duration":"@publish.end"}: as a duration, a word means until then. Also {"op":"zoom","clip":"c_1","start":"@price","end":"@today.end"}, "keys":[["@price",0],["@price+0.3",1]], split, trim, roll, marker, sound, title, view(times=["@price"]). src_in / src_out look in the words of that file.
Such edits stay tied to their word. Replace a voice line (op replace with another take), shorten, speed up, move or correct it: cuts, clips, zooms, keyframes and sounds go along in the same edit, "followed_their_words" lists what moved by how much and which words are gone.
A video timed in seconds: {"op":"tie_to_words"} first, then change the voice. {"op":"follow_words"} puts back what was moved away by hand; {"op":"untie_words"} lets go."""

MASKS = """MASKS AND CUT-OUTS
{"op":"add_mask","clip":"c_1","mask":{"type":"ellipse","x":0.5,"y":0.4,"w":0.3,"h":0.4,"feather":40}}; x,y = the middle of the mask, w,h = its size, all as shares of the clip (0..1; w 1 = the whole width, never pixels). Right half: x 0.75, y 0.5, w 0.5, h 1. types: rect, ellipse, path (points or SVG d in 0..1), linear, radial, split, star, heart, text, brush, luma, color, asset. mode add|subtract|intersect, invert, expand, all animatable.
Limit an effect instead of the clip: effect="<id or type>".
AI: media_tool remove_background (people/subject) or segment_object(points|box|text) returns a matte asset -> mask {"type":"asset","asset":"<matte>"}.
Replace a background: cut out the subject on v2, put the new background on v1 under it. Green screen: effect chroma_key.
Track matte: {"op":"matte","clip":"picture","by":"text clip"} shows a picture inside another clip's shape."""

TRACK = """TRACKING
media_tool track(asset, params={"t":2.0,"box":[x0,y0,x1,y1]}) or point; detect_faces gives a track per face. Tracks belong to source media, so they survive cuts, speed changes and moves.
Attach: {"op":"set","clip":"<label>","follow":{"track":"mt_1","offset":[0,-120],"scale":true}}.
Private text or faces in a recording or screenshot (redact, anonymise): media_tool hide_private, see help("private"). Blur a face or plate in other footage: add_effect gaussian_blur with masks=[{"type":"ellipse","x":..,"y":..,"w":..,"h":..,"track":"mt_1","feather":30}] (x,y = where it is at the tracking start).
Reframe 16:9 to 9:16: {"op":"resize","width":1080,"height":1920} (screen recordings are aimed at what is tapped or typed by itself), for people media_tool reframe_path(aspect="9:16") on each asset, {"op":"reframe"}.
Shaky footage: media_tool stabilize makes a new asset; {"op":"replace","clip":"c_1","asset":"<new>"}."""

RECORD = """RECORDING APPS, PAGES AND THIS MAC: record(project, what=...)
web steps, in order; the film starts on the first loaded page: open {url}; tap {on, file}; type {into, text or secret}; press {key}; hover {on}; select {on, value}; wait {for: text} or {gone: text}; scroll {to: text | "top" | "bottom"} or {by: px}; pause {ms}; run {js}.
on, into, to, for: the words on the screen, or {"role":"button","name":"Buy"}, {"selector":"#buy"}, {"testid":"buy"}, with "nth" (from 0) and "in" (css). Any step also takes label (name in the log, keep it the same in every take), film=false (login, setup), optional=true (cookie box), timeout, ms, note (sentence for a guide).
Secrets: {"secret":"DEMO_PASSWORD"} reads that environment variable of the shell you call from; the value is typed as dots and never written down. If the page itself shows it again, the log hides it and a note says so: the picture cannot be cleaned, so leave that part out or hide it.
The pointer is not in the picture. Taps, boxes and the pointer's path are kept beside the asset; screen_polish draws zooms, marks and a pointer from them.
Stills (app store screenshots, landing page pictures): step shot {label, on, whole, transparent, pad, boxes:{name: target}} while filming, or record(what="stills", steps=[{"do":"open","url":"..."},{"do":"shot","label":"home"},{"do":"tap","on":"{{add}}"},{"do":"shot","label":"list"}], options={"sizes":["iphone-6.9","ipad-13","play-phone"],"locales":["ro-RO","en-GB"],"themes":["light","dark"],"words":{"ro":{"add":"Adaugă"},"en":{"add":"Add"}}}): full-pixel PNGs, named by label, with the boxes of texts and buttons. {{lang}}, {{locale}}, {{size}}, {{theme}} are always known. Same name again = new pictures in the same assets.
State of a page before it loads: options.setup={"local_storage":{"key":value or "@file.json" or {"secret":"NAME"}}, "session_storage":{}, "cookies":{}, "script":"js or file.js", "time":"2027-01-12T17:40:00+02:00", "random":7, "answers":[{"url":"https://api.x.com/v1/plan*","method":"POST","body":{"week":3},"json":{}|"text"|"file"|"folder","status":200}] or file .json/.har, "block":["*"]} or the path of a .json with it. block "*" refuses everything but the page's own site. For web films and stills.
An address with a prepared answer never reaches its real server, also with another method or content: what fits no answer is refused and named in the reply. To let some of it through say so: {"url":"...","method":"GET","real":true}. The reply also names requests that may have changed something on a real server elsewhere; block them if they must not.
Canvas and WebGL games: options.exact=true films picture by picture on the page's own clock, smooth however heavy; setup.each_frame="js" runs before every picture with t and frame. No sound.
android (NOT YET TRIED on a real phone or emulator, check everything): a connected phone or running emulator through adb; steps=<Maestro flow> or seconds, like ios. Stills of apps (not yet tried on a real simulator either): what="stills", options.on="ios"|"android", devices, themes, app with locales; takes the screen as it is, or every "- takeScreenshot: name" of steps=<flow>, which knows ${MAESTRO_LANG}, ${MAESTRO_LOCALE} and your words as ${MAESTRO_...}.
ios: steps=<Maestro flow .yaml> with a label on every command; a label starting with "off:" is carried out but not filmed. options.secrets=["MAESTRO_PASSWORD"], options.env={...}. Waiting without movement is shortened (options.still seconds).
The app changed: record(what="again", asset="a_1") repeats the steps with the same pacing, then edit {"op":"new_take","asset":"a_2"} swaps it in; labelled steps stay on their moment, zooms follow.
Screen and webcam at once: record(what="screen", seconds=60, options={"camera":true}) makes two files with the same beginning (not yet tried with a real camera); {"op":"facecam","screen":"a_1"} lays the camera into a corner (picture in picture), also after cutting; later cuts of the screen are made in the camera too.
This Mac: screen (options display, region [x,y,w,h] 0..1, microphone=true), camera, microphone, each with seconds. script="..." opens a teleprompter that starts with the recording (options wpm, language, countdown); what="teleprompter" opens it alone. macOS asks the person for permission once.
guide: record(what="guide", asset="a_1", options={"language":"ro","title":"...","texts":{"publish":"Own sentence."}}) writes guide.md and a page to click through.
product_page: record(what="product_page", url="...") imports screenshots, pictures and logo and returns title, texts, price and colours; robots.txt decides."""

HTML = """HTML CLIPS: anything a browser can draw, captured frame-exact with transparency
{"op":"add","html":"<div>...</div><style>...</style><script>...</script>","at":2,"duration":4} or html="/path/index.html" or {"url":...,"width":1080,"height":1920,"vars":{...}}.
Time is virtual: CSS animations, requestAnimationFrame, timers, GSAP, Lottie, three.js, D3 and canvas run in step with the frames. window.FW = {vars,width,height,fps,duration}; define window.seek(t) if you prefer to draw by time.
Good for charts, maps, UI mock-ups, code, complex typography. For plain text, shapes and motion use native clips: they render faster and stay editable."""

GLSL = """CUSTOM SHADERS
Effect: {"op":"add_effect","clip":"c_1","effect":{"type":"glsl","params":{"code":"uniform float p_amt; vec4 effect(vec2 uv){vec4 c=S(uv+vec2(sin(uv.y*40.+time*3.)*.01*p_amt,0));return c;}","uniforms":{"amt":{"type":"float","default":1}},"amt":2}}}
Generator: {"op":"add","generator":{"type":"glsl","code":"vec4 generate(vec2 uv){return vec4(uv,.5+.5*sin(time),1.);}"},"duration":4}
uv origin top-left; colours premultiplied, gamma-encoded. Available: tex, S(uv) sample, res (px), uscale (px per canvas px), time, dur, progress, T, seed, frame, hash21, vnoise, fbm, rgb2hsv, hsv2rgb, toLin, toSrgb, luma, rot, sdBox, unpre, pre, PI.
Keep one for reuse: save a .glsl with a JSON header in the custom/effects, custom/transitions or custom/generators folder of the Framewright home; it appears in the catalog."""

EXPORT = """EXPORT
Several files in one job: export(versions=[{"sequence":"vertical","preset":"tiktok"},{"preset":"youtube"}]). For a sound mixer: export(stems="bus"). Broadcast: dnxhr_mxf, broadcast (-23 LUFS), .ttml subtitles.
export(project, preset). Everyday: h264 (quality), h264_fast, tiktok/reels/shorts/youtube (right size, bitrate and loudness), prores (master), prores_4444 or webm_alpha (transparent), gif, whatsapp, discord_10mb, email, app_preview (App Store); audio: wav, mp3, podcast. catalog(kind="export_presets").
options: height, fps, crf, target_mb, lufs, subtitles, hdr, no_audio, metadata{title}. range=[a,b] for a part. path = file or folder.
Only changed parts render again. Returned size, duration, codec and loudness are measured from the file. For other editors: interchange(action="export", path="x.fcpxml"|".xml"|".otio"|".edl").
A loop for a web page: {"op":"make_loop","duration":7} (without clip= the whole sequence repeats; a cut point or a blend is found and the seam measured), then export(preset="landing", options={"max_kb":700,"phone":"<sequence>","alt":"..."}): silent MP4 + WebM for desktop and phone, stills, ready HTML. quick(action="loop_check", input=file) measures the seam of any file.
Many pictures or a PDF in one call: help("stills"). Pictures and previews for app stores: help("store").
Several shapes: add_sequence(copy_of="main", name="Vertical", id="vertical") -> resize -> reframe -> check(platform) -> export(sequence="vertical")."""

STORE = """STORE PICTURES, ICONS AND LISTINGS (App Store, Google Play, Steam, Product Hunt, itch.io, link previews)
1. Screens: take them from the real app with record(what="web"|"ios") and shot steps, or media_import them. Phone screens for iPhone and Android, tablet screens for iPad (a phone on an iPad picture is refused), desktop ones for Mac. One set per language if the app speaks several.
2. store(what="screenshots", project, screens=[{"shot":"a_1","title":{"en":"Your *whole week* planned","ro":"*Toată săptămâna*, planificată"},"line":{"en":"Free","ro":"Gratuit"}}, ...], design="clean", options={"app":"Mealu","hero":1}). Look at the contact sheet, shorten captions the notes name, run it again: own older files are replaced.
   Captions: what the person gets, 3 to 6 words, one idea per picture, the strongest first (most people see only the first three). Never other shops or devices, prices, "best" or "#1".
   Designs: clean, poster, flow (panorama: devices and ribbon run on into the next picture), editorial, night, pop, plain (the bare screenshot: games, TV, watch). catalog(kind="store_designs", preview=true). Colours and fonts: brand kit, else options.colors / fonts, else the screenshots' own.
   One set for several places: sizes=["app_store","google_play","og_image","product_hunt_gallery"]. Default: both stores with iPhone large and medium, iPad (if there are tablet screens), Play phone and tablet, feature graphic.
   Folders: screenshots/<language>/ and metadata/android/<language>/images/..., so output="<app>/fastlane" is ready for fastlane deliver and supply. Nobody else's files are overwritten without options.replace=true. Uploading is left to the person.
3. Icons: store(what="icons", mark="logo.svg", output="...", options={"background":"#0E8F63","name":"Mealu"}): Xcode AppIcon.appiconset (light, dark, tinted), Android res (foreground, background, themed), Play 512, favicon.ico / .svg, apple-touch, maskable, splash, and a preview of every shape. Heed the warnings: unreadable at 16 px -> options.small="<simpler mark>", outside the safe zone -> smaller scale.
4. App preview video: sequence in the shape 886x1920 (iPhone), 1200x1600 (iPad) or 1920x1080 (Mac), 15 to 30 s, only the app itself with text and voice; check(platform="app_store"), export(preset="app_preview") (right size, 30 fps, 11 Mbps, stereo track even when silent).
5. Before the upload: store(what="check", input="<app>/fastlane", languages=["en","ro"]) finds wrong sizes, transparency, weight, number, missing languages, length and sound of previews.
Steam, itch.io, covers with key art: design once in a photo project (project_create(format="steam_main", kind="photo")), then export_still(sizes=["steam_header","steam_small","steam_vertical","steam_library","itch_cover"]) lays it out in the others; look at each. help("sizes") lists all places."""

SERIES = """MANY STILLS AND PDF
export_still(sequences="all", path="out/{nn}-{name}.png"): one picture per sequence. export_still(template="card", rows="people.csv", path="out/{lang}/{name}.jpg"): one per row; make the template with op save_template from a design whose clips have telling names. sizes=[places or WxH] lays each out in other shapes: text and picture go below or beside each other, words wrap again.
A path ending in .pdf makes one file with several pages (LinkedIn carousel: 1080x1350, up to 300 pages and 100 MB): from sequences, template rows, or pictures=[files]. Plain text stays text, selectable and sharp; max_mb limits the weight."""

ENLARGE = """SHARP AND SMOOTH FOOTAGE (720p clips, 24 fps, faces)
1. Every frame of the footage is shown once: project_create without fps takes its rate. A 30 fps recording in a 24 fps film: speed 0.8. Never make frames for a person (interpolate_frames, speed(smooth="flow")): the face tears in fast movement.
2. Count the size before you zoom: a 720x1280 clip on 1080x1920 is already 1.5 times its size, with a zoom of 1.2 it is 1.8. check warns from 1.4. So enlarge first, then edit; or edit first and op replace the enlarged file, which keeps cuts, words and captions.
3. Which enlarger: a face: SeedVR2 7B, about 7 s a frame, natural skin and right teeth. It isn't part of Framewright: set-up and script are in the owner's knowledge base, ~/dev/global-kb/tools/ai-video/clip-quality.md. Only the parts the edit shows, one GPU job at a time, at least half of the memory free. media_tool upscale (Real-ESRGAN, seconds a clip) is for screens, products and scenery: on faces it draws lines into teeth.
4. After either: look at eyes and teeth at full size, view(crop=[...]), and at every frame of the fastest movement."""

TROUBLE = """TROUBLESHOOTING
- "Track is occupied": use mode insert/overwrite, another track, or leave track out.
- "Only N s of source is available": slow the clip down, loop it, freeze the last frame, or add another shot.
- Captions missing: media_transcribe the clip's asset; check the clip is not muted.
- Footage read wrongly: {"op":"set_asset","asset":"a_1", ...} with fps=24 (play every frame of 120 fps footage: true slow motion), alpha="premultiplied" (dark or bright edges around a cut-out), alpha="ignore", pixel_aspect=1.333 (looks squeezed).
- Colours look flat: log footage; set_asset color_space. Too dark/bright: view scopes=true.
- Text cut off: set max_width, fit=true, or smaller size; view guides.
- Choppy slow motion: speed(smooth="flow"), or media_tool interpolate_frames for the best result.
- Something looks wrong and you do not know why: project_get(clip="<id>") shows every setting; view(clips=["<id>"]) shows it alone; project_history(action="undo").
- A long job: jobs(action="wait", job=...). Reports: ~/Framewright/daemon.log. From a shell: framewright doctor."""

PRIVATE = """PRIVATE DATA IN RECORDINGS AND SCREENSHOTS (hide, blur, redact, anonymise, GDPR)
{"tool":"hide_private","asset":"a_1"} with media_tool finds e-mail addresses, phone, card and bank numbers, CNP, CUI, SSN, keys, passwords, codes, addresses and names and covers them on every frame, while the page scrolls, slides, zooms or is typed. params: words=["Acme"] a client's name, faces=true, keep=["office@firma.ro"] what may be seen, what=["email","phone"] only these, style="blur" | "pixels" | "bar" (the colour of the page: the text seems gone; color="#000000" for a black bar) | "text" (invented words). used_only=true searches only the part on the timeline.
The covers are part of the media: every clip of it has them, below zooms, devices, cuts, speeds and effects, and nothing of the text goes into them; stills, PDF, store pictures, guides, bundles and files made by media tools have them too. op cover changes the style, removes or adds places; a new take is searched again by op new_take, a still taken again by itself.
Covers only grow: a second search adds to them, and a place opens again only through op cover remove or keep=[...]; the reply names it under open_again. A copy that shows things elsewhere (stabilised, another take) is NOT SHOWN until hide_private ran on it as well, and check calls that an error. exported_before in a reply: those files are older than the covers, export them again. A photo: photo(edits=[{"do":"hide_private"}]).
Then: read "uncertain" and look at the numbered pictures; they show the only moments that were not sure. Cover more with words=[...] or add=[{"box":[x0,y0,x1,y1],"t":3.2}] (goes with its page). Look at the result with view, above all where pages change. Names are the hardest: give the ones you know in words.
It doesn't see: letters that light up on a keyboard on the screen while something is typed (cover the keyboard), what is said (op censor), who somebody is from a picture without faces=true, and the original file, which stays as it is: photo and quick work on that one and say so. The project .zip holds covered copies (options.originals=true: the originals, for yourself only), other editors get rendered copies of covered clips. check warns about recordings that show private data and were never searched."""

MAKE = """WHAT CAN BE MADE, AND WHERE THE REST COMES FROM
Start from what there is: a recording, a voice, an app, numbers, photos, or only words. Open the line that fits; most need nothing else.
MADE HERE, on this Mac, free
- A person talks (filmed, or a finished AI clip): help("style:plate") calm and exact, help("style:editorial") loud and quick; plain with captions: help("talking head"); an AI person: help("ai clip"); one long recording into many: help("long video"); two cameras: help("podcast, 2 cameras").
- A voice without a face (voice-over, voice memo, podcast part): help("style:glass"), or help("audiogram").
- An app, site or product: record(what="web"|"ios") films it, drawn phones and laptops: help("app demo"), help("screen recording"), help("product promo"), help("before after").
- Trailers and montages from clips or photos: help("game trailer"), help("music montage"), help("slideshow").
- Numbers and only words: help("weekly numbers"), help("charts"), help("slides").
- Motion graphics: catalog(kind="titles"), op scene3d (3D text, models), html clips (help("html")), shaders (help("glsl")), op make_loop for a loop on a page.
- Music and sound: media_tool music_compose (catalog(kind="music_styles")), op sound (catalog(kind="sfx")), clean voices: help("audio").
- Versions: other shapes and languages (help("ad in all formats"), help("languages")), captions in several languages, many from a table (help("same edit")).
- Pictures: help("carousel"), help("thumbnail"), help("app store"), help("photo").
WITH THE OWNER'S ELEVENLABS CREDITS: ask first, say how many characters, never repeat unasked
- Voice-over: media_tool tts. The same film spoken in another language: dub.
NOT MADE HERE: new people, places and live action. Say so early, and offer what works without them: the screens, type, numbers and voice above.
- People who speak, b-roll, scenes: the owner makes the clip with Muse, Omni, Veo or Higgsfield. Which one for which shot, prices, AI labels and what an AI person may not say: ~/dev/global-kb/tools/ai-video/models-and-disclosure.md. The file comes in through media_import: help("ai clip").
- Enlarging a face: SeedVR2, ~/dev/global-kb/tools/ai-video/clip-quality.md and help("enlarge").
Then: ask only what changes the whole film (who watches, where, how long); choose the rest and say so."""

RECIPES = """RECIPES
TALKING HEAD -> SHORT (9:16): a designed look: help("style:plate") or help("style:editorial"). Plain: project_create 9:16 -> import -> transcribe -> read the text, choose the best 20-45 s -> add clip src_in/src_out -> remove_fillers, remove_silence(min_length 0.4) -> reframe_path + reframe -> auto_zoom -> captions(hormozi or podcast, keywords) -> hook title in the first 2 s -> b-roll over jump cuts (v2, muted) -> enhance_speech, music, a few sfx -> check(tiktok) -> export(tiktok).
LONG VIDEO -> SEVERAL CLIPS: media_transcribe(diarize=true) -> media_tool classify_sounds -> media_tool find_highlights(count, min_length, max_length, query) -> read why, watch and the text of each, choose yourself -> one sequence per clip with add_sequence -> same treatment through copy_attributes / the same ops batch.
PODCAST, 2 CAMERAS: sync_offset for each file -> diarize -> multicam(by_speaker) or layout podcast -> captions(interview, speaker_colors) -> match_loudness.
MUSIC MONTAGE / REEL: import photos and clips -> describe_shots to choose -> music_compose or own track -> beat_detect -> montage(on_beat, every=2) -> speed_ramp on the action shots -> transitions of one family -> look 50 % -> beat_pulse or shake on drops.
SAME EDIT, MANY VERSIONS: name the clips by role (set name="hero"), save_template(name), then apply_template(name, media={"hero":"a_1"}, text={"headline":"..."}) in any project, or rows="people.csv" for one video per line; export(versions="all") renders them in one job. catalog(kind="templates") lists saved ones.
WEEKLY NUMBERS, REPORT, RESULTS: the number of the week first, then what it compares to, then the trend, 4 to 5 s each. {"op":"slides","slides":[{"heading":"Week 51 in *numbers*"}]}, {"op":"chart","type":"number","data":{"Orders":963},"versus":"vs last week"}, {"op":"chart","type":"column","data":"/path/week.csv","label":"day","values":["orders"],"highlight":"max","title":"Orders per day"}; brand colours, music. Next week: {"op":"update_charts","file":"new.csv"}. More: help("charts").
BEFORE / AFTER: {"op":"before_after","before":"a_1","after":"a_2"}: two pictures or clips laid on each other point by point, with a divider that sweeps by itself; style="side" or "cross". Focus on what changed, one line of text or voice that says it. More: help("compare").
WHOLE FILM IN OTHER LANGUAGES: help("languages"): all texts out into one file per language, translate, back in, export(versions="languages").
TWO LANGUAGES ON SCREEN: transcribe, media_tool translate_transcript (or transcript_edit with your own translation), captions(), then captions(lang="ro", track="Romanian"). interchange export film.ro.srt / .ttml writes one language; export options {"subtitles": true} adds a soft track for each. Spoken instead of written: dub(to="en").
SCREEN RECORDING / DEMO: film it with record(what="web"), whose taps are known exactly; or import a recording and run media_tool detect_cursor. media_tool screen_activity, then {"op":"speed_dead_time"} (waiting, typing, scrolling run faster; mode="cut" takes the waiting out). Then screen_polish(clip, frame="browser"): it goes in to every click as close as the text needs and the pixels allow, draws a large steady pointer, rings or tap markers, optional click sound. Check the click times it reports; inferred ones may be wrong. Put a gradient on the track below, add a voice-over and captions.
APP DEMO (phone): {"op":"device","clip":"main","size":"large","position":"peek"} puts all shots into the same drawn phone; {"op":"taps","clip":"c_1","at":[[2.1,"Buy now"]],"style":"press","sound":true} marks taps by place, log label or text on screen; op readable goes closer where text is small. Several at once: {"op":"devices","clips":[{"asset":"a_1"},{"asset":"a_2","type":"laptop"}],"at":0,"duration":4,"labels":["App","Web"]}: one line, even gaps. Point at things: {"op":"annotate","clip":"c_1","on":"Publish","style":"arrow","label":"Tap here"} (box, underline, circle, number; on = a tap's label or words on screen), it stays beside its element in every zoom. Names, e-mail addresses or numbers in the picture: help("private"). Two devices side by side is the most that stays readable on a vertical canvas; the reply gives the height of the small text.
HIDE PRIVATE DATA IN A RECORDING OR SCREENSHOT: media_tool hide_private(asset, params={"words":["<a client's name>"]}) finds and covers e-mail addresses, phone, card and bank numbers, keys, addresses and names on every frame; look at the uncertain moments it shows, then view. Styles, faces, single places: help("private").
POINT AT A BUTTON OR WORD: {"op":"annotate","clip":"c_1","on":"Buy now","style":"arrow","label":"One tap"}; also box, underline, circle, number, several at once with marks=[...]. on: a word on the screen, the label of a logged tap, or [x0,y0,x1,y1]. It follows zooms and scrolling and stands beside the element.
SCRIPTED SHOOT: import all takes -> media_transcribe -> edit(dry_run=true, ops=[{"op":"assemble_script","script":"...","alternatives":1}]) -> read not_found, check, missing, extra and changed -> run it for real, with pick={"3":2} to use another take -> remove_fillers -> listen.
PODCAST CLIP / AUDIOGRAM: cover picture or gradient, {"op":"visualizer","style":"round","source":"voice","image":"<cover>"} or style podcast, captions, progress with style voice_message.
REVIEW COPY: {"op":"burn_in","show":["timecode","clip"],"start":"01:00:00:00"}, export h264_fast.
PRODUCT PROMO: what there is decides the look. A person talks: help("style:plate") or help("style:editorial"); a voice: help("style:glass"); nothing yet: record(what="web") films the product, help("make") says where the rest comes from. Then: the problem or result in the first second, one to three benefits shown on the product, and the last two seconds for the name and one thing to do ("duration":"end" keeps a title until the film ends); title templates in brand colours; screen recordings in a device (op device) over a gradient generator; op screen_polish or readable goes to the control being used.
AI CLIP -> PROMO (UGC style, a person made by Muse, Omni, Veo, Kling): project_create without fps, add the person first: the timeline takes the clip's own rate (mostly 24). Screens recorded at 30 fps beside it: speed 0.8. Transcribe and compare word for word with the script; a transcript does not show wrong word stress, so a native speaker listens. Cut to the speech (src_in/src_out by word times), a slow push of 3 to 5 % per shot. For a designed look help("style:plate") or help("style:editorial"). The voice runs on under the app: {"op":"add","shape":"rect"} in the brand colour over the picture, the screen recording on it, one headline. Name and logo on screen when they are said. {"op":"captions","style":"hormozi","keywords":["the words that carry the point"],"overrides":{"font":"TikTok Sans","emph":{"color":"<second brand colour>"}}}, quiet music, end card with the address. 720p is soft at 1080p, and a zoom comes on top: help("enlarge") before the final export, SeedVR2 for the person, then op replace. An AI person never recommends the product: platforms treat it as a false endorsement. Tell the skit, show the app, tick the AI label.
SCREEN RECORDING TUTORIAL: speed_dead_time, zoom style smooth to each click, callout titles, captions(clean), quiet music.
INTERVIEW / DOCUMENTARY: build the story with keep_words on transcripts, L-cuts (audio.tail) into b-roll, captions(documentary), gentle look, room tone under silences.
SLIDESHOW: montage(assets, each=3, transition="crossfade") -> title -> music -> export.
REEL COVER: 9:16 photo project or a frame of the video; the profile grid shows only the middle 3:4 of it (y 240 to 1680 of 1920): export_still(guides=["reel_cover"]) shows both, check(platform="reels") names cut-off words; a marker named "cover" says which frame.
APP STORE / GOOGLE PLAY LISTING: store(what="screenshots", project, screens=[{"shot":"a_1","title":{"en":"Your *week* planned","ro":"..."}}], design="flow", output="<app>/fastlane") makes framed pictures with captions in every size and language; no pictures yet: record(what="stills"). Icons: store(what="icons", mark="logo.svg"). Preview video: project_create(format="app_preview_iphone"), 15 to 30 s, only the app itself, check(platform="app_store"), export(preset="app_preview"). Before uploading: store(what="check", input="<app>/fastlane"). Everything else: help("store").
CAROUSEL (LinkedIn, Instagram): photo project 1080x1350, one sequence per page (add_sequence(copy_of=...)), or one designed page as a template: export_still(template="page", rows=[...], path="carousel.pdf"). Same margins on all, one idea per page, headline 90 px or more. edit(sequence="all", show=[0]) changes and shows all pages; export_still(sequences="all", path="carousel.pdf") or path="out/{nn}.png". Only words: {"op":"slides"} fits them by itself, help("slides"). More: help("stills").
THUMBNAIL: view the strongest frames (media_tool best_frames) -> photo project youtube_thumbnail -> cut-out with outer_stroke -> 3-4 huge words -> export_still.
GAME TRAILER, TEASER: media_tool beat_detect on the track, then one edit: {"op":"music","asset":"track.wav"}, {"op":"montage","assets":[{"asset":"a_1","src_in":12},{"asset":"a_2","src_in":3},{"asset":"a_1","src_in":40}],"total":30,"on_beat":true,"every":4}. 15 to 20 shots for 30 s: name a clip several times with other src_in, the strongest first, shorter towards the drop (every 2). Titles impact_words and end_card with your words, {"op":"sound","name":"hit_cinematic","at":[8,16]}, own sound of the clips at -12 dB or muted, last 4 s calm: name, date, where to get it.
AD IN ALL FORMATS AND LANGUAGES: build 9:16 with named clips (hero, headline, offer, logo). Each shape: {"op":"add_sequence","name":"en 1x1","id":"en_1x1","copy_of":"main","activate":true}, {"op":"resize","width":1080,"height":1080}; 4:5 is 1080x1350, 16:9 is 1920x1080. Each language: copy the finished shapes (ids ro_...), then edit(sequence=["ro_9x16","ro_1x1"], ops=[{"op":"set","clip":"headline","text":"..."}]). From then on edit(sequence="all", show=[2]). check every shape, export(versions="all").
CLIENT CHANGES, FEEDBACK: project_history(action="snapshot", name="v1") first. Logo too small: {"op":"set","clip":"logo","scale":"+30%"}. Music too loud: {"op":"set_track","track":"a1","gain_db":"-6 dB"}, under a voice {"op":"duck","track":"a1","target_db":22}. A sentence must go: {"op":"cut_words","phrase":"the exact words, see transcript_get"}. Other words: {"op":"set","clip":"headline","text":"..."}. All versions at once: sequence="all". Then view(compare="v1") shows old beside new.
MATCH A REFERENCE VIDEO: import it, scene_detect + beat_detect + media_view to read its shot lengths, text style, colours and transitions; rebuild the structure with new material, not the content."""


# Words people use for a job, for recipes whose own text does not have them
ALSO = {
    "HIDE PRIVATE": "blur redact censor cover mask anonymise anonymize gdpr privacy personal sensitive secret email mail phone number address name client password card iban remove",
    "POINT AT": "arrow annotate annotation callout highlight circle mark label underline box number step tooltip explain show",
    "TALKING HEAD": "talking video selfie vlog short reel tiktok speaker person camera recording recorded filmed myself talk vorbesc filmare filmarea inregistrare inregistrarea persoana",
    "LONG VIDEO": "shorts call webinar zoom meeting podcast episode stream interview hour minutes highlights clips long lunga scurte",
    "PODCAST, 2": "podcast two cameras multicam",
    "MUSIC MONTAGE": "reel photos beat travel recap",
    "SAME EDIT": "template templates csv rows many versions personalised bulk names",
    "TWO LANGUAGES": "translate translation subtitles bilingual traducere traduce subtitrari subtitrare romanian english",
    "SCREEN RECORDING /": "demo saas product tour walkthrough website",
    "APP DEMO": "mobile phone mockup iphone android",
    "SCREEN RECORDING TUTORIAL": "how to tutorial explainer lesson",
    "PRODUCT PROMO": "launch promo product commercial spot produs produsul reclama prezentare promovare lansare",
    "AI CLIP": "ai person ugc avatar muse veo omni kling sora talking clip",
    "SLIDESHOW": "photos pictures album poze fotografii",
    "THUMBNAIL": "youtube thumbnail cover picture miniatura",
    "APP STORE": "appstore play store listing screenshots preview ios android store",
    "CAROUSEL": "slides slide linkedin instagram post swipe pdf document deck carusel",
    "BEFORE / AFTER": "before after comparison compare redesign old new slider makeover",
    "WEEKLY NUMBERS": "weekly monthly update numbers csv chart charts graph data statistics kpi metrics dashboard results report cifre cifrele grafic raport saptamana",
    "GAME TRAILER": "trailer teaser gameplay game steam wishlist cinematic",
    "AD IN ALL": "ad ads advert campaign formats format sizes ratios aspect versions square vertical languages language localise localize reclama",
    "CLIENT CHANGES": "client feedback changes change request revision revisions fix corrections comments notes smaller bigger louder quieter small big loud quiet too clientul modificari",
}  # fmt: skip

# Pages that answer a job as well as a recipe does: the words people use, in English and Romanian
DOORS = {
    "make": "generate generated generation possible able scratch idea nothing anything capabilities genereaza generez generam genera creeaza creez realizeaza poti stii idee zero",
    "styles": "style styles look looks expensive premium professional classy designed beautiful modern cinematic better polished viral stil stiluri scump profesionist profesional elegant frumos arate misto",
    "style:plate": "plate calm clean minimal teach explain",
    "style:editorial": "editorial magazine loud bold energetic",
    "style:glass": "glass voiceover voice-over voice over narration narrated memo faceless podcast sticla voce vocea vocal narator",
}

OPS = """OPERATIONS BY TASK for edit(ops=[{"op": name, ...}]). help("op:<name>") shows one with its options and examples; help("ops full") every signature.
PUT IN: add (media, text, shape, colour, gradient, html, generator), title (designed text, charts, counters), montage (many shots at once, on the beat), music, sound (effects), captions, visualizer (the sound as a picture), qr_code, scene3d, freeze_frame, duplicate, new_take, replace (other media, same edit), assemble_script (from takes)
CHANGE: set (any field: size, place, colour, text, volume, opacity), look, add_effect, set_effect, remove_effect, copy_attributes, edit_html, lottie, shape_operator, merge_shapes, replace_text (burned-in words)
CUT AND ORDER: split, trim, remove, delete_range, move, reorder, roll, slip, slide, insert_gap, close_gaps, split_scenes, beat_sync, group, ungroup
SPEECH: remove_silence, remove_fillers, cut_words, keep_words, bleep, hide_captions, auto_zoom, follow_words, tie_to_words, untie_words
MOVE: animate (presets in, out, loop), keyframe, zoom, camera, focus, speed, speed_ramp, reverse, make_loop
SOUND: fade, duck (music under the voice), match_loudness, add_audio_effect, remove_audio_effect, replace_audio, detach_audio, repair_sound, set_bus
BETWEEN SHOTS: transition
SCREENS AND PHONES: device, devices, taps, screen_polish, readable, annotate (arrow, box, number that stay on their element), cover (blur or hide private places; media_tool hide_private finds them), speed_dead_time
COLOUR: auto_colour, match_colour, look, crop_bars
CUT-OUTS AND MASKS: add_mask, remove_mask, matte, behind_subject
FRAMING: layout (split screen, picture in picture, grid), frame_face (a speaker by the face, room for a title), window (the speaker makes room for a list), glass (a floating frame), reframe, multicam, resize (another shape)
VERSIONS: add_sequence (copy_of), resize, save_template, apply_template, remove_template, activate, remove_sequence, nest, unnest
TRACKS AND PROJECT: add_track, set_track, remove_track, move_track, set_sequence, marker, remove_markers, set_asset, remove_asset, burn_in (timecode for review)"""


def recipes() -> dict[str, str]:
    """Name and text of every recipe."""
    return dict(line.split(": ", 1) for line in RECIPES.splitlines()[1:])


_SMALL = set(
    "a an the of for to in on with from and or my our your this that is it how do make create video videos i want need help please into some me us can you give what which "
    "un o din pentru cu la pe si sau de imi mi ne sa fa fac faci vreau as vrea acest acesta aceasta asta meu mea mei mele nostru noastra un unui unei te rog clip clipul video-ul".split()
)
_plain = lambda s: unicodedata.normalize("NFKD", s.lower()).encode("ascii", "ignore").decode()  # noqa: E731 - "generează" is "genereaza" to most people who type it


def find(job: str) -> list[str]:
    """Recipes and pages for a job described in anybody's words, English or Romanian, best first."""
    ws = [w for w in re.findall(r"[a-z0-9]+", _plain(job)) if w not in _SMALL and not w.isdigit()]
    if not ws and re.search(r"\b(make|create|give|fa|fac|vreau|clip|video)", _plain(job)):
        return ["make"]  # "make me a video" says nothing yet
    out = []
    for n, body in [*recipes().items(), *((d, "") for d in DOORS)]:
        title = re.findall(r"[a-z0-9]+", n.lower()) if n not in DOORS else []
        also = DOORS[n].split() if n in DOORS else [w for k, v in ALSO.items() if n.startswith(k) for w in v.split()]
        same = lambda a, b: a == b or (min(len(a), len(b)) >= 4 and (a.startswith(b) or b.startswith(a)))  # noqa: E731
        score = sum(3.0 if any(same(w, t) for t in title) else 2.0 if any(same(w, t) for t in also) else 0.0 for w in ws)
        if score:
            out.append((score / max(1, len(ws)) + score / 100 + (0.2 if any(re.search(rf"\b{w}", body.lower()) for w in ws) else 0), n))
    out.sort(key=lambda q: -q[0])
    return [n for v, n in out if v >= 1 and v >= out[0][0] * 0.6]


def _styles() -> str:
    """The whole looks, one line each, and what makes any of them look expensive."""
    rows = "\n".join(f'- help("style:{s.id}") {s.name}: {s.desc}. {s.when} {s.shape}. NEEDS: {s.needs}' for s in STYLES.values())
    return f"""VIDEO STYLES: whole looks, each with its steps as batches that run
{rows}
Pictures of all: catalog(kind="video_styles", preview=true). Take the style from the material and the speaker, not from fashion; show the person two when it is open.
WHAT LOOKS EXPENSIVE, in any style
- Less: one thing at a time, one bright colour, two typefaces, much room. Take out before you add.
- Sharp footage at its own rate (help("enlarge")), one light and one white over all shots (help("colour")), a clean voice (help("audio")).
- Everything lands on its word and then rests; soft landings, no bounces; the shots breathe with a slow push.
- Real things in place of decoration: the product itself, a number that changes, a hand that taps.
The rules behind it: help("taste")."""


def _index() -> str:
    return "RECIPES. help(\"<name, or the job in your own words>\") shows one:\n" + "\n".join(f"- {n}" for n in recipes())


def _short_ops() -> str:
    from ..ops.registry import all_ops

    more = [f"{o.id} ({sentence(o.doc)})" for o in all_ops().values() if not re.search(rf"\b{o.id}\b", OPS)]
    return OPS + ("\nALSO: " + ", ".join(more) if more else "")


def sentence(doc: str, room: int = 0) -> str:
    """The first sentence of a description, whole, however its lines are broken, and those after it that still fit in ``room`` characters."""
    all_ = re.split(r"(?<=[a-z0-9)\"'])(?<!e\.g)(?<!i\.e)\.(?=\s|$)", " ".join(doc.split("\n\n")[0].split()))
    out = all_[0]
    for x in all_[1:]:
        if not x.strip() or len(out) + len(x) > room:
            break
        out += "." + x
    return out.rstrip(".")


def _ops() -> str:
    from ..ops.registry import all_ops

    by: dict[str, list[str]] = {}
    for o in all_ops().values():
        ps = ", ".join((f.alias or n) + ("" if f.is_required() else "?") for n, f in o.model.model_fields.items())
        by.setdefault(o.group, []).append(f"- {o.id}({ps}{', **clip fields' if o.loose else ''}): {sentence(o.doc)}")
    return "OPERATIONS for edit(ops=[{\"op\": name, ...}]); ? = optional. Details, types and defaults: help(\"op:<name>\")\n" + "\n".join(f"{g.upper()}\n" + "\n".join(v) for g, v in by.items())


def _op(name: str) -> str:
    from ..ops.registry import all_ops

    ops = all_ops()
    if name not in ops:
        raise UserError(f"No operation {name!r}", ", ".join(ops))
    o = ops[name]
    return f"{o.signature()}\n\n{o.doc}"


def _fields() -> str:
    from ..core import model as m
    from ..ops.fields import SHORT

    out = ["CLIP FIELDS (set them with add(...) or set(...); dotted paths for nested ones)"]
    for cls in (m.Clip, m.Transform, m.Retime, m.AudioProps, m.Crop, m.Mask, m.Effect, m.Transition, m.AnimPreset, m.ShapeSpec, m.Background):
        rows = []
        for n, f in cls.model_fields.items():
            d = "" if f.is_required() or f.default is None or callable(f.default) or str(f.default) == "PydanticUndefined" else f"={f.default}"
            rows.append(f"{n}{d}" + (f" ({f.description})" if f.description else ""))
        out.append(f"{cls.__name__}: " + "; ".join(rows))
    out.append("Short names: " + ", ".join(f"{k}->{v}" for k, v in SHORT.items()))
    return "\n".join(out)


def get(topic: str) -> str:
    t = topic.strip().lower()
    if t.startswith("style:") or t in STYLES:
        from ..library.video_styles import page

        if (sid := t.removeprefix("style:").strip()) not in STYLES:
            raise UserError(f"No style {sid!r}", f"Styles: {', '.join(STYLES)}")
        return page(sid)
    table = {
        "start": START, "make": MAKE, "styles": _styles(), "taste": TASTE, "recipes": _index(), "animation": ANIM, "text": TEXT, "charts": CHARTS, "slides": SLIDES, "compare": COMPARE, "languages": LANG, "translate": LANG, "captions": CAP, "colour": COLOUR, "color": COLOUR, "audio": AUDIO,
        "masks": MASKS, "tracking": TRACK, "html": HTML, "glsl": GLSL, "record": RECORD, "private": PRIVATE, "words": WORDS, "enlarge": ENLARGE, "export": EXPORT, "troubleshooting": TROUBLE,
        "store": STORE, "icons": STORE, "app_store": STORE, "google_play": STORE, "screenshots": STORE, "listing": STORE, "stills": SERIES, "pdf": SERIES, "carousel": SERIES,
    }  # fmt: skip
    if t in ("privacy", "redact", "redaction", "gdpr", "anonymise", "anonymize", "blur", "hide", "sensitive", "personal data"):
        t = "private"
    if t in ("sharp", "sharpness", "soft", "blurry", "upscaling", "super resolution", "seedvr2", "720p", "24 fps", "frame rate", "stutter"):
        t = "enlarge"
    if t in table:
        return table[t]
    if t in ("sizes", "formats", "places"):
        from ..core import places

        return f"SIZES AND RULES OF EACH PLACE (read on the official pages on {places.READ}, unless marked UNCONFIRMED). Use the names in project_create(format=...), export_still(sizes=[...]), store(sizes=[...]) and the photo step sizes.\n" + places.table()
    if t == "ops":
        return _short_ops()
    if t in ("ops full", "ops:full", "all ops", "ops all"):
        return _ops()
    if t.startswith("op:"):
        return _op(t[3:].strip())
    if t == "clip_fields":
        return _fields()
    if t == "photo":
        from ..photo.oneshot import HELP

        return HELP
    from ..ops.registry import all_ops

    if t in all_ops():
        return _op(t)
    from ..photo import oneshot
    from ..photo.schema import STEPS, describe

    step = t.removeprefix("photo:").strip()
    if step in STEPS:
        return describe(STEPS[step])
    del oneshot
    if names := find(t):
        return (get(names[0]) if names[0] in DOORS else f"{names[0]}: {recipes()[names[0]]}") + (f"\n\nAlso: {', '.join(f'help({n!r})' for n in names[1:4])}" if len(names) > 1 else "")
    raise UserError(f"No help on {topic!r}", f"Recipes: {', '.join(recipes())}. Topics: {', '.join(k for k in table if k not in ('color', 'icons', 'app_store', 'google_play', 'screenshots', 'listing', 'pdf', 'carousel'))}, store, stills, sizes, ops, op:<name>, clip_fields, photo")
