# Feature comparison

What working editors use in Premiere Pro / After Effects, DaVinci Resolve, Final Cut Pro, CapCut / Descript and Photoshop / Lightroom, and where it is in Framewright. The inventories behind this list, with their sources and gaps, are in `docs/research/`. Counts come from the running program (`framewright doctor`, `catalog`).

## Editing

| Elsewhere | Here |
|---|---|
| Insert, overwrite, razor, ripple/roll/slip/slide, lift/extract, gaps, groups, markers, chapters | `edit` ops of the same names; one atomic, undoable batch; other tracks stay in sync |
| Nested sequences, compound clips, multiple sequences, multicam with sync by sound, cut by speaker | `nest`, `add_sequence`, `sync_offset`, `multicam` |
| J/L cuts, detached audio, replace media, duplicate, reorder | `audio.lead` / `audio.tail`, `detach_audio`, `replace` |
| Constant speed, ramps, reverse, freeze, time remap, optical flow, named velocity curves | `speed`, `speed_ramp` (12 presets), `reverse`, `freeze_frame`, `retime.remap`, `sampling: flow`, `interpolate_frames` (Apple's frame interpolation) |
| Best moments from long recordings, an edit built from a script (OpusClip, Resolve IntelliScript) | `find_highlights`, `assemble_script` |
| Interpret footage: frame rate, transparency, pixel shape, log profile | `set_asset` |
| The timeline takes its frame rate from the first footage | a project made without `fps`; `check` names footage that would stutter |
| Text-based editing, filler and silence removal, retake detection (Premiere, Resolve, Descript) | `cut_words`, `keep_words`, `remove_fillers`, `remove_silence`, `find_retakes` |
| Auto reframe with subject or speaker tracking | `reframe_path` + `reframe` |
| Beat detection, cut to beat, music remix to length | `beat_detect`, `beat_sync`, `montage`, `remix_music` |
| Media intelligence: search by what is said, seen or named; shot descriptions | `media_search`, `index_visual`, `describe_shots`, `best_frames` |
| Record an app or page (phone, desktop, iPhone simulator, this Mac) with every tap known, and record it again after the app changed | `record`, `new_take` |
| Screen recordings: a large smooth pointer, zooms as close as the text needs, tap markers, a drawn phone, tablet, laptop or browser around them, several on one line (Screen Studio) | `screen_polish`, `device`, `devices`, `taps`, `readable` |
| Waiting, typing and scrolling run faster or are cut, never speech or clicks | `screen_activity` + `speed_dead_time` |
| Times named by spoken words; edits stay on their word when the voice changes | `"at": "@word"`, `tie_to_words`, `follow_words` |
| Seamless loops, and a landing page export: silent MP4 and WebM for desktop and phone, stills, ready HTML | `make_loop`, export preset `landing` |
| Step-by-step guide from a recording, product page as material | `record(what="guide")`, `record(what="product_page")` |
| Whole looks for a video, each with its steps as batches that run | 3 video styles: `plate`, `editorial`, `glass` (`catalog(kind="video_styles")`, `help("style:<id>")`); `help("make")` says what can be made here and what comes from elsewhere |
| Templates with placeholders, one video per row of a table (CapCut templates, data-driven graphics) | `save_template`, `apply_template(rows="people.csv")` |
| Project history | Undo/redo (200 steps), named snapshots, before/after comparison |

## Picture

| Elsewhere | Here |
|---|---|
| Video effects | 382 effects with 1,447 presets: colour, light, film, blur, distort, glitch, retro, stylise, texture, detail, keying, layer styles, screen, depth, 360 |
| Transitions | 672 (172 own, tuned, with presets; 500 from the open gl-transitions collection), including morph cut |
| Generators, backgrounds, a particle emitter with 13 presets, overlays | 103, all resolution independent |
| Keyframes on everything, 30+ eases, bezier, spring, spline paths, expressions, audio-reactive values | every numeric or colour field; `audio("bass")` in expressions |
| Transform, 2.5D rotation, corner pin, parenting, null objects, camera, motion blur, track mattes, 33 blend modes, adjustment layers | same names in the clip fields and ops |
| Masks (shape, path, gradient, brush, text, luma, colour), animated and tracked, on clips or on single effects | `add_mask` |
| Magic mask, roto brush, object mask, subject cut-out, background removal | `remove_background`, `segment_object` (points, box or words) |
| Point, object, planar and face tracking; attach graphics; blur faces | `track`, `detect_faces`, `follow`, tracked masks |
| Stabiliser, super scale, noise reduction, deflicker, deinterlace, motion blur, depth map, depth of field, 3D photo | `stabilize`, `upscale`, `denoise_video`, `deflicker`, `deinterlace`, `motion_blur`, `depth`, `depth_blur`, `depth_parallax` |
| Object removal / content-aware fill | `inpaint` for stills and video |
| Replace text that is burned into a video or photo | `burned_text`, `remove_text`, `replace_text` |
| QR codes, read back before they are placed | `qr_code` |
| Private data in recordings and screenshots (e-mails, phones, cards, IBAN, CNP, keys, names, faces) is searched and covered so that it cannot be undone; uncertain moments come back as pictures. Covers stay until removed by name, in every film, still, PDF, store picture and copy; copies that show things elsewhere are held back until searched. The original files, speech and earlier exports are not changed. Give the names you know, and look before publishing | `hide_private`, `cover` |
| A speaker framed by the face, with room above the head for a title; a speaker who shrinks into a window while a list opens; footage in a floating glass frame over its own light | `frame_face`, `window`, `glass` |
| Arrows, boxes, underlines and numbers that stay beside their element while the picture zooms or scrolls | `annotate` |
| A pointer that becomes a hand over buttons, or your own picture | `screen_polish` |
| Screenshots of the real app in every language, size and theme, with the places of its elements | `record(what="stills")`, step `shot` |
| A page prepared before it is filmed: stored values, fixed date, canned network answers | `record(options={"setup": {...}})` |
| Canvas and WebGL games filmed picture by picture, nothing dropped | `record(options={"exact": true})` |
| Android recordings and stills with the log of taps (not yet tried on a device) | `record(what="android")` |
| Screen and webcam recorded together, the webcam laid into a corner (camera not yet tried) | `record(options={"camera": true})`, `facecam` |
| Charts that keep their data and follow their file: bars, columns, line, area, donut, progress, big number, table, race | `chart`, `update_charts` |
| Before and after that aligns itself, with a moving divider, side by side or as a fade | `before_after` |
| Slides of text that fit themselves in every shape | `slides` |
| One film, all languages: texts out, translations in, one export | `interchange(options={"texts": [...]})`, `export(versions="languages")` |
| Click in the viewer, leave a note, and the agent knows what "this one" is | `viewer` |
| App Store and Google Play pictures in every size and language from one call, in six designs, laid out for fastlane; app previews; a check of the folder | `store` |
| App icons for iOS, Android and web from one mark, with warnings about small sizes and safe zones | `store(what="icons")` |
| One design as many stills, in other shapes, or as a searchable PDF (LinkedIn carousel) | `export_still(sequences=..., rows=..., sizes=...)` |
| 3D titles and scenes: extruded text, shapes, imported .glb models with their animation, materials, glass, lights, shadows, a keyframed camera | `scene3d`, framed automatically |
| Shape operators and path morphing: merge, offset, round, pucker, zigzag, twist | `shape_operator`, `merge_shapes` |
| Audio spectrum, waveform and podcast visualisers that show the real sound | `visualizer` |
| Lottie animations with replaceable text and colours | `add`, `lottie` |
| Camera tilt and orbit, depth of field, rack focus, parallax | `camera`, `focus` |
| Expressions that read other clips | `clip("title").x` |
| Timecode, clip and frame burn-in for review copies | `burn_in` |
| Custom effects (Fusion, plug-ins) | GLSL effects and generators written in place, HTML/CSS/JS clips captured frame-exact with alpha |

## Colour

Primaries, wheels, log wheels, curves, hue curves, HSL mixer, secondaries, power windows, LUTs (.cube, .3dl), 147 looks, film grain, halation, bloom, scopes with numbers (`view scopes=true`), auto correction (`auto_colour`), shot matching (`match_colour`), log and HDR input (S-Log3, V-Log, LogC3/4, C-Log3, Apple Log, F-Log2, D-Log, HLG, PQ), HDR10 and HLG export.

## Text

120 designed title templates, 53 word-timed caption styles that follow every later cut, titles whose words stand on the moment they are said and go behind the person by themselves (`title(at="@word", behind=true)`), captions beside the speaker's face, numbers that roll like wheels, per-letter/word/line animation (114 animation presets), gradients, multiple strokes, extrusion, curved and path text, counters, typewriter, picture-filled letters, emoji, right-to-left and Asian scripts, over 2,100 font families (1,955 Google Fonts by name; new videos start with TikTok Sans). Two languages on screen at once. Subtitles in and out: SRT, VTT, ASS, TTML, a soft track per language. Translation offline or by the agent.

## Sound

48 kHz float mix in stereo or 5.1 surround with tracks, buses, shared effect sends, ducking, automation, crossfades; 155 effects with 550 presets, VST3 and Audio Unit plug-ins; loudness targets with true-peak limiting; voice isolation, studio sound, repair of a single cough or ring (`repair_sound`), dereverb, stem separation; 272 synthesised sound effects and 21 music styles composed to length, free of claims; voice-over with the voices of your ElevenLabs account, with exact word times, Romanian prices and dates read right, the price told before anything is paid and nothing paid for twice (`tts`); dubbing of a clip or a whole video into another language with music and effects kept and captions included (`dub`); speech to text (measured word error rate 5.2 % English, 8.6 % Romanian on 20 clips each).

## Photos

65 one-shot steps and 42 recipes for single files and batches (`photo`): RAW, tone, colour, local adjustments, retouching, cut-outs, product backgrounds, perspective, sky replacement, HDR and panorama merge, focus stacking, passport and platform sizes; layered work in photo projects with every effect, mask and blend mode; PSD in and out. Your own recipes and Lightroom .xmp presets, caption, copyright and keyword metadata, Display P3, Adobe RGB, ProPhoto and CMYK output with soft proof, and sorting a whole shoot by sharpness, eyes, exposure and similarity (`cull`).

## Delivery and exchange

44 export presets (MXF, H.264, HEVC, AV1, ProRes, DNxHR, VP9, alpha, GIF, WebP, HDR, platform presets, size targets, audio only). Several versions in one job, separate stems for a sound mix. Only changed parts render again. A clip's own grade as a .cube. Timelines to and from Final Cut Pro, DaVinci Resolve and Premiere Pro (FCPXML, XML, OTIO, EDL), with a list of what a format could not carry.

## Why it suits an agent better than the big applications

- **It can do everything through the interface.** DaVinci Resolve's scripting API cannot split clips, keyframe the edit page, ramp speed, set colour wheels or curves, set effect parameters, drive the mixer or undo (`docs/research/resolve-fcp.md`). Here each of those is an operation.
- **It can see and hear.** Every edit can return frames from the export renderer; dense ranges show motion; `listen` draws the mix, stems, spectrogram and words; `check` finds gaps, flashes, text off screen or over faces, cuts inside words, clipping, masked voices.
- **It cannot be told a story.** Replies list what changed clip by clip, an edit that changes nothing says so, wrong names are errors with suggestions, exports are measured from the written file.
- **Batches are atomic and undoable**, projects are plain JSON, results are deterministic, no window has to be open, nothing hangs on a dialog.
- **27 tools, not hundreds**, with everything else found through `catalog` and `help`.

## What it does not do

- Generate footage from a prompt (Generative Extend, text to video). Extending a shot means looping, freezing or slowing it. Clips made elsewhere can be imported; `help("make")` says where they come from.
- Decode BRAW and R3D camera files, or run Premiere/After Effects/OFX picture plug-ins. Convert the footage first.
- Fluid, cloth and collision simulations, or node graphs like Fusion. Particles follow gravity, wind and drag, but do not bump into things.
- Dolby Atmos and other object or height formats. Surround is 5.1.
- Dolby Vision metadata.
- Change people's faces or bodies: no face swap, lip sync, voice cloning or reshaping.
- Speak without an ElevenLabs account. The local voices were not good enough and are gone; only the text of a voice-over ever leaves the Mac.
- Collaboration, cloud, stock library subscriptions. There is no built-in stock footage; bring your own or use licensed sources.
- Hand editing in the viewer: it only shows. Fine manual work happens in Final Cut, Resolve or Premiere after an interchange export.
