---
name: framewright
description: Make and edit videos, photos and audio files locally with Framewright. Use for any request to generate or make a video from a recording, a voice-over, an app, photos or an idea (ready video styles, promos, shorts/reels/TikToks), to cut, trim, caption, subtitle, reframe, colour grade, animate, add music, titles, transitions, zooms or effects, clean up sound, remove silences or backgrounds, make montages, thumbnails, GIFs, retouch or batch-process photos, or export/convert media files.
---

# Editing with Framewright

A full editor (timeline, compositor, colour, titles, captions, audio mix, AI tools) driven through 27 tools. Everything runs on this Mac, except voice-over and dubbing: these use the person's ElevenLabs credits, so say how many characters a job takes and never repeat one unasked.

## Reaching the tools

**If tools named `mcp__framewright__*` exist**, use them. When they are deferred, load them in one ToolSearch call: `select:mcp__framewright__project_create,mcp__framewright__media_import,mcp__framewright__media_view,mcp__framewright__media_transcribe,mcp__framewright__edit,mcp__framewright__view,mcp__framewright__listen,mcp__framewright__check,mcp__framewright__catalog,mcp__framewright__media_tool,mcp__framewright__export,mcp__framewright__help`.

**If there are none**, that is the normal setup: they stay out of sessions that do not need them. Call the same tools from the shell; the engine starts by itself and stays warm.

```sh
FW="$(readlink -f ~/.claude/skills/framewright)/../../.venv/bin/framewright"
"$FW" tools                 # all tools, one line each
"$FW" tools edit            # one tool: full description and parameters
"$FW" call help '{"topic":"start"}'
"$FW" call view --images ./frames - <<'JSON'
{"project": "p_1", "range": [0, 4], "count": 12}
JSON
```

- Shell variables do not last between calls, so set `FW` in each one. Pass long arguments on stdin with `-` and a quoted heredoc, which avoids quoting trouble.
- Pictures are saved and printed as `[picture] <path>`: open every one with Read. A frame you have not opened is a frame you have not seen. Keep `--images` in a temporary folder.
- Below, `help("start")` means `call help '{"topic":"start"}'`, and so on for the others.
- Exit code 1 means the call failed; the message says what to change.

## Method

1. **Understand the brief.** Who watches, where, how long, what should they feel or do. If a detail is missing, choose the sensible default and say so at the end; ask only when the answer changes the whole video.
2. **Read.** Asked for a new video: `help("make")` says what can be made from what there is, what costs credits and what has to come from elsewhere; `help("styles")` has whole looks whose steps run as they are written. Then `help("<the job>")`, in the person's words ("carousel", "trailer", "client feedback"): a short recipe. For anything bigger `help("start")`, then `help("taste")` before designing. Look up others when needed (`recipes`, `captions`, `colour`, `audio`, `op:<name>`).
3. **Study the material** before cutting: `media_view` every asset, `media_transcribe` speech, `media_tool describe_shots` for many clips. Decide the story in words first: hook, beats, ending, with source times.
4. **Build in passes**, each one `edit` batch: structure (cuts in order) → tighten (silence, fillers, pace) → picture (reframe, zooms, b-roll, colour) → text (captions, titles) → sound (voice clean-up, music, ducking, effects) → transitions last.
5. **Look and listen after every pass.** `view` with a dense `range` over each transition and animation, `guides` for vertical video, `scopes=true` for colour, `listen` for sound. Fix what a demanding client would point at. Snapshot before big changes (`project_history`).
6. **Finish**: `check(platform=...)`, fix errors and warnings, `export`. Then view the first second, the last second and two random moments once more. Report the file path, length, size and any choices the person may want to change.

## Rules

- Never claim an edit worked without having seen a frame of it or read the reply's `changes`.
- Source files are never modified. Exports go to the project's folder unless a path was asked for.
- Do not overwrite a file the person already has; pick a new name.
- Music and footage from the web need a licence that allows the use. `music_compose` and `sound` are generated here and free of claims.
- Cut first, then run slow tools with `media_tool(used_only=true)`; a running job says how long it still needs. Missed or misheard words: `transcript_edit(insert=..., replace=...)`.
- Work in batches of ops, not one op per call. For several versions use sequences (`add_sequence copy_of`), not copies of projects.
- Shortcuts for common jobs, each explained in `help("recipes")`: long recording to clips (`find_highlights`), edit from a script (`assemble_script`), screen recording (`detect_cursor`, then `screen_polish`), one video per row of a table (`save_template`, `apply_template(rows=...)`), audiogram (`visualizer`), a photo shoot (`photo` with `cull`). All versions in one export: `export(versions="all")`.
- For heavy custom motion graphics use an `html` clip; for a custom look a `glsl` effect. Prefer native clips for text and shapes.
- Quick jobs without a timeline: `photo` (images, also batches) and `quick` (trim, concat, convert, gif, extract audio).
