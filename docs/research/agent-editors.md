# Agent-driven video/photo editors: facts

Checked 2026-12-23. Stars and dates come from the GitHub API on that day. "Visual feedback" means how the agent can see its own result.

## Overview

| Project | Stars | Licence | Kind | Visual feedback |
|---|---|---|---|---|
| heygen-com/hyperframes | 112k | Apache-2.0 | HTML→video renderer + skills + Studio app + hosted MCP | `snapshot` PNGs (contact sheet), `check --json` (lint, runtime, layout, contrast), `compare`, `measure` |
| remotion-dev/remotion (+ skills 10k) | 81k | custom (company licence); skills repo has no licence file | React→video library | render stills/preview in Studio (no agent-specific loop verified) |
| ahujasid/mcp-for-blender (3D, reference only) | 41k | GPL-3.0 | MCP | not checked |
| browser-use/video-use | 33k | MIT | Claude Code skill over ffmpeg | `timeline_view` PNG (filmstrip + waveform + words) on demand; self-eval on the render at every cut, max 3 loops |
| palmier-io/palmier-pro | 15k | GPL-3.0 up to v0.7.6; later binaries proprietary (latest v1.1.0) | native macOS 26 NLE with built-in MCP | `inspect_timeline` composited frames (default 6, max 12), `inspect_media`, `capture_frame`, `inspect_color` scopes + frame |
| samuelgursky/davinci-resolve-mcp | 4.9k | MIT | MCP over Resolve scripting API | `timeline_frame`; `media_analysis` returns frame paths the host reads, then `commit_vision` |
| GuanYixuan/pyJianYingDraft | 5.3k | Apache-2.0 | draft-file library (base of most CapCut tools) | none |
| FireRed-OpenStoryline | 3.8k | Apache-2.0 | own agent + MCP + web UI | VLM clip understanding (`understand_clips`); render-check loop not found |
| sun-guannan/VectCutAPI | 2.4k | Apache-2.0 | CapCut/JianYing draft HTTP API + MCP | web preview player (for the human); no agent image tool |
| Hommy-master/capcut-mate | 2.3k | Apache-2.0 | JianYing draft REST API + cloud render | none found |
| alisaitteke/photoshop-mcp | 1.2k | MIT | MCP over ExtendScript/UXP | `photoshop_get_preview`, `photoshop_get_state` |
| hetpatel-11/Adobe_Premiere_Pro_MCP | 1.1k | MIT | MCP + CEP panel | `export_frame` / `capture_frame` |
| DaxPerera/after-effects-mcp | 1.1k | MIT | MCP | not checked |
| mikechambers/adb-mcp | 767 | MIT | Photoshop/Premiere/AE/AI/ID proof of concept | `get_document_image`, `get_layer_image` (JPEG) |
| leancoderkavy/premiere-pro-mcp | 688 | MIT | MCP + CEP/UXP | `capture_frame` (base64), review-frame export |
| video-creator/ffmpeg-mcp | 163 | MIT | ffmpeg MCP | frame extraction to disk; `play_video` (human) |
| egoist/ffmpeg-mcp | 123 | none | ffmpeg MCP | none |
| Also seen | — | — | poseljacob/agentic-video-editor 543, gimp-mcp 354, mrbuslov/capcut-ai-editor 133, AMMIROSOH/Kdenlive-mcp 28, WyattBlue/auto-editor 6.5k (CLI), mli/autocut 7.9k (CLI), diffusionstudio/core 1.2k | not opened |

## Tool surfaces

### Palmier Pro (last GPL source, `ToolDefinitions.swift`)
- Transport: HTTP MCP at `127.0.0.1:19789/mcp`; app must be open. macOS 26 + Apple Silicon only.
- Project/timeline: manage_project, get_timeline, inspect_timeline, create_timeline, set_active_timeline, manage_markers, set_project_settings, export_project, manage_exports
- Media: get_media, inspect_media, search_media (on-device visual + spoken), import_media, capture_frame, organize_media
- Clips: manage_tracks, manage_clip_links, add/insert/move/remove/split_clips, ripple_delete_ranges, swap_clip_media, set_clip_properties, copy_clip_settings, set_keyframes, apply_layout, sync_clips, undo
- Multicam: manage_multicam, change_cam, get_multicam
- Speech/music: get_transcript, remove_words, remove_silence, detect_beats
- Text/look/audio: add_texts, update_text, add_captions, apply_color, apply_effect, inspect_color, denoise_audio (DeepFilterNet3)
- Generation (paid account): list_models, generate_video/image/audio, upscale_media
- Meta: send_feedback, read_skill, manage_skills
- Design details: ranges are `[start,end)` frames; inspected stills carry a 0–1 coordinate grid; transcripts capped at 400 segments.

### DaVinci Resolve
- samuelgursky: 37 compound tools (action parameter) or 390 granular (`--full`); second "advanced" server with 18 offline tools on .drp/.drt/.drx. Studio needed for external scripting; free edition only via in-app bridge up to 21.0.x (21.1 moved Python scripting to Studio).
- Has source-safe analysis, Whisper transcription, optional open_clip similarity, librosa beat plans, a local control panel.
- Blackmagic's own MCP ships in Resolve Studio 21.1 (2026-09): Studio only, set up via File > Setup AI Assistants; bounded by the scripting API. Tool count not confirmed from an official source.

### Premiere / Photoshop / Adobe
- hetpatel: 284 tools hidden behind `search_tools` / `get_tool_schema` / `invoke_tool`. CEP panel is the supported bridge.
- leancoderkavy: 453 core tools; preview→confirm tokens, receipts, operation ledger, recovery lock.
- photoshop-mcp: 128 tools (111 atomic + 17 one-step recipes, each one undo step); built-in chat UI; `photoshop_execute_script` escape hatch.
- Adobe first-party: AI Assistant in Premiere, Photoshop, Illustrator, InDesign, Frame.io (public beta since 2026-06-18), After Effects private beta; Firefly AI Assistant; third-party model access (e.g. Claude) announced as a plan. Premiere tasks listed: bins, batch rename, find interview questions, markers, starting assembly. No public failure reports found.

### CapCut / JianYing
- VectCutAPI MCP (11 tools): create_draft, add_video, add_audio, add_image, add_text, add_subtitle, add_effect, add_sticker, add_video_keyframe, get_video_duration, save_draft. Output is a draft folder to import, or cloud render.
- capcut-mate: REST (create/save/get_draft, add_videos/images/audios/captions/effects/sticker/keyframes, gen_video + status). Render is cloud-side or in the JianYing client; skill + Coze plugin.
- pyJianYingDraft: draft generation on macOS/Linux, but export is Windows-only; auto-export needs JianYing ≤6 (7+ hides UI controls); JianYing 6+ encrypts drafts (template mode limits).

### ffmpeg MCPs
- video-creator: find_video_path, get_video_info, clip_video, concat_videos, play_video, overlay_video, scale_video, extract_frames_from_video (and more).
- egoist: `speed_up`, `extract_audio` only in the part of tools.ts read.

### video-use
- Not an MCP: skill + Python helpers. Transcript (ElevenLabs Scribe, **cloud API**) packed to ~12 KB markdown; `timeline_view.py <video> <start> <end>`; EDL → render.py; HyperFrames/Remotion/Manim/PIL overlays via parallel sub-agents; `project.md` memory; rules: never cut inside a word, subtitles last, confirm plan before cutting.

### HyperFrames
- Composition = HTML/CSS/JS with `data-*` timing; deterministic MP4 render; Node 22.19+ and FFmpeg.
- CLI for agents: lint, check, snapshot (`--at`, `--range`, `--zoom`, `--angle`, `--against`), keyframes, compare, audio, measure (face, hands, ink, cuts, events, frames), transcribe, tts, remove-background, history/undo, render.
- Studio app/browser with its own agent; hosted MCP connector. Free plan; Pro $25/month.

### FireRed-OpenStoryline
- Pipeline nodes: load_media, search_media, split_shots, understand_clips, filter_clips, group_clips, asr, speech_rough_cut, generate_script, generate_voiceover, select_bgm, recommend_effects, plan_timeline(_pro/_ai_transition), generate_ai_transition, render_video. MCP server: `python -m open_storyline.mcp.server`.

### Descript Underlord (closed, hosted)
- Chat co-editor inside Descript; usage billed in AI credits and media minutes; same prompt can cost differently between runs.

## Complaints from issue trackers (top editor repos by stars)

### HyperFrames (101 open)
- Silent success: `snapshot` returns ok with background-only frames when the script throws (#10034); `render` exits 0 and drops media, even the voice track (#10521); a render one frame short passes validation (#10458).
- Preview ≠ render ≠ snapshot: shader transitions black in snapshot only (#10696); `tl.labels` undefined in render (#9607); HDR render drops CSS effects (#9774); MP4 export drops box-shadow/outline (#10032).
- Performance/stalls: blurred render stalls on zoom (#9744); PageScriptBusyError (#10287); frontend performance (#9690).
- Requested: live preview context (playhead, selected frame) for MCP agents (#10622).

### video-use (40 open; many spam issues)
- Audio click and A/V drift at every join from `-c copy` AAC concat; asks for automatic boundary QC (#162).
- HDR clips with missing transfer tags skip tone-map or crash (#190); loudnorm crash on silence (#188); portrait detection wrong on ffmpeg 4.4 (#232).
- Subtitle burn-in crashes on a macOS install and renders tofu for non-Latin (#118); non-ASCII path/stdout crashes on Windows (#193, #125).
- Cloud dependency/privacy: ask before uploading audio to ElevenLabs, don't collect the key in chat (#240).
- Wants extraction of important frames (#95), persisted project context (#184).

### Palmier Pro
- App freezes / MCP unresponsive during multi-step agent edits (#58); NSUndoManager crash during agent edits (#320); save deadlock via `manage_snapshots` (#587).
- Agent args crash the app (#200, #264) or out-of-range values accepted (#143).
- Every MCP call, even read-only, stops playback (#107); `manage_tracks` mis-targets; headless/unattended use unclear (#302).
- Export: audio drift on speed ≠1× (#581), crackles at 29.97 (#594), export hangs at 0% CPU (#585), deep-seek hang 4K60 (#68).
- Captions timed by character share, not word times; no words-per-caption control (#91).
- Wants: XML/FCPXML interchange, HDR, chroma key, compound clips, more audio tools, BYOK/other LLMs, Windows/Intel/Sequoia.

### davinci-resolve-mcp (6 open)
- Resolve API returns success while doing nothing: SetPosition, ExportFrame, DeleteGaps etc. (#336); drx grade apply "success" that deletes the timeline (#318); append "correct" but renders ~0 frames (#164).
- Tools bind to whatever timeline is current; concurrent agent can redirect a write (#408, #382); unknown params silently ignored (#320, #372).
- Failed calls returned `isError:false` (#321).
- Long jobs: no progress, false "done", modal dialogs block scripting and are only visible by screenshot (#446); hung renders (#431).
- Crashes of Resolve itself (#335, #155); heavy CPU use (#290); install friction (Python discovery, Windows encodings).

### Other trackers
- photoshop-mcp: `ok:true` with no pixel change (#116, #124); modal dialogs freeze the bridge permanently (#117); Camera Raw not awaited (#121); version/locale/OS breakage (#122, #72, #40).
- Premiere (both): frame export fails on Premiere 27 (hetpatel #144, leancoderkavy #994); CEP signature/panel failures after updates (#119, #121, #145); actions report success that didn't happen (#104, #116, #131); recovery lock stuck (#1060, #1064); EDL timecode drift at 23.976 (#1061).
- adb-mcp: connection/plugin load failures, non-English Photoshop breaks (#34), real errors hidden (#35).
- VectCutAPI: black screen in CapCut (#48), effect/sticker segments silently dropped on load+dump (#71), rounding causes SegmentOverlap (#84).
- capcut-mate: core code server-side complaint (#2), Mac package "damaged" (#55, #56).
- FireRed: tens of GB install (#80), 4K input rendered 608×1080 (#31), hangs with no error (#46).
- remotion-dev/skills: broken sub-skill links after install (#24), doc errors on trim units (#15, #19); no licence (#28). Remotion core: Studio/web-export rendering fidelity bugs.
- Underlord (feedback board): reports success while failing; can't keep custom layouts/fonts; can't chain multi-step tasks; transcript extraction needs exact contiguous text.

### Outside reports (vendor blog, unverified)
- Selects (competitor) on Claude cutting long interviews: claimed duration 299 s vs actual 578 s; 11/11 cuts split sentences; ~120 ms word-edge error (~4 frames at 30 fps); no multicam speaker mapping, no mic choice, no B-roll knowledge; $5–12 and 15–40 min per job.

## Recurring complaints and gaps
1. **False success.** Tool says ok, nothing changed or output is broken (Resolve, Photoshop, Premiere, HyperFrames, Underlord). Read-back verification is rare.
2. **Agent is visually blind or nearly so.** Text/transcript-first; few sampled stills; no tool can watch motion or hear audio. CapCut/ffmpeg tools give no image feedback at all.
3. **Preview ≠ export.** Frame-check path differs from the final render path.
4. **A/V timing defects at export:** drift, clicks, crackle, frame rounding, 29.97/23.976 errors.
5. **Fragile host bridges:** CEP/ExtendScript/UXP/Scripting API break on app, OS or locale updates; modal dialogs deadlock; install is a top failure class.
6. **State and targeting hazards:** implicit "current timeline/document", silently ignored params, concurrent agents, no transactions; weak undo/recovery.
7. **Crashes, hangs, long jobs without progress**; playback interrupted by agent reads.
8. **Silent input loss** (dropped media, segments, effects).
9. **Tool-surface bloat** (284–453 tools) pushing servers to search/invoke or compound-action patterns.
10. **Vendor lock and cost:** paid host app (Resolve Studio, Adobe), closed/encrypted formats (JianYing 6+), cloud render/transcription, credits, privacy of uploads.
11. **Editorial quality:** cuts mid-sentence, duration arithmetic errors, over-aggressive retake removal, weak multicam/B-roll judgement.
12. **Text rendering:** caption timing not word-accurate, non-Latin fonts missing.
13. **Weak macOS-local story:** CapCut export Windows-only; video+photo in one agent editor not found.

## sources
- GitHub API/READMEs/issues: github.com/{heygen-com/hyperframes, remotion-dev/remotion, remotion-dev/skills, browser-use/video-use, palmier-io/palmier-pro, palmier-io/palmier-skills, samuelgursky/davinci-resolve-mcp, FireRedTeam/FireRed-OpenStoryline, sun-guannan/VectCutAPI, Hommy-master/capcut-mate, GuanYixuan/pyJianYingDraft, alisaitteke/photoshop-mcp, hetpatel-11/Adobe_Premiere_Pro_MCP, leancoderkavy/premiere-pro-mcp, mikechambers/adb-mcp, video-creator/ffmpeg-mcp, egoist/ffmpeg-mcp}
- https://www.cined.com/davinci-resolve-21-1-released-ai-assistant-integration-via-mcp-individual-hdr-trims-and-python-scripting-moves-to-studio/ (first 100k chars)
- https://feedback.descript.com/feature-requests/p/problems-with-new-underlord-ai-features
- https://tryselects.com/blog/can-claude-edit-videos/
- Search-result summaries only (pages not opened): Adobe news/blog 2026-06-18 releases, Descript help center, eesel.ai Palmier reviews, chasejarvis.com Underlord review

## not verified
- Nothing was installed or run; tool behaviour is from docs, source and issue text.
- Issue samples are the newest 40–100 per repo, titles mostly; only a few bodies read. Open/closed state matters: many listed bugs are already fixed.
- Official Resolve MCP and Adobe assistant tool lists, and how they show frames to the model.
- After Effects, Blender, GIMP, Kdenlive MCPs: not opened.
- Palmier tool list is from the last GPL source; current v1.1.0 may differ.
