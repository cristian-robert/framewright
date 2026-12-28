# Framewright

A local video, audio and photo editor whose user is an agent. Claude Code drives it over MCP; you watch in the browser or just get the file. No account and no cloud, with one exception: voice-over uses your own ElevenLabs key (`framewright key add elevenlabs`, kept in the macOS Keychain).

## Install (Apple Silicon Mac)

```sh
./setup.sh           # ffmpeg, Python packages, fonts, native helpers, check
./setup.sh claude    # add the skill to Claude Code, for all projects
```

Then start a new Claude Code session anywhere and ask for a video: *"Take ~/Movies/interview.mov, find the best 40 seconds, make a captioned vertical short with music."* Or only *"make me a promo video"*: `help("make")` tells the agent what can be made from what there is, `help("styles")` holds whole looks whose steps run as they are written.

### On demand, or always at hand

`./setup.sh claude` adds only the skill, so a session that never edits media carries one short description and nothing else. When a request needs it (or you type `/framewright`), Claude reads the skill and calls the tools through the command line.

In a project where you edit all the time, add the MCP server too. Pictures then arrive directly in the conversation instead of as files to open. Run in that project's folder:

```sh
claude mcp add framewright -- /path/to/framewright/.venv/bin/framewright mcp
```

`claude mcp remove framewright` in the same folder takes it out again. This folder has it already, through `.mcp.json`.

Words in a new video are set in TikTok Sans until you choose another font or give the project a brand kit; older projects keep theirs. After an update, `./assets/get_fonts.sh` fetches fonts that were added.

AI models download on first use into `~/Framewright/models` (`./setup.sh models` fetches them ahead of time). Projects, cache and exports live in `~/Framewright`; set `FRAMEWRIGHT_HOME` to move them.

### Moving to another Mac

1. On the new Mac, install [Homebrew](https://brew.sh) and the Xcode command line tools (`xcode-select --install`). The helpers need macOS 26.
2. Clone the repository, or copy this folder. The repository leaves out `samples/` (test footage and example results); the copy keeps it, and some tests need it. `.venv` and `bin` are rebuilt there, so leave them out:
   `rsync -a --exclude .venv --exclude bin framewright/ newmac:framewright/`
3. Run `./setup.sh`, then `./setup.sh claude`, and start a new Claude Code session.
4. Optional: copy `~/Framewright/models` (about 9 GB) to skip the downloads, and `~/Framewright/projects` to take your projects along. Projects point to their footage by path; the `interchange` tool can export one as a `.zip` with its media.

`samples/results` (not in the repository) holds what separate Claude sessions made with these tools from a short request, to show what to expect: a teaser, an animated explainer in Romanian, a product demo from a screen recording, an audiogram, personalised greetings and photos.

## Pieces

| Part | Where |
|---|---|
| Project document, keyframes, time mapping, undo | `src/framewright/core` |
| Compositor: Metal-backed OpenGL, GLSL effects, Skia + HarfBuzz text | `src/framewright/render` |
| Mixer, audio effects, synthesised sounds and music | `src/framewright/audio` |
| Edit operations (the agent's verbs) | `src/framewright/ops` |
| Captions, titles, animations, looks | `src/framewright/library` |
| Speech, vision and enhancement tools | `src/framewright/ai`, `swift/` |
| Final Cut, Premiere, Resolve, OTIO, EDL, subtitles | `src/framewright/interchange` |
| MCP + REST daemon, live viewer | `src/framewright/server` |
| Skill for Claude Code | `skills/framewright` |

With the MCP server added, Claude Code runs `framewright mcp`, a small bridge that starts one shared daemon (127.0.0.1:4756) and forwards calls to it, so every session uses the same warm engine. `framewright call` uses that daemon too. The daemon answers this computer only.

## Command line

`framewright open` (live viewer) · `status` · `stop` · `tools [name]` · `doctor` · `models` · `call <tool> '<json>'`

## Adding to it

A new effect, transition or generator is one GLSL block with a JSON header (`docs/dev/shaders.md`); put your own in `~/Framewright/custom/effects`. A new operation is one Python function in `ops/`. A new media tool is one function in `ai/tools_*.py`. Each shows up in the catalogue and help by itself.

Tests: `.venv/bin/python -m pytest`. `docs/features.md` compares the feature set with Premiere, Resolve, Final Cut and CapCut.

## Licence

Copyright (C) 2026 cristian-robert. Framewright is free software under the [GNU General Public License](LICENSE), version 3 or later.

Parts that others made keep their own licences: the transitions from [gl-transitions](https://github.com/gl-transitions/gl-transitions) (`src/framewright/render/shaders/transitions/gl/LICENSE`), three.js (`assets/three/LICENSE`), lottie-web (`assets/lottie/LICENSE`), code from ACE-Step (`src/framewright/ai/ACE-STEP-LICENSE`). The preview pictures come from "Tears of Steel", (CC) Blender Foundation, mango.blender.org, CC BY 3.0 (`assets/preview/README.txt`). Fonts and AI models are not part of this repository; `setup.sh` and the program download them, each under its own licence.
