# Writing effects, transitions and generators

Files: `src/framewright/render/shaders/{effects,transitions,generators}/*.glsl`, many shaders per file. The loader and header format are documented at the top of `src/framewright/render/registry.py`; helpers you can call are in `shaders/core/common.glsl` (read it first, do not redefine its names). Working examples: `effects/starter.glsl`, `transitions/basic.glsl`, `generators/basic.glsl`.

Rules
- GLSL 410. `uv` is 0..1 with the origin **top-left, y down**. `res` = buffer px. Colour is gamma-encoded Rec.709, half float: values above 1 are legal, never clamp the picture unless the look needs it. Use `toLin`/`toSrgb` when light must add up physically (bloom, blur-like gathers, exposure).
- `effect()` receives and returns **premultiplied** alpha. Transparent layers (text, cut-outs) must keep correct alpha: effects that spread outward set `"expand"` (canvas px expression of params) and write alpha.
- `grade(vec3 c, vec2 uv)` for pure colour effects (straight alpha handled for you).
- Px params: declare `"unit":"px"`; the uniform is already scaled to the buffer. Never hard-code pixel sizes: multiply by `uscale` so a 0.5x preview equals the export.
- Params arrive as `p_<name>`; `enum` as an int index; `bool` as int 0/1; `color` as vec4; `asset` as sampler `p_<name>` + `has_<name>`.
- `curve` params are lists of [x,y] points; sample with `texture(p_name,vec2(x,.5)).r` when `has_name==1`.
- Effects that only make sense on transparent layers (strokes, shadows, edges) set `"needs_alpha":true`; test them with `--img cutout`.
- Animated effects use `time` (clip seconds) or `T` (sequence seconds) and must be deterministic: randomness only from the hash/noise helpers, `seed`, `frame`.
- Big blurs: use `"inputs"` (GPU pyramid), not huge loops. Keep loops under about 64 taps.
- Every param needs a default that already looks good, sensible min/max and a short `desc` when the name does not say it all. Defaults must be visible but tasteful.
- `presets` are named variations a user would pick from a menu ("warm", "strong", "VHS 1985"). Give 2 to 6 to anything with a range of looks.
- Generators can see the sound that plays: `"sound":{"bands":"bars"}` (spectrum, as many bands as param `bars`), `{"envelope":"bars","window":"seconds"}` (loudness along time) or `{"samples":512,"window":"window"}` (the wave). They get the shared params (source, low, high, attack, release, range, boost) and `band(i)`, `bandAt(x)`, `wave(i)`, `waveAt(x)`, `nbands`, `nwave`; see `render/sound.py` and `generators/sound.glsl`. `"glow":["glow","glow_size"]` adds a halo, `"expand"` room around the box (`content` is the box itself).
- `tags`: extra search words (other names used in Premiere, Resolve, CapCut).
- Transitions: exactly A at progress 0 and exactly B at progress 1. Use `getFrom/getTo` (edges repeat), `getFromZ/getToZ` (transparent outside), `getFromM/getToM` (mirrored). `ratio` = width/height. `dur` in the header is the suggested length in seconds.

Check your work
- `.venv/bin/python -m framewright.dev.sheet check` must print 0 problems for your files.
- Then look: `.venv/bin/python -m framewright.dev.sheet effects --category blur --presets -o /path/blur.jpg` and open the picture. `--img face` or `--img photo2` for other subjects. Judge like a colourist or motion designer: does it look like the professional version of this effect? Fix what looks cheap, broken, banded or barely visible.

Traps met while writing the library
- `pow()` of a slightly negative number is NaN: clamp first. `atan(y,0)` leaves a one-pixel seam: nudge x.
- `content` (vec4 uv rect) is the layer without the padding other effects added; use it when an effect needs the real edges.
- Test at two sizes: an effect that looks different at `--width 480` and `--width 960` has a pixel size that ignores `uscale`.
