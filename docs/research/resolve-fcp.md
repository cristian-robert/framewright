# DaVinci Resolve Studio and Final Cut Pro: feature inventory

Gathered 2026-12-23. Facts only. **(S)** = Resolve Studio only. Neither app was run; everything comes from documents listed in "Sources". Doubtful items are collected in "Not verified".

Versions:
- Resolve: 21.x. API changelog dated 2026-12-11 covers 21.2.2. Feature source: Reference Manual 21 (July 2026, 4,444 pages), plus 21.1 feature and codec documents.
- Final Cut Pro for Mac: 13.0.1 (2026-12-14). 13.0 (2026-11-18), 12.4 (2026-09-29), 12.3 (2026-06-30), 12.0 (2026-01-28). User guide PDF is for 13.0 (1,025 pages).

---

# Part 1: DaVinci Resolve

Pages: Media, **Photo**, Cut, Edit, Fusion, Color, Fairlight, Deliver.

## 1. Media and organisation

- Media Storage browser; Media Pool with thumbnail, list and metadata views.
- Bins, Power Bins (shared across projects), Smart Bins (metadata rules, auto-created), custom metadata groups, sync bins with file-system folders.
- Color tags, flags, markers, clip colors, star ratings, keywords, keyword dictionary, metadata variables.
- Import: video, audio, stills (tif, png with alpha, jpg, dpx, exr, dng, psd with layers, tga, heif, NEF, CR2), image sequences, Lottie (`.lottie`), OGraf (`.json`), Affinity `.af`. Stills default duration 10 s.
- Subclips; clip attributes (video, audio channel mapping, timecode, reel, pulldown removal, LTC).
- Auto Sync Audio: by timecode, waveform, in/out points, markers, or manual.
- Clone tool (checksummed copy); Media Management (consolidate, transcode, `.drt`).
- Relink, conform; optimized media, proxies, Proxy Generator, Smart/User cache, render cache.
- Tape ingest, Cintel film scanner.
- AI: IntelliSearch, Slate Finder / Slate ID, Audio Classification, face detection to People keywords, transcription. All runnable from one "AI Clip Analysis" window (IntelliSearch with face option, Slate, Transcription, Audio Classification).
- Scene detection (media clip and timeline; timeline version (S)).
- Metadata import/export; export bin thumbnails as PDF; `.drb` bin and `.drt` timeline import/export.
- Project libraries: local disk, PostgreSQL network, Blackmagic Cloud; multi-user collaboration.

### Photo page (21)
- Import incl. Lightroom catalogs; RAW development; albums with filtering and versions; Lightbox.
- Crop/reframe at source resolution; Color page node grading, Resolve FX, OFX, LUT, DCTL on stills.
- Albums appear as timelines on Cut, Edit, Color.
- Tethered capture: Canon, Fujifilm, Leica, Sony (model list in the Studio features PDF) with exposure/ISO/WB control, live view, capture presets (S).
- Batch export. AI tools apply to photos (Magic Mask, UltraSharpen, IntelliSearch).

## 2. Editing and trimming

### Cut page
- Dual timeline (full overview + zoomed), Source Tape (all bin clips as one reel).
- Edit types: Smart Insert, Append, Ripple Overwrite, Close Up, Place On Top, Source Overwrite, Overwrite.
- Sync Bin multicam, Live Overwrite, Boring Detector, Trim with Safe Edit.
- Trim: ripple on main track option, roll, slip, split, swap, dynamic JKL.
- Clip tools: Transform, Crop, Dynamic Zoom, Composite, Speed, Stabilization, Lens Correction, Color, Audio, Effects overlay.
- Ripple Delete Silence, transcription/text editing, Smart Reframe, audio AI tools, Quick Export.

### Edit page
- Three- and four-point editing; backtiming; track destination selectors.
- Edit types: Overwrite, Insert, Replace, Fit to Fill, Place on Top, Ripple Overwrite, Append to End, shuffle/swap insert.
- Track controls: position lock, sync lock, auto-select, linked selection, gap selection.
- Modes: Selection and Trim; Blade/split/join through edits.
- Trims: Resize, Ripple, Roll, Slip, Slide, Extend edit, Trim Start/End, asymmetric, multi-slip/slide, Precision Trim Editor, numeric timecode entry, dynamic JKL.
- Paste Insert, Paste Attributes, Remove Attributes, Take Selectors, Compound Clips, nested timelines, Adjustment Clips, Render in Place, Auto Align Clips, subframe audio editing.
- Markers (incl. duration and chapter), flags, annotations; timeline backups and compare.
- Keyframing: Keyframe Editor and Curve Editor, ease in/out, loop, ping-pong, relative (21), multi-clip keyframing, keyframing of Fusion effects from Edit/Cut.
- Inspector: Pan, Tilt, Zoom, Rotation, Anchor, Pitch, Yaw, Flip, Crop + softness, Dynamic Zoom, Composite mode, Opacity, Stabilization, Lens Correction, retime/scaling settings.
- Safe area defaults: 93% action, 90% title. Smart Reframe; Cinematic mode; video collage; VFX Connect.

## 3. Speed and retime

- Freeze frame; constant speed; reverse; ripple on/off; pitch correction; maintain or stretch keyframes.
- Retime controls: speed points, reverse segment, rewind, Speed Ramp presets, Retime Frame and Retime Speed curves (Bezier).
- **Retime process**: Nearest, Frame Blend, Optical Flow.
- **Motion estimation**: Standard Faster / Standard Better / Enhanced Faster / Enhanced Better / **Speed Warp Faster / Speed Warp Better** (S, AI); Speed Warp Metal (macOS).
- Smooth Cut transition (uses Speed Warp since 20).
- Fusion: SpeedWarp node, Time Speed, Time Stretcher, Keyframe Stretcher, Tween, Optical Flow.
- Audio: Fairlight Elastic Wave retiming.
- Super Scale upscaling: 2x/3x/4x and 2x/3x/4x Enhanced with sharpness and noise-reduction controls (S).

## 4. Color page

### Primaries
- Modes: **Color Wheels** (Lift, Gamma, Gain, Offset; YRGB values plus master wheel), **Color Bars**, **Log wheels** (Shadow, Midtone, Highlight with Low/High range, plus Offset). Printer points.
- Controls: Temp (-4000..+4000, 0 = unity), Tint (-100..+100), Contrast, Pivot, Midtone Detail, Color Boost, Shadows, Highlights, Saturation (0..100), Hue rotate, Lum Mix (default 100).
- Auto Color; white balance, black point and white point pickers.

### HDR palette
- Zone-based wheels. Zones: **Black, Dark, Shadow, Light, Highlight, Specular** (overlapping; Dark/Black sit inside Shadow, Highlight/Specular inside Light). Custom zones can be added.
- Global: color balance, exposure, saturation, Temp, Tint, Hue, Midtone Detail, Contrast, Pivot, Black Offset.
- Per zone: color balance, exposure, saturation, range, falloff; zone graph; presets.

### RGB Mixer
- Per-output channel mix, preserve luminance, swap channels, monochrome.

### Curves
- Custom YRGB (ganged or separate, intensity sliders), Soft Clip (low/high).
- **Hue vs Hue, Hue vs Sat, Hue vs Lum, Lum vs Sat, Sat vs Sat, Sat vs Lum**.

### ColorSlice
- 7 vector slices: Red, Green, Blue, Cyan, Magenta, Yellow, **Skin**; per slice Center, Hue, Density, Saturation. Global Density, Density Depth, Saturation, Sat Balance, Sat Depth, Hue. Subtractive (film-like) saturation.

### Color Warper
- Hue-Saturation grid; Chroma-Luma grids (two, with axis angle); Chroma Warp (strokes, point-to-point, pin points; chroma range, exposure, tonal range low/high/pivot).
- Pin, pull, push, range select, auto lock, smoothing, grid resolution, color-space choice.

### Qualifiers
- **HSL** (Hue center/width/soft/symmetry; Sat low/high + soft; Lum low/high + soft), **RGB**, **Luma**, **3D** (add/subtract strokes; Soft/Flat/Tight/Luma/Despill modes; chroma tolerance/softness, tilt/shift/rotate, luma low/high and softness).
- Matte Finesse: Pre Filter, Clean Black/White, Black/White Clip, Blur Radius, In/Out Ratio, Morph Operation/Radius, Denoise, Shadow/Midtone/Highlight, Post Filter.

### Power Windows
- Linear, Circular, Polygon, Curve (Bezier), Gradient. Size, aspect, pan, tilt, rotate, opacity, per-shape softness, mask add/subtract, presets.

### Tracker
- Cloud tracker, interactive point selection, Point Tracker, **IntelliTrack** AI point tracker (S), frame-by-frame rotoscope keyframing, stabilizer (+ Classic Stabilizer), match move, FX tracker for Resolve FX positions.

### Magic Mask (S)
- v2: AI object/person isolation from clicks, paint tool for corrections, tracked through the clip; can render as external matte (21).
- v1 (legacy): Object / Person / Features modes with strokes.

### Matching, gallery, looks
- Color Match against a color chart; Shot Match; Auto Color.
- Gallery: stills, wipe and split-screen compare, **PowerGrade** albums (cross-project), memories, `.drx` export; local and remote grade versions; append node graph; shared nodes; clip groups with pre-clip and post-clip graphs (group versions, 21); adjustment clips; ColorTrace.
- LUTs: `.cube` 1D/3D (17/33/65 export), VLUT, shaper, CLF, **DCTL** custom shaders. CDL.

### Film Look Creator (S)
- Presets; Color Blend; Effects Blend; 3D-LUT-compatible mode.
- Color space overrides: input/output color space, gamma, output white point.
- Film Look: Blend, Skin Bias.
- Color: Exposure, Contrast, Highlights, Fade, Fade Rolloff, White Balance, Tint, Subtractive Sat, Richness, Bleach Bypass.
- Split Tone: mode, amount, hue angle, pivot.
- Vignette: amount, size.
- Halation: highlights only, amount, radius, saturation, hue.
- Bloom: amount, radius.
- Grain: preset, amount, size, softness, saturation, image defocus.
- Flicker: amount, rate. Gate Weave: amount, rate.
- Film Gate: preset, H/V ratio, curvature, softness, padding.

### Noise reduction (S, Motion Effects palette)
- **Temporal**: Frames 0-5; Motion Est. Faster/Better/None; Motion Range Small/Medium/Large; Luma Threshold 0-100; Chroma Threshold 0-100 (gangable); Motion 0-100 (default 50); Blend 0 (full NR) to 100 (none).
- **Spatial**: Mode Faster / Better / Enhanced / **UltraNR** (AI, analyzes a patch); Radius Small/Medium/Large; Luma/Chroma Threshold 0-100; Blend 0-100.
- Same palette: Motion Blur. Blur palette: Blur, Sharpen, Mist.

### Scopes
- Waveform, Parade, Vectorscope, Histogram, CIE chromaticity; HDR nit scales (S); False Color as an effect.

### Color management
- DaVinci YRGB; **Resolve Color Management** (automatic; input/timeline/output spaces; DaVinci Wide Gamut / Intermediate; input and output tone mapping; gamut limiting); **ACES** (ACEScc/ACEScct, ACES 2.0, AMF).
- Camera RAW panels: ARRI, Blackmagic RAW, Canon, CinemaDNG, Nikon, Panasonic, Phantom, RED, Sony.
- Log/camera spaces named in the manual: ARRI Log C, S-Log/S-Log2/S-Log3 (S-Gamut3, S-Gamut3.Cine), BMD Film, Canon Log, Panasonic V-Log, RED Log3G10/REDWideGamutRGB, Cineon, Samsung Log, Apple/Adobe spaces (Adobe RGB added in 21).
- HDR: Dolby Vision (analysis and trims), HDR10, HDR10+, HDR Vivid, HLG, MultiMaster trim (S), light-level report. Also stereoscopic 3D, VR180/360, Apple Immersive (S).

### Nodes and sizing
- Corrector (serial/parallel), Parallel Mixer, Layer Mixer (composite modes), Outside node, Key Mixer, Splitter/Combiner, Compound node, Shared node, external matte, stand-alone Resolve FX/OFX node.
- Node stack layers, pre/post-clip group graphs, timeline grade, keyframing of grades.
- 5 sizing modes: Edit, Input, Output, Node, Reference.

## 5. Resolve FX (full list, 103 effects)

(S) markers follow the Sept 2026 Studio features PDF and the manual's "Studio Version Only" headings. Parameters are from the manual.

### Blur (8)
- Box Blur: H/V strength, per-channel, iterations, border type
- CineFocus (S, 21): depth mode, focus (click to focus, track point), aperture/bokeh shape, blades, anamorphic, focus distance, DoF, grain handling
- Directional Blur: strength, angle, symmetric, per channel
- Gaussian Blur: H/V strength, per channel
- Lens Blur (S): aperture shape, size, blade curvature, rotation, anamorphism, chroma shift, highlights, catadioptric
- Mosaic Blur: pixel frequency, cell shape, aspect, offset
- Radial Blur: center, strength, direction
- Zoom Blur: amount, center, center exclusion

### Color (13)
- ACES Transform: version, input/output transform, gamut compress
- Chromatic Adaptation: method, source/target illuminant
- Color Compressor (S): target color; compress hue/sat/lum
- Color Space Transform: in/out space and gamma; tone mapping (None, Clip, Simple, Luminance, DaVinci, Saturation Preserving); gamut mapping knee/max; OOTF
- Color Stabilizer (S): analysis region, channels
- Contrast Pop (S): amount, size, thresholds, softness
- DCTL (S): choose shader file
- Dehaze (S): strength, haze color, shadow, highlight
- Despill: key color, strength
- False Color (S): camera/ISO model, bands, scale
- Gamut Limiter; Gamut Mapping (S): tone/gamut mapping methods, max luminance
- Invert Color

### Film Emulation (9)
- Camera Shake (S): pan/tilt/rotation/zoom amplitude and speed, motion blur, randomness, seed, zoom-to-crop
- ColorTone Diffuser: diffusion amount/radius, clips, tone lights
- Film Damage: blur, temp/tint shift, vignetting, dirt, scratches, flicker
- Film Grain (S): presets, composite type, opacity, size, strength, softness, saturation
- Film Look Creator (S): see Color section
- Flicker Addition: type, range, speed, smoothness, RGB, seed
- Halation (S): threshold, dye-layer strength/spread, secondary glow, grain
- Split Tone Effect: natural/strong/custom; shadow and highlight hue/strength; pivot
- Vignette

### Generate (3)
- Color Generator: color
- Color Palette (S): extracts N dominant colors per tonal region
- Grid: rows, columns, line style, transform

### Key (4)
- 3D Keyer: pickers, color space, chroma/luma controls, matte finesse, garbage matte
- Alpha Matte Shrink and Grow (S): operation, shape, radius
- HSL Keyer: sample, matte finesse, garbage matte
- Luma Keyer: sample, matte finesse, garbage matte

### Light (6)
- Aperture Diffraction (S): iris shape, size, blades, source threshold, compositing
- Cinematic Haze (S): depth map, density, airlight, halos, rays, air turbulence
- Glow: threshold, spread per channel, gain, composite, secondary glow, atmosphere
- Lens Flare (S): presets, light position, aperture, ghost/starburst/streak elements
- Lens Reflections (S): source regions, reflecting elements, anamorphism
- Light Rays: source threshold, direction, length per channel, shimmer

### OpenColorIO (4)
- OCIO CDL Transform, OCIO Color Space, OCIO Display, OCIO File Transform

### Refine (9)
- Beauty (S): automatic (amount, scale), advanced smoothing/texture recovery, ultra (flatten, strength)
- Blemish Removal (S, 21): strength
- Custom Mixer: blend two inputs, composite type
- Depth Map (S): quality, levels, near/far limit, gamma, isolate depth, post filter
- Face Age Transformer (S, 21): face tracking, subject age, age offset
- Face Refinement (S): skin isolation, texture, grading, eyes, eye bags, lips, teeth, blush, forehead/cheeks/chin
- Face Reshaper (S, 21): face size/width/chin/jaw/forehead; eyes, nose, mouth, smile, eyebrows
- Relight (S): surface map; directional/point/spot; brightness, reach, glossiness, specularity, shadow softness; position
- UltraSharpen (S, 21): amount (AI)

### Revival (10)
- Automatic Dirt Removal (S): motion estimation, neighbor frames, repair strength, size threshold
- Chromatic Aberration Removal (S): R/C, G/P, B/Y scale and edge
- Dead Pixel Fixer (S): drawn patches, spatial/clone fill
- Deband (S): edge threshold, radius
- Deflicker (S): temporal settings, detail restore
- Dust Buster (S): drawn patches, fill from ±1/±2 frames or clone
- Frame Replacer (S): previous / next / blend / optical flow
- Noise Reduction (S): temporal and spatial as in Color section, global blend
- Object Removal (S): scene analysis, clean plate, search range
- Patch Replacer (S): clone / blend clone between positions

### Sharpen (3)
- Sharpen (S): amount, fine/medium/large detail, chroma
- Sharpen Edges (S): amount, radius, edge threshold
- Soften and Sharpen (S): small/medium/large texture

### Stylize (14)
- Abstraction (S): pre-blur, abstraction, quantization, edge drawing
- Blanking Fill: zoom/crop source, fill mode, blurred background, drop shadow
- Defocus Background: mask, blur, saturation, colorize
- Drop Shadow: strength, angle, distance, blur, color
- Edge Detect; Emboss; Mirrors (individual, rosette, kaleidoscope)
- Pencil Sketch (S): stroke, tone, texture
- Prism Blur: strength, aberration, vignette
- Scanlines: frequency, angle, width, colors
- Sky Replacement: sky mask, source or artificial sky (color, clouds, hotspot), motion match, foreground adaptation
- Stylize (S): AI style transfer; style, style scale
- Tilt-Shift Blur (S): blur strength, iris, in-focus range, depth map
- Watercolor (S): smoothness, gradient

### Temporal (4)
- Motion Blur (S): motion estimation, range, amount, direction
- Motion Trails (S): length, dropoff, trail transform
- Smear (S): frames either side, thresholds
- Stop Motion: reference frame, frame repeat, variation

### Texture (5)
- Analog Damage (S): preset; broadcast signal noise, ghosting; scan, V-hold, overscan; TV construction; VHS
- Detail Recovery (S): frequency cutoff, strength, mix
- Fast Noise: preset, scale, detail, evolution, animation, composite
- JPEG Damage: quality, resolution, block aspect
- Texture Pop (S): detail strength by size band, tonal range

### Transform (5)
- Match Move (S): surface track, positioning, compositing, stabilize
- Picture in Picture: zoom, position, rounding, rotation, border, fill, drop shadow
- Surface Tracker (S): boundary mesh, track, warp overlay onto deforming surfaces, motion blur
- Transform: position, zoom, rotate, size, pitch/yaw, flip, crop, motion blur, edge behavior
- Video Collage: tile grid, margins, spacing, per-tile styling, intro/outro animation

### Warp (6)
- Dent, Lens Distortion (S), Ripples, Vortex, Warper (S; point and curve warping), Waviness

## 6. Transitions (full list)

Common: duration (default 1 s), alignment (start/center/end), color, border, feather, reverse, motion blur, presets, custom easing; convert to Fusion composition; user OFX transitions.

- **Dissolve (6)**: Additive Dissolve, Blur Dissolve, Cross Dissolve (styles Video, Film, Additive, Subtractive, Highlights, Shadows), Dip to Color Dissolve, Non-Additive Dissolve, Smooth Cut
- **Iris (9)**: Arrow, Cross, Diamond, Eye, Hexagon, Oval, Pentagon, Square, Triangle
- **Motion (4)**: Barn Door, Push, Slide, Split
- **Shape (5)**: Box, Heart, Star, Triangle Left, Triangle Right
- **Wipe (8)**: Band, Center, Clock, Edge, Radial, Spiral, Venetian Blind, X
- **Fusion (29 counting directions, 23 names)**: Brightness Flash, Camera Shake, Circles, Crash Zoom, Cross Dissolve, Drop Warp, Fall and Bounce, Film Strip, Flip 3D, Foreground Wipe, Glitch, Noise Dissolve, Paint On, Pan (Down/Left/Right/Up), Rotate, Rotate 90, Round and Down, Slice Push, Slide (Down/Left/Right/Up), Tunnel of Light, Warp, Zoom In, Zoom In and Out
- **Resolve FX (2)**: Burn Away (Directional, 1-8 hotspots, or 2-5 point path; raggedness, scale, melt, char, burn color, glow, ash), DCTL
- **Audio**: Cross Fade +3 dB, -3 dB, 0 dB

## 7. Titles and generators

- **Titles**: Left / Middle / Right Lower 3rd, Scroll, Text (rich), **Text+** (Fusion text), **MultiText** (point / text box / circle layouts, CSV-driven), Fusion Titles (templates), animated subtitle templates.
- Rich text: font, style, color, size, tracking, line spacing, case, alignment, anchor, position, zoom, rotation; drop shadow (color, offset, blur, opacity); stroke; background box (color, outline, size, corner radius, opacity). Spell check, color/emoji fonts.
- **Generators (12)**: 10 Step, 100mV Steps, BT.2111 HLG Narrow, BT.2111 PQ Full, BT.2111 PQ Narrow, EBU Color Bar, Four Color Gradient, Grey Scale, SMPTE Color Bar, Solid Color, Window, YCbCr Ramp.
- Fusion Generators: Noise Gradient and templates.

## 8. Fusion (node compositor)

- **3D (30)**: Alembic Mesh, Bender, Camera, Cube, Custom Vertex, Displace, Duplicate, Extrude, FBX Exporter, FBX Mesh, Fog, Image Plane, Locator, Merge, Override, Point Cloud, Projector, Renderer, Replace Material, Replace Normals, Replicate, Ribbon, Shape, Soft Clip, Spherical Camera, Text 3D, Transform, Triangulate, UV Map, Weld
- **3D lights (5)**: Ambient, Directional, Dome, Point, Spot
- **3D materials (8)**: Blinn, Channel Boolean, Cook Torrance, Material Merge, Phong, Reflect, Stereo Mix, Ward
- **3D textures (10)**: Bump Map, Catcher, CubeMap, Falloff, Fast Noise, Gradient, ReliefMap, Sphere Map, Texture 2D, Texture Transform
- **Blur (9)**: Blur, Defocus, Directional Blur, Glow, Sharpen, Soft Glow, Unsharp Mask, Vari Blur, Vector Motion Blur
- **Color (23)**: ACES Transform, Chromatic Adaptation, Color Space Transform, Gamut Limiter, Gamut Mapping, Chromatic Aberration Removal, Auto Gain, Brightness Contrast, Channel Booleans, Color Corrector, Color Curves, Color Gain, Color Matrix, Color Space, Copy Aux, Gamut, Hue Curves, OCIO (CDL Transform, Color Space, Display, File Transform), Set Canvas Color, White Balance
- **Composite (3)**: Dissolve, Merge, MultiMerge
- **Deep Image (S, 10)**: dColorCorrector, dCrop, Deep to Image, Deep to Points, dHoldout, dMerge, dRecolor, dResize, dTransform, Image to Deep
- **Deep Pixel (5)**: Ambient Occlusion, Depth Blur, Fog, Shader, Texture
- **Effect (9)**: Duplicate, Highlight, Hot Spot, Object Removal, Pseudo Color, Rays, Shadow, Trails, TV
- **Film (5)**: Cineon Log, Film Grain, Grain, Light Trim, Remove Noise
- **Filter (6)**: Create Bump Map, Create Relief Map, Custom Filter, Erode/Dilate, Filter, Rank Filter
- **Flow**: Sticky Note, Underlay, Groups, Macro, Pipe Router; **Fuses** (Lua plugins)
- **Generator (7)**: Background, Day Sky, Fast Noise, Mandelbrot, MultiText, Plasma, Text+ (modifiers: character level styling, comp name, follower, text scramble, text timer, time code)
- **I/O (4)**: Loader, MediaIn, MediaOut, Saver
- **Layer (4)**: Layer Muxer, Layer Regex, Layer Remover, Swizzler
- **LUT (4)**: File LUT, LUT Cube Analyzer, Cube Apply, Cube Creator
- **Mask (10)**: Bitmap, B-Spline, Ellipse, Mask Paint, MultiPoly, Polygon, Ranges, Rectangle, Triangle, Wand
- **Matte (14)**: Alpha Divide, Alpha Multiply, Chroma Keyer, Clean Plate, Cryptomatte (S), Delta Keyer, Depth Map, Difference Keyer, Luma Keyer, Magic Mask, Matte Control, Primatte, Relight, Ultra Keyer
- **Metadata (3)**: Copy Metadata, Set Metadata, Set Timecode
- **Misc (13)**: Auto Domain, Change Depth, Custom Tool, Fields, Frame Average, Keyframe Stretcher, Run Command, Set Domain, SpeedWarp, Switch, Time Speed, Time Stretcher, Wireless Link
- **Optical Flow (7)**: Optical Flow, Repair Frame, Smooth Motion, Tween; Vector Denoise, Vector Transform, Vector Warp (S)
- **Paint (1)**: Paint
- **Particles (20)**: pAvoid, pBounce, pChangeStyle, pCustom, pCustomForce, pDirectionalForce, pEmitter, pFlock, pFollow, pFriction, pGradientForce, pImageEmitter, pKill, pMerge, pPointForce, pRender, pSpawn, pTangentForce, pTurbulence, pVortex
- **Position (3)**: Volume Fog, Volume Mask, Z to World Pos
- **Resolve Connect (1)**: External Matte Saver
- **Shape (17)**: sBoolean, sBSpline, sChangeStyle, sDuplicate, sEllipse, sExpand, sGrid, sJitter, sMerge, sNGon, sOutline, sPolygon, sRectangle, sRender, sStar, sText, sTransform
- **Stereo (9)**: Anaglyph, Combiner, Disparity, DisparityToZ, Global Align, New Eye, Splitter, Stereo Align, ZToDisparity
- **Tracking (4)**: Camera Tracker (S, 3D solve), Planar Tracker, Surface Tracker, Tracker (IntelliTrack)
- **Transform (8)**: Camera Shake, Crop, DVE, Letterbox, Planar Transform, Resize, Scale, Transform
- **USD (27)**: uCamera, uCatcher, uDuplicate, uExport, uImagePlane, uLoader, uMaterialX, uMerge, uProjector, uRenderer, uReplaceMaterial, uShape, uSwitch, uTransform, uVariant, uVisibility, uVolume; lights uCylinder, uDisk, uDistant, uDome, uRectangle, uSphere; materials uNormalMap, uShader, uTexture, uTextureTransform
- **VR (S, 5)**: Immersive Patcher, LatLong Patcher, PanoMap, Spherical Camera, Spherical Stabilizer
- **Warp (10)**: Coordinate Space, Corner Positioner, Dent, Displace, Drip, Grid Warp, Lens Distort, Perspective Positioner, Vector Distortion, Vortex
- **Modifiers (24)**: Anim Curves, Bezier Spline, B-Spline, Calculation, CoordTransform Position, Cubic Spline, Custom Poly, Expression, From Image, Fairlight Animator (audio-driven), Gradient Color, Key Stretcher, MIDI Extractor, Natural Cubic Spline, Offset (Angle/Distance/Position), Path, Perturb, Probe, Publish, Resolve Parameter, Shake, Track, Vector Result, XY Path
- Also: Krokodove extra toolset (21), OGraf loader, expressions, scripting, macros saved as Edit-page templates.

## 9. Fairlight

### Mixing and editing
- Track timeline with layered audio, sample editing, elastic wave, fades; folder tracks, track groups, link groups, VCA faders.
- **FlexBus**: free bus routing, sends, submixes, mains, from mono to immersive formats.
- Channel strip: input, inserts, dynamics (expander/gate, compressor, limiter), 6-band track EQ, clip EQ (6 bands in 21), pan 2D/3D, sends.
- Mix automation (draw or record; nearly every channel control and plugin parameter).
- Recording, voiceover, ADR (cue lists, AI-created cues), sound library, bouncing, VST/AU hosting.
- **IntelliTrack Audio Panning to Video**: tracks a person/object in the viewer and writes pan automation.

### Track FX (5)
- **Dialogue Leveler**: presets (Allow wider dynamics; More lift for low levels; Lift soft whispery sources; Optimize moderate levels); Reduce Loud Dialogue, Lift Soft Dialogue, Background Reduction, Output Gain 0..+6 dB.
- **Dialogue Separator** (S): separate levels for voice, background, ambience.
- **Ducker**: duck amount default 2.7 dB (typical 2-5), lookahead 15 ms, rise 10 ms, hold 150 ms, recovery 750 ms.
- **Music Remixer** (S): stems Vocals, Drums, Bass, Guitar, Other; level and mute per stem.
- **Voice Isolation** (S): amount 0-100.

### Insert FX (28)
- Ambisonics Meter, Meter, Phase Meter, Frequency Analyzer, Surround Analyzer
- Chain FX (up to six effects, 21)
- Chorus (delay, separation, expansion, LFO shape/frequency, pitch, level, feedback, blend, dry/wet)
- De-Esser (frequency range, target, amount, reaction slow/medium/fast)
- De-Hummer (frequency, amount, slope)
- Delay (low/high cut, L/R ms, feedback, high ratio, stereo blend, dry/wet)
- Dialogue Processor (de-rumble, de-pop, de-ess, compressor, expander, exciter)
- Distortion, Echo, Flanger, Modulation
- Fairlight EQ
- Foley Sampler
- Gain, LFE Filter
- Limiter (input, ceiling, release)
- Multiband Compressor (4 bands: threshold, gain, ratio, limit, attack, hold, release)
- Noise Reduction (threshold, attack, sensitivity, ratio, frequency/time smoothing, dry/wet)
- Pitch (semitones, cents, dry/wet)
- Reverb (room H/L/W, size, predelay, time, distance, brightness, early reflections, tail EQ, levels)
- Soft Clipper (threshold, shape, output)
- Stereo Fixer (stereo, reverse, mono, L only, R only, M/S)
- Stereo Width (width, diffusion, sparkle)
- Vocal Channel (high pass, 3-band EQ, compressor)

### Loudness and immersive
- Meter standards: BS.1770-1, BS.1770-4, ATSC A/85, EBU R128, OP-59, TR-B32, AGCOM 219, Netflix, YouTube, Disney 2.0, Disney 5.1. Default target -23 LUFS (configurable). Scales EBU +9 / +18. True peak.
- Offline loudness analyzer; normalize audio levels (sample peak, true peak, loudness).
- Level meters: IEC 60268-18 (default), digital VU, custom.
- (S): Dolby Atmos (renderer, ADM BWF, binaural), Ambisonics, Auro-3D, MPEG-H, 22.2, Apple Spatial, surround.

## 10. AI / Neural Engine features

| Feature | What it does |
|---|---|
| IntelliSearch (S) | Indexes media; search by objects, spoken words, faces (Manage Faces names people) |
| Slate Finder / Slate ID (S) | Finds slates, reads scene/take data into metadata and markers |
| Audio Classification (S) | Labels audio type, adds markers |
| People analysis (S) | Face detection to People keywords |
| Audio Transcription (S) | Speech to text with speaker detection; text-based editing; export/import SRT |
| IntelliScript (S) | Takes a script (txt or Final Draft) and builds a timeline from matching takes, alternates on disabled tracks |
| Create Subtitles from Audio (S) | Subtitle track from speech |
| Animated subtitles (S) | Word-timed subtitle animation templates |
| IntelliCut (S) | Remove Silence (threshold, pre-head, post-tail, minimum length, fades); Checkerboard speakers to new tracks; Create ADR cues |
| Speech Generator (S, 21) | Text to speech, built-in or custom voice model (10 s or more sample); speed, pitch, variation |
| Voice Convert (S, 8 GB VRAM) | Re-voices a recording with another voice model |
| Voice Isolation (S) | Removes noise around speech |
| Dialogue Separator (S) | Splits voice / background / ambience |
| Dialogue Leveler | Evens dialogue level (free) |
| Dialogue Matcher (S) | Matches tone, level, reverb between clips |
| EQ Matcher / Level Matcher | Match EQ curve / level of one clip to another |
| Music Remixer (S) | Stem separation and remix |
| Music Editor (S) | Re-arranges a song to a target length (variants, live trim) |
| Beat Detector (S) | Beat markers (4/4, 3/4) |
| AI Audio Assistant (S) | Classifies tracks, levels dialogue, isolation, de-ess, ducking, masters to a delivery standard |
| Multicam SmartSwitch (S) | Cuts between angles by active speaker; min edit duration, change delay, wide-angle rules |
| Scene cut detection (S) | Splits a rendered video at cuts |
| Smart Reframe (S) | Reframes to a new aspect ratio following the subject |
| Auto Color / Shot Match | Automatic correction and matching (free) |
| Magic Mask v2 (S) | Object/person matte |
| Depth Map (S) | Per-frame depth matte |
| Relight (S) | Adds virtual light using estimated surface normals |
| Face Refinement / Age Transformer / Reshaper / Blemish Removal (S) | Face retouching and alteration |
| CineFocus (S, 21) | Depth-based refocus and bokeh |
| UltraSharpen (S, 21) | AI sharpening |
| Motion DeBlur (S, 21) | Removes motion blur; renders a new file |
| Super Scale (S) | AI upscaling |
| Speed Warp (S) | AI frame interpolation |
| UltraNR (S) | AI spatial noise reduction |
| Stylize (S) | Style transfer |
| IntelliTrack (S) | AI point tracking (picture and audio pan) |
| Deinterlacing (S) | Neural deinterlace |
| AI assistant via MCP (S, 21.1) | Native MCP server so an external LLM client can drive Resolve |

## 11. Subtitles

- Subtitle tracks (several languages), regions, manual creation, style presets, per-clip overrides, fades (21), find/replace (21).
- Create from audio: max characters per line (1-60, default 42), single/double line, gap 0-10 frames.
- QC: characters per line, minimum duration, maximum characters per second.
- Import: `.srt`, `.srtx`, `.vtt`, `.xml`, `.ttml`. Export: `.srt`, `.vtt`.
- Deliver: burn in, separate file, or embedded (CEA-608; IMSC1, DFXP, SRT, WebVTT options).

## 12. Multicam

- Create from selected clips; sync by In, Out, Timecode, Sound (waveform), Markers.
- Angle naming: sequential, angle, camera, clip name, file name; detect same camera by metadata.
- Multiview source viewer, live cut/switch, switch video and/or audio, keyboard switching.
- SmartSwitch (AI), flatten, convert compound clip or timeline to multicam, per-angle grading, Cut page Sync Bin, ATEM ISO project import.

## 13. Delivery

- Presets: Custom; YouTube 720p/1080p/1440p/2160p; Vimeo; TikTok; Dropbox/Replay; ProRes Master; H.264 Master; H.265 Master; IMF (S); Final Cut Pro 7 XML; FCPXML / Premiere XML; Avid AAF; Pro Tools; Audio Only. Custom presets saveable.
- Direct upload: YouTube, Vimeo, Twitter/X, TikTok, Dropbox, Frame.io.
- Single clip or individual clips; render queue; remote rendering (S); background rendering (S); additional outputs; Quick Export; tape output; data burn-in.
- Video encode (macOS list): Apple ProRes (mov/mkv/imf), DNxHD/DNxHR, H.264, H.265, MV-HEVC, CineForm, Grass Valley HQ/HQX, VP9, JPEG 2000 / HTJ2K, DCP and IMF (Kakadu, native, easyDCP), uncompressed, FFV1, APV, GIF. **AV1**: GPU encode on Windows and Linux, decode only on macOS.
- Stills/sequences: EXR, DPX, TIFF, PNG, JPEG, HEIF, WebP, Cineon.
- Audio: PCM, AAC, FLAC, MP3, AC-3, Opus, Dolby Atmos (licence), Apple Spatial.
- 4K and larger encoding needs Studio.

## 14. Interchange

- Import: AAF, EDL, FCP7 XML, FCPXML, OTIO/`.otioz`, DRT, DRP (project), DRB (bin), ADL (Fairlight), ALE, metadata CSV, CDL, SRT.
- Export: DRT, DRP, AAF, FCP7 XML, FCPXML 1.8/1.9/1.10, OTIO, EDL (plus CDL, SDL, missing-clips, marker variants), ALE, ALE+CDL, CSV/TXT edit index, Dolby Vision XML 2.9/4.0/5.1, HDR10+ JSON profiles A/B, LUT `.cube` 17/33/65 and VLUT, ADM BWF.
- Extension formats: OFX, VST/AU, DCTL, Fuses, encode plugins (S), workflow integration plugins (S).

## 15. Scripting API (21.2.2)

### How it runs
- Python 3 (3.6+, 64-bit) or Lua 5.1. From the built-in console, the Workspace > Scripts menu, or an external process.
- External control: preference "External scripting" None / Local / Network. Since 21.1 external scripting needs **Studio**.
- Headless: `-nogui`. The Resolve application must be running; there is no standalone library.
- Some calls need AI model packs installed via Extras. Calls fail by returning `False`.
- Native **MCP server** (21.1+): tools `launch_resolve`, `get_resolve_status`, `get_whats_new`, `get_scripting_api`, `search_scripting_api`, `run_script` (restricted), `run_script_unsafe`, `get_scripting_docs`, `list_luts`, `read_dctl`, `write_dctl`, `delete_lut_file`, `generate_lut`, `list_extras_packages`, `install_extras_package`, `describe_grade`, `get_image`, `get_thumbnails` (third-party probe).

### CAN
- Projects, project libraries, cloud projects: create, load, save, import, export, archive; project and timeline settings; presets.
- Media Pool: bins, import, relink, proxies, metadata, markers, flags, colors, clip properties, auto audio sync, stereo and multicam clips, clone.
- Timeline: create, import/export (AAF, XML, FCPXML, EDL, OTIO, DRT); `AppendToTimeline` with source in/out, media type, track index, record frame; add/delete/enable/lock/name tracks; delete clips and gaps; move items; set start/end (trim) and read/set source offsets; compound and Fusion clips; edit inside compound clips; takes; copy attributes.
- Clip properties: Pan, Tilt, Zoom (0-100), Rotation (-360..360), Anchor, Pitch/Yaw (-1.5..1.5), Flip, Crop, CropSoftness (-100..100), DynamicZoom, CompositeMode, Opacity (0-100), lens Distortion (-1..1), RetimeProcess, MotionEstimation (incl. Speed Warp), Scaling (Crop/Fit/Fill/Stretch), ResizeFilter.
- Clip audio: volume (-100..30 dB), pan (-100..100), pitch (±24 semitones, ±100 cents), voice isolation (0-100), dialogue leveler; fades.
- Speed: `SetSpeed` (constant percentage, pitch correction, keyframe stretch, ripple).
- Transitions: add by name (simple/Fusion/OFX/audio), start/end, alignment, duration. Effects: list available effects, add Fusion/OFX/audio effect to a clip, list, enable, delete.
- Generators, titles, Fusion compositions: insert. **Full Fusion scripting** inside a comp (create nodes, connect, set inputs, keyframes); import/export comps.
- Color: CDL per node, LUT set/get/export, apply `.drx` grade, reset, copy grades, versions, color groups with pre/post graphs, node enable/label/color/cache, list tools in a node, auto color, Magic Mask create/regenerate, stabilize, smart reframe.
- Gallery: grab, import, export stills; PowerGrade albums. Frame export, thumbnails.
- AI: transcribe (word timings, speakers; get/set transcription), audio classification, IntelliSearch and slate analysis, remove motion blur, generate speech, subtitles from audio, scene cut detection, auto align, multicam SmartSwitch and flatten, ripple delete silence, normalize/analyze audio levels, Dolby Vision analysis.
- Fairlight: apply presets, insert audio at playhead.
- Render: list formats/codecs, set render settings, presets, queue jobs, start/stop, status, quick export, remote workstations; Photo album operations and renders.
- Misc: DCTL validate/encrypt, install Extras, open page, layout and burn-in presets, quit.

### CANNOT (no such method in the 21.2.2 API stub; not tested live)
- Razor/split a timeline clip. No blade method.
- Ripple, roll, slide or interactive trim commands (only set start/end, offsets and move).
- Create or edit keyframes for Edit-page clip properties (only get/set keyframe mode). Animation has to go through Fusion compositions.
- Speed ramps or retime curves (constant speed only).
- Add, delete or connect color nodes.
- Set primaries wheels, log wheels, HDR zones, curves, qualifiers, power windows, color warper, ColorSlice, tracker or noise reduction directly (only CDL, LUT, `.drx` apply, auto color, magic mask).
- Set parameters of Resolve FX, OFX or audio effects (no parameter setters on the effect object; Fusion effects are reachable through their Fusion comp).
- Fairlight mixer: track faders, track pan, buses, sends, track EQ/dynamics, automation, routing.
- Undo/redo.
- List installed fonts.
- Write an FCPXML older than 1.8.
- Anything else that exists only in the UI (most palettes and pages).
- Workarounds: build grades as LUT/DCTL/`.drx`; build motion and text in Fusion; or generate timelines as OTIO/FCPXML/DRT and import them.

---

# Part 2: Final Cut Pro for Mac 13

## 16. Media and organisation

- Library > Event > Project / clips. Keyword Collections, Smart Collections, ratings (favorite/reject), keywords on ranges, notes, roles, metadata views, batch rename.
- Browser search/filter: text, ratings, markers, media type, type, used media, keywords, people, format info, media analysis, media representation, date, roles.
- **Transcript Search** (exact or "related to" natural language) and **Visual Search** (objects and actions) (Apple silicon).
- Import analysis: balance color, find people (One/Two Persons, Group; Close Up, Medium, Wide), consolidate results, smart collections, visual search; audio: fix problems (hum, noise, loudness), mono/stereo grouping, remove silent channels, transcribe.
- Optimized media (ProRes), proxy media (HEVC since 12.3), proxy-only projects, consolidate, relink, backups, camera archives.
- Video formats: ProRes and ProRes RAW, H.264, HEVC, MV-HEVC, AVCHD, AVC-ULTRA, DV, DVCPRO HD, HDV, XAVC, XDCAM, XF-AVC, XF-HEVC, REDCODE RAW and Canon RAW Light (vendor plugin), Motion JPEG, uncompressed 4:2:2; containers 3GP, AVI, MOV, MP4, MTS/M2TS, MXF; Media Extensions for more.
- Audio: AAC, AIFF, BWF, CAF, MP3, MP4, RF64, WAV. Stills: BMP, GIF, HEIF, JPEG, PDF, PNG, PSD (layered), RAW, TGA, TIFF.
- 13.0 subscription (Apple Creator Studio) extras: Content Hub stock media, text-to-image generation, MotionVFX library, Pixelmator Pro round trip.

## 17. Timeline, editing and trimming

- **Magnetic Timeline**: trackless; a primary storyline plus **connected clips** and secondary **connected storylines**; edits ripple and keep attachments in sync; 13.0 can disconnect clips from the primary storyline to pin them.
- Tools: Select, Trim, Position, Range Selection, Blade, Zoom, Hand.
- Adding: Connect, Insert, Append, Overwrite, Replace (incl. variants); three-point edits; backtimed edits; video-only / audio-only.
- Trimming: ripple (default), roll, slip, slide, split edits (J/L cuts), extend, numeric entry, two-up display, **Precision Editor**.
- **Auditions** (alternate takes/effects in one slot). **Compound clips**. Adjustment clips. Gap and placeholder clips. Freeze/hold frames. Solo/disable.
- Markers (standard, to-do, chapter with thumbnail). Timeline Index (clips, tags, roles, captions). Snapping, skimming, duplicate-range indicators. 90/100/120 fps timelines.
- **Edit Detection**: splits a rendered video at its original hard cuts.
- **Beat Detection**: beat grid with song parts, bars, beats; snapping; shorten music on bar lines.
- Stabilization (Automatic / InertiaCam with Tripod Mode / SmoothCam with translation, rotation, scale) and Rolling Shutter correction.
- Built-in per-clip controls: Transform, Trim, Crop, Ken Burns, Distort, spatial conform, **Smart Conform** (auto reframe to square/vertical), blend mode, opacity.
- Keyframes: Video/Audio Animation editors; curve types linear/smooth; easing linear, ease in, ease out, both, hold, from path.
- **Roles and audio lanes**: every clip has a role/subrole (Video, Titles, Dialogue, Music, Effects, custom); lanes, mute by role, export stems by role.

## 18. Retime

- Constant speed (preset or custom rate/duration), ripple on/off, reverse, rewind, instant replay, jump cuts at markers, hold segments.
- Variable speed with speed segments; Speed Ramp to 0% / from 0% (4 segments); adjustable speed transitions; source frame edit.
- Automatic Speed (conform high frame rate footage). Preserve Pitch (on by default).
- Video quality: Fast (Floor), Fast (Nearest Frame), Good (Frame Blending), Better (Optical Flow), **Best (Machine Learning)**.
- **Smooth Slo-Mo**: ML interpolation preset (Apple silicon; up to 8K).
- **Natural Motion Blur** (13.0): optical-flow motion blur with shutter-angle slider.

## 19. Masking, keying, tracking, compositing

- **Magnetic Mask**: click or drag onto a person/object/shape; add/remove points (about 20 useful max) and brush; analyze forward/backward; multiple masks per clip; feather ±; reference-frame editor. Not included in XML export.
- **Auto Mask** (12.3): one-click recognized masks (people, facial features, hair, skin, clothing, sky, foliage, animals); shrink/expand, erode, blur.
- **Scene Removal Mask**: removes a static background without green screen.
- **Shape masks** and **Draw masks** (Bezier, B-spline, keyframed); **color masks** (3D or HSL); combine and invert; any mask can limit any effect or color correction.
- **Cinematic mode**: change focus points and depth of field after recording.
- **Keyer** (Green Screen Keyer: color selection, matte tools, spill suppression, light wrap) and **Luma Keyer**.
- **Object tracker**: Machine Learning or Point Cloud; attach effects, masks, titles, clips; manual tracks; offset.
- Compositing: alpha, opacity, blend modes: Subtract, Darken, Multiply, Color Burn, Linear Burn, Add, Lighten, Screen, Color Dodge, Linear Dodge, Overlay, Soft Light, Hard Light, Vivid Light, Linear Light, Pin Light, Hard Mix, Difference, Exclusion, Stencil Alpha/Luma, Silhouette Alpha/Luma, Behind, Alpha Add, Premultiplied Mix (plus Normal).

## 20. Color

- Automatic balance, manual white balance, **Match Color** (reworked in 12.3), Enhance Light and Color (ML).
- **Color Board**: color, saturation, exposure panes.
- **Color Wheels**: Global, Shadows, Midtones, Highlights; brightness and saturation per wheel; Temperature (K), Tint, Hue 0-360, Mix.
- **Color Curves**: Luma, Red, Green, Blue plus custom eyedropper color; Preserve Luma; Mix.
- **Hue/Saturation Curves (6)**: Hue vs Hue, Hue vs Sat, Hue vs Luma, Luma vs Sat, Sat vs Sat, Orange vs Sat.
- **Color Adjustments**: exposure, contrast, brightness, highlights, black point, shadows, super highlights; saturation; warmth and tint for highlights/midtones/shadows; control range SDR/HDR; Mix.
- Color presets; keyframed corrections; several corrections stacked per clip.
- **Wide gamut / HDR**: library processing Standard (Rec. 709) or Wide Gamut HDR (Rec. 2020); project spaces incl. HLG and PQ; automatic color management and Color Conform; HDR Tools effect (SDR to HLG/PQ, HDR to SDR, HLG to PQ).
- **LUTs**: camera LUTs applied automatically from metadata (Apple Log, Apple Log 2, ARRI Log C / LogC4, Blackmagic Film, Canon Log/2/3, plus Fujifilm, DJI and other vendor log); custom camera LUTs; Custom LUT effect.
- ProRes RAW / RAW settings: exposure, temperature, tint, ISO.
- Scopes: Waveform (RGB parade/overlay, channels, Luma, Luminance, Chroma, Y'CbCr parade; IRE, mV, nits), Vectorscope (100%/133%, skin tone line), Histogram; out-of-gamut overlays.

## 21. Video effects, transitions, titles, generators

Apple does **not** publish a complete list of the built-in video effects, transitions, titles or generators by name. Documented facts only:
- Effects browser categories include Blur, Color, Basics, Masks and Keying, 360°; default effect Color Board; every effect has parameters plus Mix; presets; open and modify in Apple Motion.
- Named effects: Noise Reduction, Censor, Comic Looks, Timecode, Radial, HDR Tools, Custom LUT, Keyer, Luma Keyer, Magnetic Mask, Auto Mask, Scene Removal Mask, Picture in Picture, Callout, 360° Patch, Tiny Planet.
- Transitions: categories include Blurs and Dissolves; Cross Dissolve (default), **Flow** (fixed 6 frames, hides jump cuts), Pan Far Right (Bulletin Board theme), "Modular" set; audio crossfades Linear, +3 dB (default), -3 dB, S-curve.
- Titles: 2D, **3D titles** (materials: substance, paint, finish, distress, emit, placement; lighting styles and environment; glow/shadow), lower thirds, the Subtitle title; find/replace; text presets.
- Generators: Placeholder, Timecode, Shapes, backgrounds (still and animated), Live Drawing import.
- MotionVFX tools (subscription): mTracker 3D, mRotoAI, mFilmLook, mTracker Surface, mFlare 2, mPuppet, mTracker 3D Area, mFreezeFrame.

## 22. Audio

- Component-level editing, channel configuration, volume keyframes, fades, pan (stereo; surround modes Basic Surround, Create Space, Dialogue, Music, Ambience, Circle, Rotate, Back to Front, and others, with surround panner).
- **Enhancements**: EQ presets, **Voice Isolation** (amount), Loudness (amount, uniformity), Background Noise Removal (amount), Hum Removal (50/60 Hz).
- **Match Audio** (EQ match). Sync clips by timecode, content-created date, markers, start, waveform. Voiceover recording. Audio Units hosting.
- **Logic effects included (full list)**:
  - Distortion (7): Bitcrusher, Clip Distortion, Distortion, Distortion II, Overdrive, Phase Distortion, Ringshifter
  - Echo (4): Delay Designer, Modulation Delay, Stereo Delay, Tape Delay
  - EQ (4): AutoFilter, Channel EQ, Linear Phase EQ, Vintage EQ collection
  - Levels (12): Adaptive Limiter, Compressor, DeEsser 2, Enveloper, Expander, Gain, Limiter, Multichannel Gain, Multipressor, Noise Gate, Spectral Gate, Surround Compressor
  - Modulation (6): Chorus, Ensemble, Flanger, Phaser, Scanner Vibrato, Tremolo
  - Pitch (3): Pitch Correction, Pitch Shifter, Vocal Transformer
  - Reverb (4): ChromaVerb, Quantec Room Simulator, SilverVerb, Space Designer
  - Specialized (7): Correlation Meter, Direction Mixer, Exciter, MultiMeter, Stereo Spread, SubBass, Test Oscillator
  - Legacy (4): DeEsser, Denoiser, Fat EQ, PlatinumVerb

## 23. AI features (Final Cut Pro)

- Magnetic Mask, Auto Mask, Scene Removal Mask
- **Transcribe to Captions** (11.0, Apple silicon)
- **Generate Captions > Subtitles** (12.3): word-synced subtitle title clips; animation None/Fade/Scale/Highlight/Fill, by character/word/line/all; vertical social safe area. 13.0 added 23 caption/transcript languages
- Transcript Search, Visual Search, Beat Detection, Edit Detection
- Smooth Slo-Mo, Natural Motion Blur
- Match Color, Enhance Light and Color, balance color
- Voice Isolation, audio problem fixing
- Smart Conform, object tracking (ML), find people
- Image Playground and text-to-image generation

## 24. Captions and subtitles

- Closed captions: CEA-608, iTT, SRT (default since 13.0). Caption roles with language subroles; multilingual; format conversion; convert to subtitles.
- Import/export files; CEA-608 embeddable; burn in; relative or absolute timecodes.

## 25. Multicam

- Up to 64 angles, mixed formats and frame rates; view 2, 4, 9 or 16 per bank.
- Angle assignment: automatic (camera angle, name, ID), or one per clip. Ordering by timecode or content-created date. Sync automatically (incl. audio waveform), by timecode, date, start or markers.
- Angle editor for manual sync; cut or switch video, audio or both.

## 26. 360, stereo and spatial

- 360° mono/stereo projects, reorient, 360° titles and effects, 360° Patch, Tiny Planet.
- Stereo and spatial video (MV-HEVC): convergence-type properties, stereo projects, export for Vision Pro.

## 27. Export

- Export File (master): ProRes (all), H.264, HEVC, MV-HEVC, AVC-Intra, DV, DVCPRO HD, HDV, MPEG IMX, uncompressed 8/10-bit 4:2:2, XDCAM; MOV or MXF.
- Roles as files: single movie, multitrack MOV, separate files per role; multitrack MXF.
- Destinations: Social Platforms, Apple devices, still frame, image sequence, HTTP Live Streaming, email, Pixelmator Pro, Compressor presets (AAC, AIFF, AC3/EC3, FLAC, H.264 Blu-ray, image sequences, MP3, MPEG-2/4, WAV, plug-ins), bundles; batch share; segmented parallel export.

## 28. Interchange and automation

- **FCPXML 1.15** import/export of libraries, events, projects, clips (two earlier versions offered on export). Magnetic Masks not included.
- Motion templates (effects/titles/transitions/generators); FxPlug and Audio Units plugins; **workflow extensions** (third-party panels inside FCP); Compressor; iMovie and FCP for iPad import.
- The user guide documents no scripting API for editing operations. The documented automation route is generating FCPXML.

---

## Sources (opened)

- https://documents.blackmagicdesign.com/UserManuals/DaVinci_Resolve_21_Reference_Manual.pdf
- https://documents.blackmagicdesign.com/SupportNotes/DaVinci_Resolve_21_New_Features_Guide.pdf
- https://documents.blackmagicdesign.com/SupportNotes/DaVinci_Resolve_21_Supported_Codec_List.pdf
- https://documents.blackmagicdesign.com/SupportNotes/DaVinci_Resolve_Studio_21_Features.pdf
- https://www.blackmagicdesign.com/products/davinciresolve (and /whatsnew, /edit, /color, /fusion, /fairlight, /studio, /cut, /photo, /media)
- https://github.com/WheheoHu/bmd_doc (mirror of the shipped scripting README, `.pyi` stub and CHANGELOG, 21.2.2)
- https://gist.github.com/X-Raym/2f2bf453fc481b9cca624d7ca0e19de8 (21.0.4 README copy)
- https://github.com/Anbu-2006/davinci-resolve-studio-mcp (third-party MCP notes)
- https://www.newsshooter.com/2026/09/07/blackmagic-design-davinci-resolve-21-1/
- https://support.apple.com/en-us/102825 (Final Cut Pro release notes)
- https://help.apple.com/pdf/final-cut-pro/en_US/final-cut-pro-user-guide.pdf
- https://help.apple.com/pdf/fcp-logic-effects/en_US/final-cut-pro-logic-effects.pdf
- https://support.apple.com/guide/final-cut-pro/welcome/mac

The manuals, Apple guides and release notes were read in the sections relevant to this inventory, not cover to cover.

## Not verified

- **No hands-on testing.** Neither app was run. Every "CANNOT" in the API section is inferred from the absence of a method in the 21.2.2 stub.
- Resolve point-release dates (21.1 about 8 Sep, 21.2 about 4 Nov, 21.2.2 about 14 Dec 2026) come from search results, not Blackmagic pages.
- Final Cut Pro built-in video effect, transition, title and generator names: no complete official list found. Read them from an installed copy.
- Resolve Fusion title, Fusion effect and Fusion generator template names; Krokodove tool names (the manual chapter lists only the four layer tools).
- Full option list of Color Space Transform (color spaces and gammas).
- Numeric ranges and defaults are given only where the manual text stated them; most effect parameters have no documented range in what was read.
- (S) markers come from the 21.1 Studio features PDF and the 21 manual; effects marked in neither are treated as free. 21.2 may have changed some.
- The Blackmagic Deliver product page was not usable (the download looked like the landing page), so delivery facts come from the manual and codec list.
- Fusion category counts are of documented nodes; a few manual chapters repeat nodes (Spherical Camera, layer tools).
- Third-party MCP tool list for Resolve's native MCP server.
