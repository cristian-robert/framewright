# Photo editor feature inventory

Products: Photoshop (PS), Lightroom / Lightroom Classic / Camera Raw (LR / ACR), Affinity, Pixelmator Pro (PXM), Photoroom, Canva, Topaz Photo. Gathered 2026-12-23. Facts only.

**Reading the marks**
- No mark: taken from a page or search result listed in "Sources".
- `[m]`: from the researcher's background knowledge, NOT checked this session. Confirm before relying on a range or default.
- Adobe's help site (helpx.adobe.com) returned 403 to fetches, so Adobe parameters come from Adobe's PSD file-format spec, the Photoshop scripting reference mirror, the ag-psd types, ExifTool's Camera Raw tag list, and search results.

---

## 1. Layers and compositing

### Layer types
- Raster (pixel), Background (locked), Adjustment, Fill (Solid Color, Gradient, Pattern), Type, Shape (vector), Smart Object (embedded or linked), Video `[m]`, 3D (removed) `[m]`, Frame `[m]`, Artboard, Group, Generative layer `[m]`
- Affinity extras: live filter layers, mask layers, pixel/vector/text in one stack `[m for mask layers]`
- PXM: color adjustments layer (affects all below), effects layer, shape, text, video, mockup layers

### Layer properties
- Name, visibility, opacity 0-100% (stored 0-255), Fill 0-100% `[m]`, blend mode, position, locks (transparent pixels, image pixels, position, all), color label `[m]`, linking `[m]`
- Blending options `[m]`: channels R/G/B on/off, knockout none/shallow/deep, "Blend If" this-layer / underlying sliders 0-255 with split (feathered) thumbs per Gray/R/G/B

### Compositing math
- Premultiplied Porter-Duff: `co = αs·Fa·Cs + αb·Fb·Cb`
- With blending: `Cs' = (1−αb)·Cs + αb·B(Cb,Cs)`, then composite
- Source-over: `αo = αs + αb(1−αs)`
- Operators (Fa, Fb): Clear (0,0), Copy (1,0), Destination (0,1), Source-Over (1,1−αs), Destination-Over (1−αb,1), Source-In (αb,0), Destination-In (0,αs), Source-Out (1−αb,0), Destination-Out (0,1−αs), Source-Atop (αb,1−αs), Destination-Atop (1−αb,αs), XOR (1−αb,1−αs), Lighter (1,1)

### Blend modes (PS set, 27 + Pass Through)
Cb = backdrop, Cs = source, both 0..1. PSD keys in parentheses.

W3C-specified formulas:

| Mode | B(Cb,Cs) |
|---|---|
| Normal (norm) | Cs |
| Multiply (mul) | Cb·Cs |
| Screen (scrn) | Cb+Cs−Cb·Cs |
| Overlay (over) | HardLight(Cs,Cb) (operands swapped) |
| Darken (dark) | min(Cb,Cs) |
| Lighten (lite) | max(Cb,Cs) |
| Color Dodge (div) | Cb=0→0; Cs=1→1; else min(1, Cb/(1−Cs)) |
| Color Burn (idiv) | Cb=1→1; Cs=0→0; else 1−min(1,(1−Cb)/Cs) |
| Hard Light (hLit) | Cs≤.5 → Multiply(Cb,2Cs); else Screen(Cb,2Cs−1) |
| Soft Light (sLit, W3C) | Cs≤.5 → Cb−(1−2Cs)·Cb·(1−Cb); else Cb+(2Cs−1)(D(Cb)−Cb); D = ((16Cb−12)Cb+4)Cb if Cb≤.25 else √Cb |
| Difference (diff) | \|Cb−Cs\| |
| Exclusion (smud) | Cb+Cs−2CbCs |
| Hue (hue) | SetLum(SetSat(Cs,Sat(Cb)),Lum(Cb)) |
| Saturation (sat) | SetLum(SetSat(Cb,Sat(Cs)),Lum(Cb)) |
| Color (colr) | SetLum(Cs,Lum(Cb)) |
| Luminosity (lum) | SetLum(Cb,Lum(Cs)) |

Helpers:
- `Lum(C)=0.3R+0.59G+0.11B`
- `Sat(C)=max−min`
- `SetLum(C,l)`: add (l−Lum(C)) to each channel, then ClipColor
- `ClipColor(C)`: L=Lum, n=min, x=max; if n<0: C=L+(C−L)·L/(L−n); if x>1: C=L+(C−L)(1−L)/(x−L)
- `SetSat(C,s)`: if max>min: mid=(mid−min)·s/(max−min), max=s; else mid=max=0; min=0

PS-only modes (formulas `[m]`; clamp 0..1):

| Mode | Formula |
|---|---|
| Dissolve (diss) | per pixel, output source if rand() < αs, else backdrop |
| Linear Burn (lbrn) | Cb+Cs−1 |
| Linear Dodge/Add (lddg) | Cb+Cs |
| Darker Color (dkCl) | whole pixel with the lower luminosity/channel sum |
| Lighter Color (lgCl) | whole pixel with the higher one |
| Vivid Light (vLit) | Cs≤.5 → ColorBurn(Cb,2Cs); else ColorDodge(Cb,2Cs−1) |
| Linear Light (lLit) | Cb+2Cs−1 |
| Pin Light (pLit) | Cs≤.5 → min(Cb,2Cs); else max(Cb,2Cs−1) |
| Hard Mix (hMix) | Cb+Cs≥1 → 1 else 0 (per channel) |
| Subtract (fsub) | Cb−Cs |
| Divide (fdiv) | Cb/Cs |
| Pass Through (pass) | groups only: children blend directly with layers below |

- Photoshop's own Soft Light differs from W3C `[m]`: Cs≤.5 → 2CbCs+Cb²(1−2Cs); else 2Cb(1−Cs)+√Cb(2Cs−1)
- Painting-tool-only modes `[m]`: Behind, Clear

### Layer styles / effects (10)
Fields from ag-psd types and Adobe PSD spec; ranges `[m]`. Global: effects enabled, scale 1-1000%, Global Light angle 0-359 (spec) and altitude 0-90. Multiple instances allowed: Drop Shadow, Inner Shadow, Color Overlay, Gradient Overlay, Stroke.

1. **Drop Shadow**: blend mode, color, opacity, angle, use global light, distance (0-30000 px), spread/choke (0-100%), size (0-250 px), contour, anti-aliased, noise, "layer knocks out drop shadow"
2. **Inner Shadow**: blend, color, opacity, angle, global light, distance, choke, size, contour, anti-aliased, noise
3. **Outer Glow**: blend, opacity, noise, color or gradient, technique softer/precise, spread, size, contour, anti-aliased, range, jitter
4. **Inner Glow**: as Outer Glow plus source edge/center, choke
5. **Bevel & Emboss**: style (outer bevel, inner bevel, emboss, pillow emboss, stroke emboss), technique (smooth, chisel hard, chisel soft), depth 1-1000%, direction up/down, size, soften 0-16 px, angle, altitude, global light, gloss contour, anti-alias, highlight blend/color/opacity, shadow blend/color/opacity, Contour sub-effect (contour, range), Texture sub-effect (pattern, scale, depth, invert)
6. **Satin**: blend, color, opacity, angle, distance, size, contour, anti-aliased, invert
7. **Color Overlay**: blend, color, opacity
8. **Gradient Overlay**: blend, opacity, gradient (solid: color stops, opacity stops, smoothness; noise: roughness, color model, seed, restrict colors, transparency), style (linear, radial, angle, reflected, diamond), angle, scale 10-150%, reverse, dither, align with layer, offset, interpolation (classic, perceptual, linear, smooth)
9. **Pattern Overlay**: blend, opacity, pattern, angle, scale 1-1000%, phase/offset, align with layer
10. **Stroke**: size 1-250 px, position inside/center/outside, blend, opacity, overprint, fill type color/gradient/pattern

- PXM layer styles: fill (color/gradient), outline, shadow, inner shadow, style presets

### Masks
- Layer (raster) mask: grayscale; density 0-100%, feather (px), disable, invert, link/unlink, apply, delete
- Vector mask: path; density, feather
- Smart-filter mask: density, feather
- Clipping mask: layer clipped to the alpha of the base layer below
- Quick Mask mode `[m]`; alpha channels, save/load selection `[m]`
- Affinity: mask layers, live masks (luminosity, hue range, band pass) `[m]`
- PXM: bitmap masks, vector masks, clipping masks, selection→mask

### Groups and Smart Objects
- Groups: nesting, group opacity/blend/mask/styles; Pass Through default `[m]`
- Smart Object `[m]`: non-destructive transform and warp, embedded or linked, edit contents, replace contents, new via copy, export contents, rasterize, stack modes (mean, median, max, min, range, std dev, variance, summation, entropy, skewness, kurtosis)
- Smart Filters `[m]`: reorderable, per-filter blend mode and opacity, shared filter mask, re-editable
- Layer comps, merge down/visible, flatten, align/distribute, auto-align layers, auto-blend layers (panorama / stack focus) `[m]`

---

## 2. Adjustment layers

### PS list (19 adjustments + 3 fill layers)

| Adjustment | Parameters and ranges |
|---|---|
| Brightness/Contrast | brightness −150..150 `[m]` (scripting API: −100..100), contrast −50..100 `[m]` (API: −100..100), use legacy, auto |
| Levels | per composite and channel: input black 0..253, input white 2..255, gamma 0.10..9.99, output black/white 0..255; auto; black/gray/white eyedroppers |
| Curves | per channel 2-19 points (spec; scripting API 2-14), coords 0..255, or freehand 256-entry LUT; auto |
| Exposure | exposure −20..20 `[m]`, offset −0.5..0.5 `[m]`, gamma correction 9.99..0.01 `[m]` |
| Color & Vibrance (new 2026) | white balance (temperature/tint), vibrance, saturation (slider set partly `[m]`) |
| Vibrance | vibrance −100..100, saturation −100..100 `[m]` |
| Hue/Saturation | master + reds, yellows, greens, cyans, blues, magentas: hue −180..180, saturation −100..100, lightness −100..100; per range 4 boundary stops; colorize: hue 0..360, sat 0..100, light −100..100 |
| Color Balance | shadows / midtones / highlights × cyan-red, magenta-green, yellow-blue (−100..100), preserve luminosity |
| Black & White | reds, yellows, greens, cyans, blues, magentas (−200..300 `[m]`), tint on/off + color, auto |
| Photo Filter | filter preset (warming/cooling etc. `[m]`) or custom color, density 1..100% `[m]`, preserve luminosity |
| Channel Mixer | per output channel: R, G, B, constant (−200..200% `[m]`), monochrome |
| Color Lookup | 3D LUT (.cube, .3dl, .look), abstract profile, device link; dither; data/table order |
| Clarity & Dehaze (27.3, Jan 2026) | clarity, dehaze (−100..100 `[m]`) |
| Grain (27.3, Jan 2026) | film-style grain (amount/size/roughness `[m]`) |
| Invert | none |
| Posterize | levels 2..255 `[m]` |
| Threshold | level 1..255 `[m]` |
| Gradient Map | gradient (solid or noise), dither, reverse, interpolation method |
| Selective Color | reds, yellows, greens, cyans, blues, magentas, whites, neutrals, blacks × C/M/Y/K (−100..100), relative/absolute |

Fill layers: Solid Color; Gradient (style, angle, scale, reverse, dither); Pattern (scale, angle, link).

### Destructive-only Image > Adjustments `[m]`
Shadows/Highlights (amount, tone width, radius; color, midtone contrast, black/white clip), HDR Toning, Match Color, Replace Color (fuzziness 0..200; hue/sat/lightness), Equalize, Desaturate, Auto Tone, Auto Contrast, Auto Color, Variations (legacy)

### Affinity adjustments
Levels, White Balance, HSL, Curves, Gradient Map, Selective Color, LUT, Recolor, Black & White, Brightness/Contrast, Posterise, Vibrance, Exposure, Shadows/Highlights; also `[m]`: Channel Mixer, Color Balance, Invert, Threshold, Lens Filter, Split Toning, OCIO, Normals, Soft Proof

### PXM color adjustments
White balance; hue, saturation, vibrance; exposure, brightness, contrast (+ highlights); clarity and texture (selective); color wheels / color grading; levels; curves; channel mixer; sharpen; vignette; film grain; black & white / sepia; remove color; replace color; invert; LUTs; presets (Classic Films, Vintage, Black & White); ML Auto Enhance; Match Colors; remove banding; decontaminate colors. "Texture-aware" algorithm on by default.

---

## 3. Filters

### Photoshop (ranges from scripting reference unless `[m]`)

**Blur**
- Average (none); Blur; Blur More
- Gaussian Blur: radius 1.0..250 px (dialog 0.1..1000 `[m]`)
- Box Blur: radius `[m]`; Shape Blur: radius, shape `[m]`
- Motion Blur: angle −360..360, distance 1..999 px
- Radial Blur: amount 1..100, method spin/zoom, quality, center
- Smart Blur: radius 0..1000, threshold 0..1000, quality, mode (normal, edge only, overlay edge)
- Surface Blur: radius 1..100, threshold 2..255 `[m]`
- Lens Blur: depth source, focal distance 0..255, invert depth, iris shape, radius, blade curvature, rotation, specular brightness, specular threshold, noise amount, distribution, monochromatic

**Blur Gallery** `[m]`
- Field Blur (pins, blur px), Iris Blur (ellipse, feather, roundness), Tilt-Shift (blur, distortion, symmetric), Path Blur (speed, taper, strobe flashes), Spin Blur (angle); shared bokeh (light bokeh, bokeh color, light range), motion-blur effects, noise

**Sharpen**
- Sharpen; Sharpen More; Sharpen Edges
- Unsharp Mask: amount 1..500%, radius 0.1..250 px, threshold 0..255
- Smart Sharpen `[m]`: amount 1..500%, radius 0.1..64, reduce noise 0..100%, remove gaussian/lens/motion (angle), shadow & highlight fade amount / tonal width / radius
- Shake Reduction: discontinued `[m]`

**Noise**
- Add Noise: amount 0.1..400%, uniform/gaussian, monochromatic
- Despeckle
- Dust & Scratches: radius 1..16, threshold 0..255
- Median: radius 0..100 (API)
- Reduce Noise `[m]`: strength 0..10, preserve details, reduce color noise, sharpen details, remove JPEG artifact, per-channel

**Distort**
- Displace: h/v scale −999..999, stretch or tile, wrap/repeat edges, map file
- Pinch: −100..100
- Polar Coordinates: rectangular↔polar
- Ripple: amount −999..999, size S/M/L
- Shear: curve points, wrap/repeat
- Spherize: −100..100, mode normal/horizontal/vertical
- Twirl: angle −999..999
- Wave: generators 1..999, wavelength 1..999, amplitude 1..999, scale h/v, type sine/triangle/square, undefined areas, seed
- ZigZag: amount −100..100, ridges, style (around center, out from center, pond ripples)
- Filter Gallery distort: Diffuse Glow (graininess 0..10, glow 0..20, clear 0..20), Glass (distortion 0..20, smoothness 1..15, texture, scaling 50..200, invert), Ocean Ripple (size 1..15, magnitude 0..20)

**Pixelate** `[m]`: Color Halftone (max radius 4..127, 4 screen angles), Crystallize (cell 3..300), Facet, Fragment, Mezzotint (10 types), Mosaic (cell 2..200), Pointillize (cell 3..300)

**Render**
- Clouds, Difference Clouds, Fibers `[m]` (variance, strength)
- Lens Flare: brightness 10..300%, center, lens type
- Lighting Effects `[m]` (point/spot/infinite lights, texture channel)
- Flame, Picture Frame, Tree `[m]`

**Stylize** `[m]`: Diffuse, Emboss (angle, height, amount 1..500%), Extrude, Find Edges, Oil Paint (stylization, cleanliness, scale, bristle detail, lighting angle, shine), Solarize, Tiles, Trace Contour, Wind (wind/blast/stagger, direction); gallery: Glowing Edges

**Other**
- Custom: 5×5 kernel (25 values), scale, offset
- High Pass: radius (px)
- Maximum / Minimum: radius 0..100 (API), preserve squareness/roundness `[m]`
- Offset: h/v −6144..6144, undefined areas (background, repeat, wrap)

**Video**: De-Interlace (odd/even, duplicate/interpolate), NTSC Colors

**Filter Gallery** `[m]` (stackable)
- Artistic (15): Colored Pencil, Cutout, Dry Brush, Film Grain, Fresco, Neon Glow, Paint Daubs, Palette Knife, Plastic Wrap, Poster Edges, Rough Pastels, Smudge Stick, Sponge, Underpainting, Watercolor
- Brush Strokes (8): Accented Edges, Angled Strokes, Crosshatch, Dark Strokes, Ink Outlines, Spatter, Sprayed Strokes, Sumi-e
- Sketch (14): Bas Relief, Chalk & Charcoal, Charcoal, Chrome, Conté Crayon, Graphic Pen, Halftone Pattern, Note Paper, Photocopy, Plaster, Reticulation, Stamp, Torn Edges, Water Paper
- Texture (6): Craquelure, Grain, Mosaic Tiles, Patchwork, Stained Glass, Texturizer
- Texture Fill (scripting)

**Special dialogs** `[m]`: Camera Raw Filter, Lens Correction, Adaptive Wide Angle, Liquify, Vanishing Point, Neural Filters

**Neural Filters**: Featured: Smart Portrait, Skin Smoothing, Super Zoom, JPEG Artifacts Removal, Colorize, Style Transfer, Makeup Transfer. Beta: Photo Restoration, Harmonization, Landscape Mixer, Depth Blur, Color Transfer. (Third-party list, may be dated.)

### Affinity filters
- Seen in sources: Gaussian, Box, Median, Bilateral, Motion, Lens, Portrait Blur, Bloom; High Pass, Unsharp Mask, Clarity, Multi Band Sharpening; Denoise, Add Noise; Vignette; Ripple, Twirl, Spherical, Displace, Pinch/Punch; Glitch; Colorize (AI), Super Resolve (AI). Most exist as non-destructive live filters.
- `[m]`: Maximum/Minimum, Field, Depth of Field, Zoom, Radial, Diffuse Glow, Mirror, Perlin noise, Perspective, Deform, Mesh Warp, Procedural Texture, Frequency Separation, Inpainting, Halftone, Pixelate, Voronoi, Lighting, Shadows/Highlights, Equalise

### Pixelmator Pro effects
- Blur (9): Gaussian, Box, Disc, Motion, Zoom, Spin, Bokeh, Tilt-Shift, Focus
- Distortion (8): Bump, Pinch, Twirl, Displacement Map, Circle Splash, Hole, Light Tunnel, Vortex
- Sharpen (2): Sharpen, Sharpen Luminance
- Color Adjustment (9): Exposure Adjust, Color Controls, Hue Adjust, Color Monochrome, Sepia Tone, False Color, Gradient Map, Invert, Threshold
- Tile: Kaleidoscope, Triangle Kaleidoscope, Snowflake, Tessera, Pinwheel, Shutters, Brickwork, Op, Funhouse, Lattice, Windmill, Triangle, Hexagon (list may continue)
- Stylize: Light Leak, Bokeh, Vignette, Pixelate, Pointillize, Crystallize, Bloom, Gloom, Spot Light, Posterize, Grain, Noise, Comics (list may continue)
- Halftone (5): Circular Screen, CMYK Halftone, Dot Screen, Hatched Screen, Line Screen (params: width, sharpness, angle)
- Other (5): Perspective Transform, Mask to Alpha, High Pass, Low Pass, Frequency Separation
- Generator and Fill categories exist; contents not retrieved

### Topaz Photo enhancements
- RAW Denoise (Bayer raw: joint demosaic+denoise, hot pixels)
- Denoise (non-raw): models Normal and stronger; strength; minor deblur
- Sharpen: Standard, Strong, Lens Blur, Motion Blur; also Wildlife/Portrait models; strength, minor denoise, selection mask
- Super Focus (generative refocus for missed focus; v1-v3)
- Upscale & Resize: up to 6× (max 32,000 px long side), downscale, DPI
- Wonder (generative upscale + repair; v1-v3.5; cloud limit 128 MP)
- Recover Faces (v2/v3; strength, default 80; per-face selection)
- Preserve Text (manual mask / select all; models Low Resolution, Noisy/Compressed, …)
- Remove Object (generative Remove v2); Spot Healing brush; Dust & Scratch
- Adjust Lighting (v1/v2; auto subject selection); Balance Color (temperature default 50, opacity 0..100 default 100)
- Grain (Gaussian, Grey, Silver Rich; strength, intensity, size)
- Autopilot, presets, batch, per-filter selection masks, crop & straighten
- Gigapixel CLI (sibling product): denoise / sharpen / compression 1..100, face recovery 1..100
- Suggested order: RAW Denoise → Dust & Scratch → Super Focus → Denoise → Sharpen → Remove → Lighting → Color → Faces → Text → Upscale

---

## 4. Selection tools

### PS tools
- Marquee: rectangular, elliptical, single row, single column; Lasso, Polygonal, Magnetic (width, contrast, frequency); Object Selection (rectangle/lasso/hover); Quick Selection; Magic Wand (tolerance 0..255 `[m]`, contiguous, anti-alias, sample all layers); Pen path → selection
- Modes: new, add, subtract, intersect

### Semantic / AI
- Select Subject (device or cloud `[m]`), Select Sky, Object Selection (per object, hover object finder), Remove Background (quick action), Select People (person parts) `[m]`, Find distractions: wires/cables, people (Remove tool)
- Select > Color Range (sampled colors, reds…magentas, highlights/midtones/shadows, skin tones, out of gamut; fuzziness 0..200; localized clusters)
- Select > Focus Area `[m]`
- Select and Mask `[m]`: edge radius 0..250, smart radius, smooth 0..100, feather 0..1000 px, contrast 0..100%, shift edge −100..100%, decontaminate colors, refine hair, refine edge brush, output to selection/mask/layer/document
- Modify `[m]`: feather, expand, contract, smooth, border, grow, similar, inverse, transform selection

### LR AI selections (as masks)
- Subject, Sky, Background, Objects, People, Landscape, Depth Range (AI depth map since LR Classic 16.0 when no camera depth)
- Landscape parts: Sky, Snow, Architecture, Vegetation, Water, Natural Ground, Artificial Ground, Mountains
- People parts `[m]`: whole person, face skin, body skin, eyebrows, eye sclera, iris & pupil, lips, teeth, hair, facial hair, clothes; per individual or all; Check All / Check None

### PXM (9 selection tools)
Rectangular, Oval, Row, Column, Free, Polygonal, Magnetic, Color Selection, Quick Selection; plus Select Subject; refine/modify; selection → mask

### Affinity `[m]`
Marquee set, Freehand, Selection Brush, Flood Select, Object Selection (ML), Select Subject (ML), select sampled color / tonal range, Refine Selection

### Photoroom segmentation
- Salient-object background removal; HD removal; download mask; keep existing alpha; green-screen despill; uncertainty score
- `segmentation.mode` keepSalientObject | ignoreSalientObject; `segmentation.prompt` / `negativePrompt` (text-guided, preview)

---

## 5. Retouching

- Spot Healing Brush (content-aware, create texture, proximity match) `[m]`
- Healing Brush (sampled source, aligned, sample layers) `[m]`
- Patch (source/destination, content-aware: structure 1..7, color 0..10) `[m]`
- Clone Stamp (source point, aligned, sample current/below/all; opacity, flow) + Clone Source panel (5 sources, offset, scale, rotate) `[m]`
- Pattern Stamp, History Brush `[m]`
- Content-Aware Fill workspace `[m]`: sampling area, color adaptation, rotation adaptation, scale, mirror, output to layer
- Content-Aware Move (move/extend; structure, color) `[m]`
- Content-Aware Scale: amount 0..100%, protect alpha channel, protect skin tones `[m]`
- Remove tool: brush over object; generative AI on/off modes; wires and people detection
- Red Eye (pupil size, darken amount) `[m]`; LR Eye Correction: red eye, pet eye, Open Eyes (AI, uses other photos of same person)
- Frequency separation: PS manual recipe (blur low layer + Apply Image / High Pass high layer in Linear Light) `[m]`; PXM built-in effect; Affinity filter `[m]`
- Liquify `[m]` tools: Forward Warp, Reconstruct, Smooth, Twirl, Pucker, Bloat, Push Left, Freeze Mask, Thaw Mask, Face; brush size, density, pressure, rate; mesh save/load
- Face-Aware Liquify: eyes, nose, mouth, face shape sliders (auto face detection); details `[m]`: eye size/height/width/tilt/distance, nose height/width, smile, upper/lower lip, mouth width/height, forehead, chin height, jawline, face width
- PXM reshape: Distort, Bump, Pinch, Twirl (brush size, strength); Warp layer
- Toning brushes: Dodge, Burn (range shadows/midtones/highlights, exposure 1..100%, protect tones), Sponge (saturate/desaturate, vibrance), Blur, Sharpen, Smudge `[m]`; PXM equivalents: lighten/darken, sharpen/soften, smudge, saturation
- PXM Repair and Clone tools (brush size, sample all layers)
- Skin: Neural Skin Smoothing (blur, smoothness `[m]`); LR Blemish Removal (sliders Blemishes = temporary, Natural Marks = permanent); LR People mask on face skin + negative texture/clarity `[m]`; Photoroom AI Beautifier (`ai.auto`, `ai.food`, `ai.car`)
- LR Remove panel: Remove / Heal / Clone modes, size, feather, opacity `[m]`; Generative Remove; Visualize Spots; Distraction Removal: reflections, people, dust, blemishes

---

## 6. Lightroom / Camera Raw develop

Versions: LR Classic 16.1 / Lightroom Desktop 10.1 / Mobile 12.1 (Dec 2026). XMP keys use the `crs:` namespace. Ranges `[m]` unless noted.

### Top strip
Histogram with clipping warnings; Vectorscope (new in 16.0); tools: Crop & Straighten, Remove, Eye Correction, Masking

### Profile
Treatment color / B&W; profile browser (Adobe Raw, Camera Matching, Creative, B&W), amount 0..200; ProcessVersion

### Basic
| Slider (crs key) | Range |
|---|---|
| White balance preset | As Shot, Auto, Daylight, Cloudy, Shade, Tungsten, Fluorescent, Flash, Custom (sourced list); eyedropper |
| Temperature | raw 1500..50000 K (lower bound sourced); non-raw −150..100 (lower bound sourced) |
| Tint | −150..150 raw; −100..100 non-raw |
| Exposure (Exposure2012) | −5..+5 EV |
| Contrast, Highlights, Shadows, Whites, Blacks | −100..100 |
| Texture, Clarity, Dehaze | −100..100 |
| Vibrance, Saturation | −100..100 |

Auto tone button; HDR edit toggle (HDREditMode, HDRMaxValue) with SDR rendition: SDRBlend, SDRBrightness, SDRContrast, SDRHighlights, SDRShadows, SDRWhites

### Tone Curve
- Parametric: Highlights, Lights, Darks, Shadows (−100..100); 3 split points (ParametricShadowSplit, MidtoneSplit, HighlightSplit)
- Point curve: RGB composite + R, G, B (ToneCurvePV2012*); presets Linear, Medium Contrast, Strong Contrast
- Refine Saturation slider 0..100; targeted adjustment tool

### Color Mixer (HSL) and B&W
- 8 bands: Red, Orange, Yellow, Green, Aqua, Blue, Purple, Magenta × Hue, Saturation, Luminance (−100..100)
- B&W mix: GrayMixer for the same 8 bands
- Point Color: sampled swatches with hue/sat/lum shift, range controls, Variance (added 15.0)

### Color Grading
Shadows, Midtones, Highlights, Global: hue 0..360, saturation 0..100, luminance −100..100; Blending 0..100 (def 50); Balance −100..100. Legacy split-toning keys still exist. Available per mask since 16.0.

### Detail
- Sharpening: Amount 0..150, Radius 0.5..3.0 (def 1.0), Detail 0..100 (def 25), Masking 0..100. Raw default amount 40
- Manual noise reduction: Luminance 0..100, Detail 0..100 (def 50), Contrast 0..100; Color 0..100 (raw def 25), Detail (def 50), Smoothness (def 50)
- AI Denoise: amount 1..100 (def 50); raw, and since 16.1 also JPEG, HEIC, PNG, PSD, TIFF
- Raw Details: AI demosaic (toggle)
- Super Resolution: 2× linear (4× pixels)
- Also: Topaz Gigapixel / generative upscale integration (Feb 2026)

### Lens Corrections
- Remove chromatic aberration; enable profile corrections (make/model/profile; distortion and vignetting scale 0..200)
- Manual: distortion −100..100; vignetting amount −100..100, midpoint 0..100
- Defringe: purple amount 0..20, purple hue range; green amount 0..20, green hue range

### Lens Blur
Amount 0..100; bokeh shape (several, with shape detail, aspect, rotation); cat-eye amount and scale; spherical aberration; highlights boost and threshold; focal range (subject or click-to-focus); depth map visualize; refine brush

### Transform (Geometry)
- Upright: Off, Auto, Guided (up to 4 guides), Level, Vertical, Full
- Vertical, Horizontal −100..100; Rotate −10..10; Aspect −100..100; Scale 50..150; X/Y offset −100..100
- Projection slider (new 16.0: normalizes faces in wide-angle corners); Constrain crop

### Effects
- Post-crop vignette: style (Highlight Priority, Color Priority, Paint Overlay), Amount −100..100, Midpoint 0..100, Roundness −100..100, Feather 0..100, Highlights 0..100
- Grain: Amount 0..100, Size 0..100 (def 25), Roughness 0..100 (def 50)
- Glow (16.0): styles Bloom, Diffusion, Halation, Motion, Streak; amount (per mask), range, spread, warmth (shared); direction and softness for Motion/Streak

### Calibration
Process version; shadow tint; Red, Green, Blue primary hue and saturation (−100..100)

### Crop
Aspect presets and custom, lock, straighten angle −45..45, auto straighten, rotate, flip, overlay guides, constrain to image; Generative Expand (15.5)

### Masking
- Types: Subject, Sky, Background, Objects (brush/rectangle), People, Landscape, Brush (size, feather, flow, density, Auto Mask; A/B brushes), Linear Gradient, Radial Gradient (feather, invert), Range: Color, Luminance, Depth
- Combine: Add, Subtract, Intersect, Invert; rename; duplicate; mask groups; mask Amount; overlay modes; AI mask refinement (15.5); Feather and Edge controls (16.0, third-party report)
- Per-mask sliders (crs names): Temperature, Tint, Exposure, Contrast, Highlights, Shadows, Whites, Blacks, Texture, Clarity, Dehaze, Hue, Saturation, Sharpness, Noise (LuminanceNoise), Moiré, Defringe, Color tint swatch (ToningHue/Saturation); plus tone curve, Point Color, Color Grading, Glow

### Presets, sync, batch
- Presets: save any subset of settings, groups, Amount slider, adaptive presets (AI masks), ISO/camera-specific defaults, import/export XMP; film presets (15.3)
- Copy/paste settings, Previous, Sync (selected settings), Auto Sync, batch AI mask recompute, Quick Develop (relative adjustments)
- Snapshots, history, virtual copies, before/after, reference view, soft proofing `[m]`

### Photo Merge `[m]`
- HDR: auto align, auto settings, deghost (none/low/medium/high), output DNG
- Panorama: projection spherical/cylindrical/perspective, boundary warp 0..100, auto crop, fill edges
- HDR Panorama (one step)

### Library / culling
Ratings, flags, color labels, keywords (keyword sync 15.4), smart collections, metadata filters, AI assisted culling (focus, eyes, exposure issues), visual-similarity stacking, duplicate detection, tethering, WebP import/export

---

## 7. Geometry
- Crop: free/ratio/size+resolution presets, delete or keep cropped pixels, straighten by line, content-aware corners, generative expand; Perspective Crop `[m]`
- Image Size (resample: preserve details 2.0, bicubic smoother/sharper, bilinear, nearest) `[m]`; Canvas Size with anchor; Trim; Reveal All `[m]`
- Free Transform: scale, rotate, skew, distort, perspective, flip, rotate 90/180 `[m]`
- Warp styles (from PSD types): arc, arcLower, arcUpper, arch, bulge, shellLower, shellUpper, flag, wave, fish, rise, fisheye, inflate, squeeze, twist, cylinder, custom mesh
- Perspective Warp (layout/warp quads); Vanishing Point `[m]`
- Puppet Warp: pins, mode rigid/normal/distort, density, expansion, rotate auto/fixed, pin depth
- Lens Correction filter: remove distortion, CA, vignette, vertical/horizontal perspective, angle `[m]`; Adaptive Wide Angle `[m]`
- Align/distribute, auto-align `[m]`
- Photoroom: perspective correction, smart cropping, positioning (`padding`/`margin` 0..0.49 or %/px per side; `scaling` fit|fill; `horizontalAlignment` left|center|right; `verticalAlignment` top|center|bottom; `referenceBox` subjectBox|originalImage; snap on cropped sides default true)
- PXM: auto crop and straighten (ML), rotate/flip, trim, reveal, ML resize

## 8. Text and shapes

### Text
- Point text, paragraph (box) text, vertical text, text on a path, text inside shape, warp text
- Character: font, size, leading/auto, kerning (auto/manual), tracking, horizontal and vertical scale, baseline shift, faux bold/italic, all caps, small caps, super/subscript, underline, strikethrough, fill color, stroke color and width, ligatures, discretionary ligatures, language, no-break, anti-alias (none, sharp, crisp, strong, smooth)
- Paragraph: align left/center/right and justify variants, indents (first line, start, end), space before/after, hyphenation settings, word/letter/glyph spacing, hanging punctuation, composer
- Variable fonts, OpenType features, character/paragraph styles, glyphs panel, convert to shape/outline, rasterize `[m]`
- PXM: basic text, text on path, style presets, outline/shape conversion
- Canva `[m]`: text effects (shadow, lift, hollow, splice, outline, echo, glitch, neon, background), curve, font combinations

### Shapes and vector
- Rectangle (corner radius), ellipse, triangle, polygon (sides, star), line (arrowheads), custom shapes `[m]`
- Pen, Freeform Pen, Curvature Pen; anchor edit; path operations (combine, subtract, intersect, exclude) `[m]`
- Appearance: fill (none/color/gradient/pattern), stroke width, alignment inside/center/outside, caps butt/round/square, joins miter/round/bevel, dashes
- Brush/paint engine `[m]`: brush, pencil, eraser (normal, background, magic), gradient, paint bucket, color replacement, mixer brush; size, hardness, opacity, flow, smoothing, dynamics

## 9. AI / generative features
- PS: Generative Fill, Generative Expand, Remove tool, Generative Upscale, Harmonize, Generate Image `[m]`, Generate Background `[m]`, Generate Similar `[m]`, Neural Filters, Sky Replacement `[m]`, Select Subject/Sky/People
- LR: Denoise, Raw Details, Super Resolution, Lens Blur, AI masks, AI depth, Generative Remove, Generative Expand, reflection / people / dust / blemish removal, Open Eyes, assisted culling, natural-language search, Quick Actions, preference to disable generative AI (16.1)
- Affinity (Canva AI) `[m` except Portrait Blur, Colorize, Super Resolve`]`: object selection, subject segmentation, portrait lighting/blur, depth selection, super resolution, colorize, generative fill/expand/remove
- PXM: ML Super Resolution, ML Enhance, denoise, match colors, remove background, decontaminate, auto crop, repair, generate image / modify image / generate shapes
- Photoroom (API): AI Backgrounds (`background.prompt`, `seed`, `guidance.imageUrl` + `guidance.scale` 0..1 def 0.6, `expandPrompt`), AI Expand, AI Uncrop, AI Upscale (`ai.fast` input ≤1000², `ai.slow` ≤512²), AI Relight (`ai.auto`, `ai.preserve-hue-and-saturation`, `ai.optimize-portrait`), AI Text Removal (`ai.artificial` / `ai.natural` / `ai.all`), Edit With AI (prompt + reference images), image from prompt, Flat Lay, Ghost Mannequin, AI Ironing, Virtual Model / Try-On (model, pose ×12, scene, quality standard/advanced/premium), AI Beautifier
- Canva: Magic Edit, Magic Eraser, Magic Grab, Magic Expand, BG Remover, BG Generator, Upscale, Magic Layers, Style Match, Image to Video, Magic Media / Magic Write `[m]`, Grab Text `[m]`
- Topaz: see section 3
- Provenance: C2PA Content Credentials (Photoroom `contentCredentials.mode` auto|always; PS export `[m]`)

## 10. Automation
- PS Actions `[m]`: record/play, modal stops, conditional actions, action sets, shortcut
- Batch (folder → action → naming), Droplets, Image Processor (JPEG/PSD/TIFF, resize, action) `[m]`
- Scripts: ExtendScript / AppleScript / VBScript; UXP plugins and scripting; script events manager; batchPlay `[m]`
- Variables / data sets (text replacement, pixel replacement, visibility) → export data sets as files `[m]`
- Generator (layer-name asset export) `[m]`; Contact Sheet II, Photomerge, Merge to HDR Pro, Load Files into Stack, Statistics `[m]`
- LR: presets, sync/auto sync, export presets, multiple export presets at once, publish services, watched/auto import, Lua SDK, Adobe cloud Lightroom API (apply presets)
- Affinity: macros + batch jobs `[m]`
- PXM: AppleScript, Shortcuts actions, Automator `[m]`
- Photoroom: single-call REST `/v2/edit` (GET or POST), `templateId` rendering, batch over folder / Drive / Sheets / Excel, Zapier, Make, Shortcuts, sandbox mode, seeds for reproducibility
- Canva: Bulk Create from CSV/table `[m]`, apps/Connect APIs `[m]`
- Topaz: Autopilot, batch queue, presets, host plugins (PS, LR, Capture One, Apple Photos, Affinity); CLI (`tpai`, legacy Photo AI)

## 11. Export

### Formats
- PS `[m` mostly`]`: PSD, PSB, TIFF, PNG, JPEG, GIF (animated), WebP, AVIF, BMP, TGA, PDF, EPS, HEIF, OpenEXR/HDR; Export As: PNG, JPG, GIF, SVG
- LR (File Settings): JPEG, JPEG XL, AVIF, PSD, TIFF, PNG, DNG, Original; HDR output for non-raw formats except JPEG
- PXM: JPEG, PNG, TIFF, HEIC, PSD, plus others `[m]` (WebP, GIF, PDF, SVG, video)
- Photoroom: `export.format` png (def) | jpeg | webp | avif (JPEG quality 80); `export.dpi` 72..1200; `outputSize` auto | originalImage | croppedSubject | WxH; `maxWidth`/`maxHeight`

### Options
- Quality: PS Export As 1..100%; Save a Copy JPEG 0..12; LR 0..100 `[m]` with optional file-size limit
- PNG: transparency (32-bit) / smaller file (8-bit) / 24-bit
- JPEG: baseline, optimized, progressive scans, matte `[m]`; TIFF: compression none/LZW/ZIP, 8/16-bit, layers `[m]`
- Color: convert to sRGB, embed profile; LR color space sRGB, Display P3, Adobe RGB, ProPhoto, custom ICC `[m for list]`; bit depth 8/10/16/32 `[m]`; modes RGB, CMYK, Lab, Grayscale, Indexed, Bitmap, Duotone, Multichannel `[m]`; soft proof, assign/convert profile, rendering intent
- Metadata: PS Export As: none or copyright + contact; LR: copyright only / copyright+contact / all except camera / all; remove location, person info; keyword hierarchy `[m]`; Photoroom `preserveMetadata` never|xmp|exifSubset|exifSubsetWithXmpCompatibility; Photoroom `colorSpace` original|sRGB
- Sizing: LR resize to fit W×H, dimensions, long edge, short edge, megapixels, percent; don't enlarge; resolution (print 180..480 ppi suggested for inkjet)
- Output sharpening: screen / matte / glossy × low / standard / high
- Watermark (text or graphic), file-name templates, prefix/suffix (Topaz too), post-export action, overwrite toggle
- Export for web: Save for Web (legacy: 2-up/4-up preview, GIF palette/dither, size estimate) `[m]`; Quick Export; multi-scale assets (@1x/@2x), per-layer export `[m]`
- Artboards: multiple per document, export artboards to files/PDF `[m]`; slices `[m]`
- Print: page setup, bleed, crop marks, CMYK conversion, contact sheets; LR Print/Book/Slideshow/Web modules `[m]`

## 12. Photoroom / Canva-type production features

- Background remover (cutout, HD, mask download, despill)
- Replace background: solid color (`background.color`, hex or name), image (`background.imageUrl`/file, `background.scaling` fit|fill def fill), AI prompt, static background
- Background blur: `background.blur.mode` gaussian | bokeh; `radius` >0..0.05, def 0.01
- Subject outline: `outline.color`; `outline.width` 0..0.1 def 0.03; `outline.blurRadius` 0..0.025 def 0 (glow)
- Product shadows: `shadow.mode` ai.soft | ai.hard | ai.floating | ai.preset-soft | ai.preset-hard | ai.auto-with-overrides; overrides softness 0..1, intensity 0..1, spread (angle or short/medium/…), direction (angle or behindLeft/behindRight/…), subject pose (angle or upright/…)
- Padding/margins/alignment/output size (section 7)
- Templates (template ID, templating mode, layers), instant backgrounds
- Batch mode, consistent brand guidelines, Visual Agents / Visual QA (product fidelity, AI-image detection), Video API
- Canva adjust sliders: Auto-adjust, brightness, contrast, highlights, shadows, temperature, tint, saturation, clarity, vignette; copy settings to other images; whites/blacks/sharpness/fade/vibrance `[m]`
- Canva `[m]`: filters and filter intensity; effects (Shadows: glow/drop/outline/angle; Duotone; Blur; Auto Focus; Face Retouch); frames, grids (collage), mockups, elements, stickers, charts, QR
- Canva `[m]`: Resize & Magic Switch (one design → many platform sizes, translate), Brand Kit (logos, colors, fonts, templates, voice), Bulk Create, content planner/scheduling, download PNG/JPG/PDF/SVG/MP4/GIF with transparent background, size multiplier, compression
- Collage: grid layouts, spacing, border, corner radius `[m]`
- PXM: templates and mockups

## 13. Standard output sizes (px)

Social numbers come from third-party guides unless marked official; re-check before hard-coding.

| Platform / use | Size |
|---|---|
| Instagram feed portrait | 1080×1350 (4:5); also 1080×1440 (3:4, matches grid) |
| Instagram square / landscape | 1080×1080 / 1080×566 `[m]` |
| Instagram story / reel | 1080×1920 |
| Instagram profile photo | 320×320 `[m]` |
| TikTok video / photo | 1080×1920; profile 200×200 |
| YouTube thumbnail (official) | 3840×2160 recommended, min width 640; Shorts 2160×3840; JPG/PNG; ≤50 MB |
| YouTube thumbnail (legacy common) | 1280×720 |
| YouTube channel banner | 2560×1440 (safe area 1546×423 `[m]`) |
| LinkedIn post / link | 1200×627; square 1200×1200 `[m]` |
| LinkedIn personal banner / company cover | 1584×396 / 1128×191 |
| X post | 1600×900 (also 1200×675) |
| X header / avatar | 1500×500 / 400×400 |
| Facebook feed | 1080×1350 or 1200×630 |
| Facebook page cover | 851×315 (some say 820×312); story 1080×1920 `[m]` |
| Pinterest pin | 1000×1500 `[m]` |
| Open Graph image | 1200×630 `[m]` |
| App Store iPhone 6.9" (official) | 1320×2868, 1290×2796 or 1260×2736 (and landscape) |
| App Store iPhone 6.5" (official) | 1284×2778, 1242×2688 |
| App Store iPad 13" (official) | 2064×2752 or 2048×2732 (and landscape) |
| App Store screenshot count / format | 1-10, PNG/JPEG `[m]` |
| Google Play feature graphic (official) | 1024×500 |
| Google Play phone screenshots (official) | 2-8, each side 320..3840, ≤8 MB |
| Google Play icon | 512×512 `[m]` |

Print (px = inches × DPI; `[m]`): 300 DPI photo standard, 150-200 large format. 4×6 in = 1200×1800; 5×7 = 1500×2100; 8×10 = 2400×3000; A4 = 2480×3508; A3 = 3508×4961; US Letter = 2550×3300; bleed 3 mm / 0.125 in.

---

## Sources
Opened (fetched):
- https://www.w3.org/TR/compositing-1/
- https://www.adobe.com/devnet-apps/photoshop/fileformatashtml/
- https://raw.githubusercontent.com/Agamnentzar/ag-psd/master/src/psd.ts
- https://theiviaxx.github.io/photoshop-docs/Photoshop/ArtLayer.html (and each apply*/adjust* method page)
- https://exiftool.org/TagNames/XMP.html (crs namespace)
- https://en.wikipedia.org/wiki/Blend_modes (raw; formulas mostly not extractable)
- https://docs.photoroom.com/llms.txt, /getting-started/api-reference-openapi.md, /image-editing-api-plus-plan/{ai-shadows, ai-relight, positioning, subject-outline, background-blur, ai-text-removal, preview-ai-upscale}.md
- https://docs.topazlabs.com/topaz-photo/enhancements and its sub-pages (raw-denoise, denoise-raw-and-non-raw, super-focus, remove-object, adjust-lighting, balance-color, preserve-text, upscale-and-resize, recover-faces, wonder, grain, spot-healing, sharpen), /functions/export
- https://support.apple.com/guide/pixelmator-pro/ (welcome, blur, distortion, sharpen, color-adjustment, tile, stylize, halftone, other effects, color adjustments intro, selection intro, intelligent selections, reshape, repair/clone)
- https://developer.apple.com/help/app-store-connect/reference/app-information/screenshot-specifications
- https://support.google.com/youtube/answer/72431
- https://support.google.com/googleplay/android-developer/answer/9866151
- https://www.lightroomqueen.com/whats-new-in-lightroom-2026-11/ and /whats-new-in-lightroom-2026-12/

Search results only (snippets, page not opened):
- https://helpx.adobe.com/photoshop/desktop/create-manage-layers/color-adjustment-fill-layers/adjustment-layers-options.html
- https://blog.adobe.com/en/publish/2026/01/27/new-photoshop-innovations-provide-creative-pros-more-control-realism-precision
- https://helpx.adobe.com/lightroom-classic/desktop/process-and-develop-photos/masking.html
- https://helpx.adobe.com/lightroom-classic/desktop/export-photos/export-files-disk-or-cd.html
- https://helpx.adobe.com/photoshop/desktop/quick-actions/select-subject-in-images.html
- https://www.canva.com/help/image-editor/ (direct fetch 403)
- https://expertphotography.com/photoshop-neural-filters
- https://dribbble.com/resources/guides/social-media-image-sizes , https://www.linearity.io/guide/social-media-image-sizes/
- Affinity: https://en.wikipedia.org/wiki/Affinity_(software) , https://edits101.com/live-filter-layers-in-affinity-photo/ , http://www.dma.ufg.ac.at/assets/26445/Affinity_P_Changelog_3.x_AFFINITY_CANVA.pdf

## Not verified
- Everything marked `[m]`.
- Photoshop: official filter list, official adjustment ranges, official blend-mode page (helpx 403). Scripting ranges can differ from current dialog limits (e.g. Gaussian Blur, Brightness/Contrast). The scripting reference is an old third-party mirror of Adobe's API.
- Formulas for PS-only blend modes and PS Soft Light.
- Lightroom slider ranges and defaults (no official table retrieved).
- Affinity: official help is a script-rendered site; no complete filter/adjustment/macro list.
- Canva: help center refused fetch; effects, Magic Switch, Brand Kit, Bulk Create, collage from memory.
- Pixelmator Pro: Generator, Fill and layer-style pages returned 429; Tile and Stylize lists were truncated at the retrieval limit.
- Topaz Dust & Scratch page came back empty; numeric slider ranges mostly undocumented.
- Social sizes other than YouTube, App Store, Google Play: no official platform page opened.
