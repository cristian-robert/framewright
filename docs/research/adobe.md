# Adobe Premiere, After Effects, Audition: feature inventory

Researched 2026-12-23. Current releases seen: Premiere 27.0 / 27.0.1 (Nov 2026), After Effects 27.0 (Nov 2026), Audition 26.x (26.3 notes June 2026; a user post mentions build 26.5.0.82).

## Read first: how reliable each line is

`helpx.adobe.com` returns HTTP 403 to automated fetching, so **no Adobe Help page was opened**. Every block carries a tag:

- **[D]** read directly from a fetched page (see Sources).
- **[S]** seen only in a web-search summary of a page (mostly Adobe Help). Reasonably good, not read in full, may be garbled.
- **[K]** model background knowledge, **not checked in this research**. Verify names, ranges and defaults before building on them.

A tag on a heading covers every bullet under it unless a bullet has its own. No parameter range or default below is documentation-verified unless tagged [D] or [S].

---

## 1. Project and media management

### Premiere
- [S] Ingest settings: copy / transcode / create proxies on import; Toggle Proxies button; export uses original media.
- [S] Proxies (e.g. ProRes Proxy at half resolution), attach/detach, relink; 26.2 faster relink search across drives [D].
- [S] Multi-camera source sequence: sync by audio waveform or timecode; live angle switching in Program Monitor multi-camera mode.
- [D] Productions (multi-project); 26.3 just-in-time project upgrade.
- [D] Sequence Index panel (26.2): searchable spreadsheet view of the sequence; exportable (release notes [S]).
- [D] Marker search; Content Credentials on export; Adobe Stock panel; Frame.io integration [S]; Firefly Boards import with automatic sequence creation (26.3).
- [S] Media Intelligence search (see AI).
- [D] iXML metadata shown on audio clips (27.0); real-time waveforms while recording; Source Monitor audio waveforms (26.2).
- [K] Bins, search bins, labels, metadata panel, subclips, merged clips, interpret footage (frame rate, PAR, field order, alpha, VR), offline/link media, Project Manager (consolidate/transcode/trim unused), autosave, Team Projects, workspaces, sequence presets and settings (frame size, fps, PAR, sample rate, preview codec), render previews, media cache.
- [D] Cameras/codecs in 26.5: Sony FX5 XAVC/X-OCN with 32-bit float audio, ProRes RAW, ARRICORE; 26.x: Nikon N-RAW [S].

### Colour management (Premiere 27.0) [D]
- Color Management panel: sequence Color Setup (Direct Rec.709 SDR; Wide Gamut tone mapped; Direct HLG), Output colour space Rec.709 / Rec.2100 HLG / PQ; log and raw input transforms.

## 2. Timeline editing and trimming

### Tools [S] (Tools panel page), behaviour [K]
- Selection; Track Select Forward; Track Select Backward [K]; Ripple Edit (trim and close gap); Rolling Edit (move cut, total length fixed); Rate Stretch (change speed by dragging edge); Razor; Slip (change source in/out, position fixed); Slide (move clip, neighbours absorb); Pen (keyframes/masks/shapes); Hand; Zoom [K]; Shape (Rectangle, Ellipse, Polygon [K]); Text (horizontal/vertical [K]); Remix; Generative Extend.

### Operations
- [S] Insert, Overwrite (default), Lift (leaves gap), Extract (closes gap), three-point editing, source patching, track targeting.
- [S] Trim mode (Shift+T); roll/ripple by dragging in Program Monitor; Q / W ripple-trim start/end to playhead; Shift+Q/W extend previous/next edit.
- [S] Paper Edit (26.5): pick sentences in transcript, preview, create sequence [D].
- [D] Transition handles on clips (26.0); Global Audio Mute (26.2); preference to auto-create audio tracks (26.3); interactive audio fades (26.0).
- [K] Four-point edit, ripple delete, close gap, linked selection, group, nest, adjustment layers, snapping, markers (clip/sequence, colours, comment/chapter/segmentation), match frame / reverse match frame, replace with clip (from source / bin / match frame), paste insert, paste attributes, remove attributes, add edit (all tracks), J/K/L shuttle, track lock / sync lock / mute / solo, work area, subsequence, dynamic trimming, Automate to Sequence, Simplify Sequence.

## 3. Speed and time

- [S] Speed/Duration dialog; time interpolation: Frame Sampling (repeat/drop), Frame Blending, Optical Flow (synthesises frames; needs render).
- [D] 27.0 redesigned Speed/Duration dialog: new audio stretch modes, high-quality processing, pitch controls.
- [S] Time Remapping with speed keyframes that split into Bezier ramps.
- [S] Rate Stretch tool.
- [K] Reverse speed, maintain audio pitch, ripple-shift trailing clips, frame hold (add frame hold, insert frame hold segment, export frame).
- [D] After Effects (match names): Timewarp, Pixel Motion Blur, Posterize Time, Echo, Time Difference, Time Displacement, CC Force Motion Blur, CC Wide Time; Time Remap property on layers; layer frame blending = Frame Mix or Pixel Motion.
- [K] AE: time stretch %, freeze frame, time-reverse layer/keyframes.

## 4. Transform, keyframes, interpolation, expressions

### Premiere fixed effects
- [S] Motion: Position, Scale (Uniform Scale toggle), Rotation, Anchor Point, Anti-flicker Filter (higher = softer), Crop Left/Top/Right/Bottom.
- [K] Opacity 0-100 % (default 100) with blend mode; Time Remapping; audio Volume (dB), Channel Volume, Panner.
- [K] Blend modes: Normal, Dissolve, Darken, Multiply, Color Burn, Linear Burn, Darker Color, Lighten, Screen, Color Dodge, Linear Dodge (Add), Lighter Color, Overlay, Soft Light, Hard Light, Vivid Light, Linear Light, Pin Light, Hard Mix, Difference, Exclusion, Subtract, Divide, Hue, Saturation, Color, Luminosity (27).

### Keyframe interpolation
- [S] Premiere: Linear, Bezier, Auto Bezier, Continuous Bezier, Hold, Ease In, Ease Out; temporal vs spatial [K].
- [D] Premiere UXP InterpolationMode enum: LINEAR=0, HOLD=4, BEZIER=5, TIME=6, TIME_TRANSITION_START=7, TIME_TRANSITION_END=8.
- [K] AE: Linear, Bezier, Continuous Bezier, Auto Bezier, Hold; Easy Ease (in/out); spatial and temporal; roving keyframes; Graph Editor (value and speed graphs); ease influence 0.1-100 % plus speed (KeyframeEase object exists [D]).

### After Effects expressions [D] (ae-expressions.docsforadobe.dev; JavaScript)
- Globals: thisComp, thisLayer, thisProperty, thisProject, comp(), footage(), time, value, colorDepth, name, posterizeTime().
- Interpolation: linear, ease, easeIn, easeOut, each `(t, tMin, tMax, v1, v2)` or `(t, v1, v2)`.
- Random: random, gaussRandom, noise, seedRandom(offset, timeless=false).
- Vector/math: add, sub, mul, div, clamp, dot, cross, normalize, length, lookAt, degreesToRadians, radiansToDegrees.
- Colour: hexToRgb, rgbToHsl, hslToRgb.
- Time conversion: timeToFrames, framesToTime, timeToTimecode, timeToNTSCTimecode, timeToFeetAndFrames, timeToCurrentFormat.
- Layer: index, name, parent, hasParent, inPoint, outPoint, startTime, width, height, active, enabled, hasVideo, hasAudio, audioActive, sampleImage(point, radius=[0.5,0.5], postEffect=true, t), sourceRectAtTime(t, includeExtents=false), sourceTime(), source, effect(), mask(), transform properties, marker, timeRemap, audioLevels.
- Space transforms: toComp, fromComp, toWorld, fromWorld, toCompVec, fromCompVec, toWorldVec, fromWorldVec, fromCompToSurface.
- 3D: orientation, rotationX/Y/Z, acceptsLights, acceptsShadows, castsShadows, ambient, diffuse, specular, shininess, metal, lightTransmission.
- Property: value, valueAtTime, velocity(AtTime), speed(AtTime), wiggle(freq, amp, octaves=1, amp_mult=.5, t), temporalWiggle, smooth(width=.2, samples=5, t), loopIn/loopOut(type="cycle", numKeyframes=0), loopInDuration/loopOutDuration, key(index|markerName), nearestKey, nextKey, previousKey, numKeys, propertyGroup, propertyIndex.
- Path: points, inTangents, outTangents, isClosed, createPath, pointOnPath, tangentOnPath, normalOnPath.
- Text: sourceText style read/set (font, fontSize, fillColor, strokeColor, strokeWidth, tracking, leading, kerning, tsume, baselineShift, horizontal/vertical scaling, allCaps, smallCaps, fauxBold/Italic, justification, margins, indents, spaceBefore/After, lineJoin, ligatures, digitSet, direction), setText, replaceText; variable-font API page exists.
- [K] Loop types: cycle, pingpong, offset, continue.
- [K] Expression Controls listed as effects [D, section 14]; expression language also used for Essential Properties.

## 5. Video effects: Premiere

Premiere 26.0 rebuilt the library around 90+ GPU effects/transitions from Film Impact [S]; many classic effects moved to Legacy (suffix "(Legacy)" from 27.0), Obsolete (hidden, still renders) or Removed (no render) [S]. **The full current list could not be retrieved.** Lists below are partial for "modern" and from memory for classic.

### Modern effects confirmed by name [S]/[D]
- Blur & Sharpen: Bokeh Blur, Compound Blur, Directional Blur, Focus Blur, Gaussian Blur, Sharpen, Unsharp Mask, Channel Blur (26.2), Radial Blur (27.0), Zoom Blur (27.0), Reduce Interlace Flicker.
- Lights/glow: Glow, Edge Glow, Wonder Glow, Focus Glow, Echo Glow, Volumetric Rays, Glint, Light Leaks, RGB Split, Lens Flare (updated 26.5).
- Stylize/generate/other: Mosaic (softness, 26.5), Posterize (27.0), Bevel Alpha, Bevel & Emboss (27.0), Long Shadow, Vignette, Gradient (replaces Ramp), Noise (26.2), Magnify (26.3: zoom, shape, border, shadow, edge softness, lens distortion, randomise), Twirl (updated 26.5), Drop Shadow.
- 27.0 announces eight new effects; only Bevel Alpha, Bevel & Emboss, Posterize, Radial Blur, Zoom Blur are named [D].

### Classic effects by category [K] (status notes [S])
- **Adjust**: Extract (input black/white, softness, invert); Levels (RGB and per-channel black in/out, white in/out, gamma); Lighting Effects (up to 5 lights: type, colour, centre, radius, angle, intensity; ambient, gloss, exposure, bump layer); ProcAmp (brightness, contrast, hue, saturation, split screen). Older: Auto Color, Auto Contrast, Auto Levels, Convolution Kernel, Shadow/Highlight.
- **Blur & Sharpen**: Camera Blur, Channel Blur (R/G/B/A blurriness), Compound Blur, Directional Blur (direction, length), Gaussian Blur (blurriness, dimensions, repeat edge pixels), Sharpen (amount), Unsharp Mask (amount, radius, threshold), Reduce Interlace Flicker.
- **Channel**: Arithmetic, Blend, Calculations, Compound Arithmetic, Invert, Set Matte, Solid Composite.
- **Color Correction**: ASC CDL (slope/offset/power per RGB, saturation) [S name]; Brightness & Contrast [S]; Color Balance (HLS); Gamma Correction [S]; Tint (map black to, map white to, amount) [S]; Lumetri Color [S]; Video Limiter; Color Pass, Color Replace, Black & White [S]. Listed as removed/obsolete in places: Color Balance (RGB), Three-Way Color Corrector, Fast Color Corrector, RGB Curves, Luma Curve.
- **Distort**: Corner Pin (4 corners), Lens Distortion (curvature, decentering, prism), Magnify, Mirror (centre, angle), Offset, Spherize (radius, centre), Transform (anchor, position, scale, skew, skew axis, rotation, opacity, shutter angle), Turbulent Displace (type, amount, size, complexity, evolution), Twirl (angle, radius, centre), Warp Stabilizer [S], Wave Warp (type, height, width, direction, speed, phase), Rolling Shutter Repair.
- **Generate**: 4-Color Gradient [S], Cell Pattern, Checkerboard, Circle, Ellipse, Eyedropper Fill, Grid, Lens Flare [S], Lightning [S], Paint Bucket, Ramp [S, legacy], Write-on.
- **Image Control**: Black & White, Color Pass, Color Replace, Gamma Correction.
- **Keying**: Ultra Key [S]; Track Matte Key [S] (alpha/luma, reverse); Color Key, Luma Key (legacy); Alpha Adjust; removed in 26.0: Image Matte Key, Remove Matte [S]; older: Chroma Key, Difference Matte, Non Red Key.
- **Noise & Grain**: Median, Noise, Noise Alpha, Noise HLS (+Auto), Dust & Scratches (several listed removed [S]).
- **Perspective**: Basic 3D [S] (swivel, tilt, distance, specular), Bevel Alpha, Bevel Edges, Drop Shadow (colour, opacity, direction, distance, softness, shadow only).
- **Stylize**: Alpha Glow, Brush Strokes, Color Emboss, Emboss, Find Edges, Mosaic, Posterize, Replicate (legacy [S]), Roughen Edges, Solarize, Strobe Light, Threshold.
- **Time**: Posterize Time [S], Echo (obsolete 26.0 [S]).
- **Transform**: Auto Reframe [S], Crop [S, one table says Legacy], Edge Feather, Horizontal Flip, Vertical Flip.
- **Transition (as effects)**: Block Dissolve, Gradient Wipe, Linear Wipe, Radial Wipe, Venetian Blinds.
- **Utility**: Cineon Converter. **Video**: SDR Conform (obsolete [S]), Simple Text [S], Timecode and Clip Name (removed 26.0 [S]), Metadata & Timecode Burn-in.
- **Immersive Video** [S]: VR Blur, VR Chromatic Aberrations, VR Color Gradients, VR De-Noise, VR Digital Glitch, VR Fractal Noise, VR Glow, VR Plane to Sphere, VR Projection, VR Rotate Sphere, VR Sharpen.

### Ultra Key parameters [S] (groups), sliders [K]
- Output (composite / alpha channel / colour channel), Setting (default/relaxed/aggressive/custom), Key Color.
- Matte Generation: Transparency (0 opaque - 100 transparent [S]), Highlight, Shadow, Tolerance, Pedestal (alpha noise).
- Matte Cleanup: Choke, Soften, Contrast, Mid Point.
- Spill Suppression: Desaturate, Range, Spill, Luma. Color Correction: Saturation, Hue, Luminance.

### Warp Stabilizer [S] partial, rest [K]
- Result: Smooth Motion (Smoothness %, higher = smoother; 50 default [K]) or No Motion. Method: Position; Position-Scale-Rotation; Perspective; Subspace Warp (default [S]). Framing: stabilize only / crop / crop+auto-scale / synthesize edges. Rolling shutter ripple, detailed analysis.

## 6. Video transitions: Premiere

### Modern transitions [S] (Adobe "Video transitions" page, 46 names)
- **Animation (8)**: Block Motion, Flip Motion, Fold Motion, Pop Motion, Pull Motion, Spin Motion, Spring Motion, Travel Motion.
- **Dissolve (11)**: Additive Dissolve, Blur Dissolve, Burn Alpha, Cross Dissolve (default), Dip to Black, Dip to Color, Dip to White, Film Dissolve, Luma Fade, Morph Cut, Mosaic.
- **Grunge & Distort (10)**: Chaos, Earthquake, Flicker, Glass, Glitch, Grunge, Kaleidoscope, Liquid Distortion, TV Power, VHS Damage.
- **Slide (8)**: 3D Roll, Film Roll, Push, Roll, Slide, Split, Stretch, Whip.
- **Wipe (9)**: Clock, Linear, Neon, Panel, Plateau, Radial, Soft, Star, Stretch Wipe.
- Also named elsewhere: Shape Dissolve (26.3 [D]; shape, motion, feather, timing), 3D Spinback (26.2 [D]), Cross Zoom (under a lights/blur group), Zoom Blur. Category names differ between Adobe pages ("Lights & Blurs", "Transformers", "Smart Tools" also appear).

### Classic / legacy [K] (16 moved to Legacy in 26.0; Cube Spin, Flip Over, Gradient Wipe removed [S])
- 3D Motion: Cube Spin, Flip Over. Dissolve: Non-Additive Dissolve. Iris: Box, Cross, Diamond, Round. Page Peel: Page Peel, Page Turn. Slide: Band Slide, Center Split. Zoom: Cross Zoom. Wipe: Band Wipe, Barn Doors, Checker Wipe, CheckerBoard, Clock Wipe, Gradient Wipe, Inset, Paint Splatter, Pinwheel, Random Blocks, Random Wipe, Spiral Boxes, Venetian Blinds, Wedge Wipe, Wipe, Zig-Zag Blocks.

### VR transitions [S] (8)
VR Chroma Leaks, VR Gradient Wipe, VR Iris Wipe, VR Light Leaks, VR Light Rays, VR Mobius Zoom, VR Random Blocks, VR Spherical Blur.

### Common controls [K]
Duration, alignment (centre at cut / start / end / custom), start and end %, reverse, border width and colour, anti-aliasing. Default video/audio transition durations set in preferences [S].

## 7. Audio

### Premiere audio transitions [S] (3)
Constant Power (default), Constant Gain (mid-point dip), Exponential Fade.

### Premiere audio effects
Categories [S]: Amplitude and Compression; Delay and Echo; Filter and EQ; Modulation; Noise Reduction/Restoration; Reverb; Special; Stereo Imagery. Names [S] partial, rest [K]:
- Amplitude: Amplify, Channel Mixer, Channel Volume, DeEsser, Dynamics, Dynamics Processing, Hard Limiter, Multiband Compressor, Single-band Compressor, Tube-modeled Compressor.
- Delay: Analog Delay, Delay, Multitap Delay.
- Filter/EQ: Bandpass, Bass, Treble, FFT Filter, Graphic Equalizer (10/20/30 band), Highpass, Lowpass, Low Shelf, High Shelf, Notch Filter, Parametric Equalizer, Simple Notch Filter, Simple Parametric EQ, Scientific Filter.
- Modulation: Chorus/Flanger, Flanger, Phaser.
- Noise: Adaptive Noise Reduction, Automatic Click Remover, DeHummer, DeNoise, DeReverb.
- Reverb: Convolution Reverb, Studio Reverb, Surround Reverb.
- Special: Binauralizer-Ambisonics, Distortion, Fill Left with Right, Fill Right with Left, Guitar Suite, Invert, Loudness Meter, Mastering, Mute, Panner-Ambisonics, Swap Channels, Vocal Enhancer.
- Stereo/pitch: Balance, Stereo Expander, Pitch Shifter.

### Premiere audio workflow
- [S] Essential Sound: Dialogue / Music / SFX / Ambience tags; Loudness auto-match; repair; clarity; Auto Ducking (Sensitivity, Duck Amount dB, Fade, Fade Position).
- [D] 27.0 Auto Ducking keyframes update automatically on edit.
- [S] Audio Track Mixer automation: Off, Read, Write, Latch, Touch. [K] Submixes, sends, track effects, pan, clip mixer, audio gain/normalize (peak), voice-over record, 5.1/adaptive tracks.
- [S] Remix tool: target duration, Segments, Variations (melodic vs harmonic); result within 5 s of target, usually 1 s.

### Audition effects (Waveform and Multitrack)
Category pages confirmed [S]; names [S] where marked, else [K].
- **Amplitude and Compression**: Amplify [S] (per-channel gain, link), Channel Mixer [S], DeEsser [S] (broadband/multiband; threshold, frequency, bandwidth), Dynamics Processing [S] (comp/limit/expand curves), Dynamics [K] (autogate, compressor, expander, limiter), Fade Envelope [S], Gain Envelope [S], Hard Limiter [S] (max amplitude, input boost, look-ahead, release), Multiband Compressor [S] (4 bands), Normalize [S] (waveform only; target peak), Single-band Compressor [S] (threshold, ratio, attack, release, output gain), Speech Volume Leveler [S] (target level, leveling amount), Tube-modeled Compressor [S].
- **Delay and Echo** [K]: Analog Delay, Delay, Echo.
- **Diagnostics** (waveform only) [S]: DeClicker, DeClipper (gain, tolerance, clip size), Delete Silence, Mark Audio.
- **Filter and EQ**: FFT Filter [S], Graphic Equalizer [S] (1, 1/2, 1/3 octave), Notch Filter [S] (up to 6 bands), Parametric Equalizer [S], Scientific Filter [S] (Bessel, Butterworth, Chebyshev, Elliptical).
- **Modulation**: Chorus [S], Flanger [S], Chorus/Flanger [K], Phaser [S] (filters, intensity, depth, feedback).
- **Noise Reduction/Restoration**: Noise Reduction (noise print, offline) [S], Adaptive Noise Reduction [S], Automatic Click Remover [S], Click/Pop Eliminator [S], DeNoise [S] (0-100 %), DeReverb [K], Hiss Reduction [S], DeHummer [K], Sound Remover [S] (learned sound model), Automatic Phase Correction [K].
- **Reverb**: Convolution [S], Full [K], Studio [K], Surround [S], Reverb [K].
- **Special**: Distortion [S], Doppler Shifter [S], Guitar Suite [S], Loudness Radar Meter [S], Mastering [K], Loudness Maximizer [S], Vocal Enhancer [S] (male/female/music).
- **Stereo Imagery** [S]: Center Channel Extractor, Stereo Expander, Graphic Phase Shifter.
- **Time and Pitch** [S]: Automatic Pitch Correction, Manual Pitch Correction, Pitch Bender, Pitch Shifter, Stretch and Pitch.
- **Generate** [K]: Tones, Noise, Speech, Silence. Also [K]: Invert, Reverse, Match Loudness, VST/AU hosting.

### Audition editor features
- [S] Waveform, multitrack and Spectral Frequency Display editing; clip stretching; session/clip markers; split channels to clips; Essential Sound panel.
- [K] Spectral selection tools (marquee, lasso, brush, spot healing), capture noise print, batch processing, Favorites/macros, buses/sends, track automation, video preview, amplitude/frequency/phase analysis (analysis page exists [S]).
- [D] 26.3: Windows ARM native; CD authoring removed.

## 8. Colour

### Premiere 27.0 Color Mode [D] (replaces the Lumetri Color panel)
- Parts: Color tab, Color Monitor (sequence/clip playback, solo, comparison split), Color Controls, Clip Grid, groups.
- Levels of application: clip, group, sequence. Operations act like layers/nodes: **Adjust**, **Style**, **LUT**.
- Adjust: Color & Contrast (Contrast + pivot, Exposure + black point, Temperature, Balance, Saturation; two-axis controls); Zones (Exposure, Temperature, Balance, Saturation on detected bright/dark areas); Color Shift (sampled colour patches; Sat/Hue/Lum shift); Detail (Texture, Sharpness); Auto Color (sets exposure, temperature, tint from current frame; Auto Exposure / Auto WB separately).
- Style modules: Color & Contrast, Color Shift, Contrast Kit, Detail, Film Color, Flare, Midtones, Variable Vibrance, Vignette. Preset groups: Atmospheric, Cinematic, Monochrome, Style Elements, Style Templates.
- HUD scopes (waveform, vectorscope); copy/paste operations; masking supported; HSL Masking (isolate by hue/sat/lum, combinable).
- No numeric ranges found.

### Lumetri Color effect (still available, edited in Properties [D]) - parameters [K]
- Basic Correction: input LUT; White Balance (WB selector, Temperature, Tint, about -100..100); Exposure (-5..5 stops); Contrast, Highlights, Shadows, Whites, Blacks (-100..100, default 0); Saturation (0-200, default 100); Auto; Reset.
- Creative: Look/LUT, Intensity (0-200, 100), Faded Film (0-100), Sharpen (-100..100), Vibrance, Saturation (0-200), Shadow Tint and Highlight Tint wheels, Tint Balance.
- Curves: RGB curves (master, R, G, B); Hue vs Sat, Hue vs Hue, Hue vs Luma, Luma vs Sat, Sat vs Sat.
- Color Wheels & Match: Shadows/Midtones/Highlights wheels with luma sliders; Color Match (reference, face detection).
- HSL Secondary: eyedropper key, H/S/L ranges, show mask (colour/gray, colour/black, white/black), Denoise, Blur; correction wheel(s), Temperature, Tint, Contrast, Sharpen, Saturation.
- Vignette: Amount (about -5..5), Midpoint (0-100, 50), Roundness (-100..100), Feather (0-100, 50).
- Section names Basic, Creative, Curves, Wheels, HSL, Vignette confirmed [S].
- Lumetri Scopes [S]: waveform, vectorscope, parade, histogram [K].
- [D] Clip Match and Edit-mode comparison view removed in 27.0 (third-party guide).

## 9. Masking and tracking (Premiere)
- [D] Object Mask: one click selects and tracks a subject, on-device; Sharp / Smooth edge modes (26.2), Sharpness slider (26.5), Restore Mask Data (26.3), 27.0 tracking/quality/file-size improvements. Masks stored in a companion folder.
- [D] Shape masks (Ellipse, Rectangle, Pen Bezier), redesigned 26.0: rounded corners, constrained lines, bidirectional tracking.
- [S] Feather, expansion, opacity, invert; keyframed mask path; track forward/backward; masks attach to any effect or opacity; 27.0 "Unassigned Masks" and mask cards.
- [D] HSL Masking (27.0).

## 10. Text, graphics, titles, captions

- [S] Properties panel edits titles, captions, audio, video, graphics (Essential Graphics panel removed in 25.0); Graphics Templates panel.
- [S] MOGRT: zip package of an AE comp with exposed controls (checkbox, colour, slider, source text, 2D point, scale, angle, CSV/TSV data).
- [K] Text layers: font, style, size, tracking, kerning, leading, baseline shift, tsume, caps, faux styles, fill, stroke(s), background, shadow(s), text mask, alignment/transform; shape layers; clip-art/images; linked text styles; responsive design (pin to parent/edges); responsive time (protected intro/outro); roll/crawl; upgrade caption to graphic; export as MOGRT; Adobe Fonts.
- Captions: [S] speech-to-text transcript (language packs), create captions from transcript, edit, caption track styles, import SRT, export SRT or burn in; [D] single-word animated captions (26.3); [S] export caption tracks and transcripts. [K] Formats: SRT, STL, SCC, MCC, XML/TTML, EBU, embedded CEA-608/708; max chars, lines, min duration, gap.

## 11. AI features

| Feature | What it concretely does | Where it runs / limits | Tag |
|---|---|---|---|
| Object Mask (Pr 26.0) | Click object, get tracked mask | On-device | D |
| Object Matte (AE 26.2) | Click or marquee subject, matte tracked through shot | - | D |
| Generative Extend | Generates extra video frames or ambient audio at one end of a clip; 27.0 can fill missing transition handles | Cloud/Firefly, credits. Video +2 s, audio +10 s; min source 2 s video / 3 s audio; no new speech, no music; mono/stereo; 26.5: 360p-4K, any aspect, interlaced | D/S |
| Generative Remove (beta, 27.0) | Masks, tracks and fills in an unwanted object | Cloud; <=10 s, 480p-1080p, <=30 fps, no HDR/10-bit, 40 credits/s | S |
| Generative Media Tool (26.5/27.0) | Text prompt to video, image, SFX, soundscape (reads the video), music, placed in the timeline; Firefly + partner models (Google, Kling, Runway, Luma) | Cloud, credits | D |
| AI Assistant (beta, Pr and AE 27.0) | Plain-language agent: rename/organise, apply effects across clips, colour adjust; AE: write/fix expressions, organise project, generate media | Mixed local/cloud | D/S |
| Media Intelligence search | Find shots by visual content (objects, location, camera angle), transcript words, metadata; audio search and Find Similar (25.6) | Local models; visual search English only | S/D |
| Speech to Text + Text-Based Editing | Transcribe; delete/move text to edit timeline; bulk delete filler words and pauses (length threshold); bulk bleep or mute (25.6) | Transcript features | S/D |
| Paper Edit (26.5) | Select transcript sentences, build a rough cut | - | D |
| Caption translation | Translate caption track into other languages (27 cited) | Cloud (Google/Microsoft translation) | S |
| Enhance Speech | Cleans noisy dialogue; mix amount | V1 local; V2 cloud, 2 credits/min | S |
| Enhance Audio (27.0) | Split recording into dialogue, music, ambience, SFX for separate mixing | Separation on-device | D/S |
| Separate Crosstalk (27.0) | Split overlapping speakers into stems | Firefly audio | D |
| Separate Sound Source | Clean dialogue, split elements | - | D (third party) |
| Auto Reframe | Tracks subject and keyframes position to fit 9:16, 1:1 etc. (effect or whole sequence) | Local | S |
| Scene Edit Detection | Finds cuts in a flattened file, adds cuts/markers/subclips | Local, GPU | S |
| Morph Cut | Synthesises frames to hide a jump cut in talking head | Local | K |
| Remix | Re-arranges music to a target duration | See section 7 | S |
| Auto Color / Color Match | Auto exposure/WB; match shot to reference | Local | D/K |
| Auto Ducking | Keyframes music under speech | Local | S/D |
| Content-Aware Fill (AE) | Removes masked object, synthesises fill | Local | S |
| Roto Brush 3 (AE) | Paint strokes to segment subject, propagates | Local | S/K |

## 12. After Effects: layers, mattes, blending, styles

### Layer types
[K] Footage, solid, text, shape, camera, light, null, adjustment, precomp, guide, content-aware fill output, audio. [D] 3D model layer, parametric mesh layer (cube, sphere, cylinder, cone, torus, plane [S]).
### Layer switches / properties [D]
adjustmentLayer, threeDLayer, threeDPerChar, motionBlur, frameBlending (Frame Mix / Pixel Motion), collapseTransformation, preserveTransparency, guideLayer, environmentLayer, timeRemap, quality (Best/Draft/Wireframe), sampling (Bilinear/Bicubic). Transform: Anchor Point, Position (separable X/Y/Z), Scale, Orientation, X/Y/Z Rotation, Opacity. Also Masks, Effects, Markers, Motion Trackers, Audio Levels, Essential Properties.
### Blending modes [D] (38)
Normal, Dissolve, Dancing Dissolve; Darken, Multiply, Color Burn, Classic Color Burn, Linear Burn, Darker Color; Add, Lighten, Screen, Color Dodge, Classic Color Dodge, Linear Dodge, Lighter Color; Overlay, Soft Light, Hard Light, Linear Light, Vivid Light, Pin Light, Hard Mix; Difference, Classic Difference, Exclusion, Subtract, Divide; Hue, Saturation, Color, Luminosity; Stencil Alpha, Stencil Luma, Silhouette Alpha, Silhouette Luma; Alpha Add, Luminescent Premul.
### Track mattes [D]
Alpha, Alpha Inverted, Luma, Luma Inverted, none; any layer can be the matte (setTrackMatte).
### Masks [K]
Bezier paths; mode Add/Subtract/Intersect/Lighten/Darken/Difference/None; feather (incl. variable width), opacity, expansion, inverted, motion blur, RotoBezier.
### Layer styles [D]
- Blending Options: global light angle/altitude, fill opacity, R/G/B channel blend, blend interior styles as group, blend ranges from source.
- Drop Shadow (mode, colour, opacity, global light, angle, distance, spread, size, noise, knockout); Inner Shadow (+choke); Outer Glow (opacity, noise, colour/gradient, smoothness, technique, spread, size, range, jitter); Inner Glow (+source, choke); Bevel and Emboss (style, technique, depth, direction, size, soften, angle, altitude, highlight and shadow mode/colour/opacity); Satin (angle, distance, size, invert); Color Overlay; Gradient Overlay (colours, smoothness, angle, style, reverse, align, scale, offset); Pattern Overlay (scale, offset, link); Stroke (colour, size, opacity, position).

## 13. After Effects: text, shapes, 3D, motion, roto

### Text animators [D]
- Properties: Anchor Point, Position, Scale, Skew, Skew Axis, X/Y/Z Rotation, Opacity, Fill Opacity, Stroke Opacity, Fill Color/Hue/Saturation/Brightness, Stroke Color/Hue/Saturation/Brightness, Stroke Width, Line Anchor, Line Spacing, Tracking Type/Amount, Character Value, Character Offset, Blur.
- Range Selector: Start, End, Offset (% or index), Units, Mode, Amount, Smoothness, Ease High, Ease Low, Random Seed. [K] also Based On, Shape, Randomize Order; Wiggly and Expression selectors.
- Path Options: Path, Reverse, Perpendicular, Force Alignment, First/Last Margin. More options: grouping alignment, variable font spacing.
- Per-character 3D; 3D text front/bevel/side/back materials (colour, ambient, diffuse, specular, metal, reflection, gloss, fresnel, transparency, IOR), bevel depth, extrusion depth. Variable font axes (26.0 [S]). Illustrator text import as editable (27.0 [D]).
### Animation presets [S]
- Groups: Backgrounds, Behaviors, Shapes, Text, Transitions (Dissolves, Movement, Wipes), Image (Creative, Special Effects, Utilities), Sound Effects, Synthetics, Legacy, Adobe Express.
- Text subfolders [K; a third-party gallery matches]: 3D Text, Animate In, Animate Out, Blurs, Curves and Spins, Expressions, Fill and Stroke, Graphical, Lights and Optical, Mechanical, Miscellaneous, Multi-Line, Organic, Paths, Rotation, Scale, Tracking. Individual preset names not collected.
### Shape layers [D]
- Contents: Group (transform: anchor, position, scale, skew, skew axis, rotation, opacity).
- Primitives: Rectangle (size, position, roundness), Ellipse, Polystar (type, points, position, rotation, inner/outer radius and roundness), Path.
- Paint: Fill (colour, opacity, fill rule, blend, composite), Stroke (width, cap, join, miter; dashes/gaps x3 + offset; taper: start/end width, length, ease; wave: amount, units, phase, wavelength), Gradient Fill, Gradient Stroke.
- **Operators**: Merge Paths, Offset Paths, Pucker & Bloat, Repeater, Round Corners, Trim Paths, Twist, Wiggle Paths, Wiggle Transform, Zig Zag.
### 3D, camera, lights
- Camera [D]: zoom, depth of field, focus distance, aperture, blur level; iris shape, rotation, roundness, aspect, diffraction fringe, highlight gain/threshold/saturation.
- Lights [D]: Parallel, Spot, Point, Ambient, Environment (any 2D layer as source, 25.2+). Intensity, colour, cone angle/feather, falloff (type, radius, distance), shadows (darkness, diffusion).
- Materials [D]: light transmission, ambient, diffuse, specular, shininess, metal, reflection, transparency, IOR; PBR base colour, opacity, roughness, metallic, emission; texture offset/rotation/scale/projection; displacement (subdivision, intensity; 26.2); extrusion, bevel, curvature, segments.
- [D] Substance materials (26.0; also on text/shapes 27.0), layers as material sources (27.0, Advanced 3D renderer). [K] Renderers: Classic 3D, Advanced 3D, Cinema 4D. Cineware.
### Puppet [S]
Pins: Position, Deform, Overlap, Starch, Bend, Advanced. Advanced engine default (15.1+), Density control. [K] record puppet motion (sketch), mesh expansion.
### Motion blur
[D] comp: motionBlur switch, shutterAngle, shutterPhase, motionBlurSamplesPerFrame, adaptiveSampleLimit; per-layer switch. [K] angle 0-720 (default 180), phase -360..360 (default -90).
### Tracking and stabilising
[K] Point tracker (1/2/4 points; position, rotation, scale, corner pin), Stabilize Motion, Track Mask (position to perspective; face tracking), 3D Camera Tracker (solve, create camera/null/text/solid), Warp Stabilizer VFX [D name], Mocha AE planar tracking.
### Roto Brush and Refine Edge
[S] Foreground/background strokes, Refine Edge tool with brush, freeze. [K] Versions 2.0/3.0, quality Standard/Best, feather, contrast, shift edge, reduce chatter, motion blur, decontaminate colours.
### Content-Aware Fill [S]
Fill Method: Object, Surface, Edge Blend [K]; Alpha Expansion; Range (work area / entire); Lighting Correction (some methods); output depth and location. [K] reference frame.

## 14. After Effects effects

[D] docsforadobe first-party match-name list (page dated 2024-09-30), display names, by category:
- **3D Channel (7)**: 3D Channel Extract, Depth Matte, Depth of Field, EXtractoR, Fog 3D, ID Matte, IDentifier.
- **Audio (10)**: Backwards, Bass & Treble, Delay, Flange & Chorus, High-Low Pass, Modulator, Parametric EQ, Reverb, Stereo Mixer, Tone. Newer [S]/[D]: Gate, Compressor, Distortion (26.x), De-esser (27.0).
- **Blur & Sharpen (16)**: Bilateral Blur, Camera Lens Blur, Camera-Shake Deblur, CC Cross Blur, CC Radial Blur, CC Radial Fast Blur, CC Vector Blur, Channel Blur, Compound Blur, Directional Blur, Fast Box Blur, Gaussian Blur, Radial Blur, Sharpen, Smart Blur, Unsharp Mask.
- **Channel (13)**: Arithmetic, Blend, Calculations, CC Composite, Channel Combiner, Compound Arithmetic, Invert, Minimax, Remove Color Matting, Set Channels, Set Matte, Shift Channels, Solid Composite.
- **Cinema 4D (1)**: CINEWARE.
- **Color Correction (34)**: Auto Color, Auto Contrast, Auto Levels, Black & White, Brightness & Contrast, Broadcast Colors, CC Color Neutralizer, CC Color Offset, CC Kernel, CC Toner, Change Color, Change to Color, Channel Mixer, Color Balance, Color Balance (HLS), Color Link, Color Stabilizer, Colorama, Curves, Equalize, Exposure, Gamma/Pedestal/Gain, Hue/Saturation, Leave Color, Levels, Levels (Individual Controls), Lumetri Color, Photo Filter, PS Arbitrary Map, Selective Color, Shadow/Highlight, Tint, Tritone, Vibrance (plus SA Color Finesse 3 listed under Synthetic Aperture).
- **Distort (37)**: Bezier Warp, Bulge, CC Bend It, CC Bender, CC Blobbylize, CC Flo Motion, CC Griddler, CC Lens, CC Page Turn, CC Power Pin, CC Ripple Pulse, CC Slant, CC Smear, CC Split, CC Split 2, CC Tiler, Corner Pin, Detail-preserving Upscale, Displacement Map, Liquify, Magnify, Mesh Warp, Mirror, Offset, Optics Compensation, Polar Coordinates, Reshape, Ripple, Rolling Shutter Repair, Smear, Spherize, Transform, Turbulent Displace, Twirl, Warp, Warp Stabilizer VFX, Wave Warp.
- **Expression Controls (8)**: 3D Point, Angle, Checkbox, Color, Dropdown, Layer, Point, Slider.
- **Generate (26)**: 4-Color Gradient, Advanced Lightning, Audio Spectrum, Audio Waveform, Beam, CC Glue Gun, CC Light Burst 2.5, CC Light Rays, CC Light Sweep, CC Threads, Cell Pattern, Checkerboard, Circle, Ellipse, Eyedropper Fill, Fill, Fractal, Gradient Ramp, Grid, Lens Flare, Paint Bucket, Radio Waves, Scribble, Stroke, Vegas, Write-on.
- **Keying (10)**: Advanced Spill Suppressor, CC Simple Wire Removal, Color Difference Key, Color Range, Difference Matte, Extract, Inner/Outer Key, Key Cleaner, Keylight (1.2), Linear Color Key.
- **Matte (5)**: Matte Choker, mocha shape, Refine Hard Matte, Refine Soft Matte, Simple Choker.
- **Noise & Grain (11)**: Add Grain, Dust & Scratches, Fractal Noise, Match Grain, Median, Noise, Noise Alpha, Noise HLS, Noise HLS Auto, Remove Grain, Turbulent Noise.
- **Perspective (10)**: 3D Camera Tracker, 3D Glasses, Bevel Alpha, Bevel Edges, CC Cylinder, CC Environment, CC Sphere, CC Spotlight, Drop Shadow, Radial Shadow.
- **Simulation / particles (18)**: Card Dance, Caustics, CC Ball Action, CC Bubbles, CC Drizzle, CC Hair, CC Mr. Mercury, CC Particle Systems II, CC Particle World, CC Pixel Polly, CC Rainfall, CC Scatterize, CC Snowfall, CC Star Burst, Foam, Particle Playground, Shatter, Wave World.
- **Stylize (25)**: Brush Strokes, Cartoon, CC Block Load, CC Burn Film, CC Glass, CC HexTile, CC Kaleida, CC Mr. Smoothie, CC Plastic, CC RepeTile, CC Threshold, CC Threshold RGB, CC Vignette, Color Emboss, Emboss, Find Edges, Glow, Mosaic, Motion Tile, Posterize, Roughen Edges, Scatter, Strobe Light, Texturize, Threshold.
- **Text (2)**: Numbers, Timecode.
- **Time (8)**: see section 3.
- **Transition (17)**: Block Dissolve, Card Wipe, CC Glass Wipe, CC Grid Wipe, CC Image Wipe, CC Jaws, CC Light Wipe, CC Line Sweep, CC Radial ScaleWipe, CC Scale Wipe, CC Twister, CC WarpoMatic, Gradient Wipe, Iris Wipe, Linear Wipe, Radial Wipe, Venetian Blinds.
- **Utility (7)**: Apply Color LUT, CC Overbrights, Cineon Converter, Color Profile Converter, Grow Bounds, HDR Compander, HDR Highlight Compression.
- **Obsolete**: Basic 3D, Basic Text, Color Key, Fast Blur, Gaussian Blur (Legacy), Lightning, Luma Key, Path Text, Reduce Interlace Flicker, Spill Suppressor. Internal/hidden: Paint, Roto Brush & Refine Edge, Puppet, Refine Matte.
- **Newer than that list**: Contour Paint (27.0 [D]; smear/posterize along contours), Unmult (26.0 [S]), Curl Noise (beta, 2026 [D]).
- Other 26.x/27.0 [D]: SVG import as editable shapes, Quick Apply command search, proportional scrubbing, parametric meshes, PNG compression slider, Quick Set Anchor, auto-save recovery.

## 15. Export and interchange

### Premiere / Media Encoder
- [S] Direct from Premiere: AAF, BMP (Win), DPX, EDL, JPEG, OMF, PNG, ProRes, TGA, TIFF, Final Cut Pro XML.
- [S] Via Media Encoder: H.264, HEVC, MPEG-2, MPEG-4, MXF OP1a (AVC-Intra, DVCPRO HD, IMX, XDCAM HD, DNxHR/DNxHD, ProRes), QuickTime, GIF / animated GIF, image sequences.
- [K] Also AAC, AIFF, MP3, WAV, AVI, DCP (Wraptor), AS-10, AS-11, JPEG 2000, P2.
- [S] H.264 presets: Match Source Adaptive High / Medium / Low bitrate; Match Source (Rewrap) for DNx and ProRes; social presets [K]; VBR 1/2 pass, CBR, target/max bitrate, profile, level, hardware encoding; Maximum Render Quality, Use Previews, Use Proxies, loudness normalisation, LUT/timecode/image/name overlays, captions (sidecar or burn-in), Content Credentials, publish to destinations [K].
- [D] 26.5 Match Source includes audio channels and sample rate with auto downmix.

### After Effects
- [S] Render Queue output modules: H.264 (3 bitrate presets), QuickTime, DPX/Cineon, TIFF, PNG sequence, PSD sequence; embedded Media Encoder. [K] AVI, OpenEXR, JPEG sequence, AIFF, MP3, WAV, ProRes; RGB/RGB+Alpha, 8/16/32 bpc, straight/premultiplied; multi-frame rendering; `aerender` CLI.

### Interchange
- [S] Import: FCP 7 XML, EDL (CMX 3600), AAF; **not** FCPXML (third-party claim). Export: FCP 7 XML, CMX 3600 EDL, AAF, OMF (audio), OpenTimelineIO via UXP `exportAsOpenTimelineIO` (26.2+). One third-party tool claims 26.x has no EDL exporter (conflict).
- [S] Few effects survive XML; merged clips unsupported in AAF.
- [K] MOGRT, Dynamic Link (Pr <-> AE/Audition), .prproj (gzipped XML), .aep / .aepx, .sesx (Audition XML), OMF into Audition, Lottie via third party. [D] AE imports SVG, Illustrator text; Premiere AAFExportAudioFormat = AIFF or WAV.

## 16. Scripting and automation

- [D] Premiere UXP API (JavaScript), developer.adobe.com/premiere/uxp; Adobe sample repo AdobeDocs/uxp-premiere-pro-samples; effects applied by match name (e.g. `AE.ADBE Gaussian Blur 2`, `AE.ADBE Geometry2`, `AE.ADBE Lumetri` family, `PR.ADBE Levels`, `PR.ADBE Gamma Correction`, `AE.Impact_Blur_FX`; names from a third-party converter repo). Events include import/export/Generative Extend completion; export queue to AME or immediate.
- [D] ExtendScript (ppro-scripting.docsforadobe.dev), older API. [K] CEP panels, C++ SDK for effects/importers/exporters.
- [D] After Effects ExtendScript object model: Project, Comp, Footage, Layer types, Property, RenderQueue, OutputModule, TextDocument, keyframes, markers, Essential Graphics / MOGRT export. [K] `.jsx` headless via `afterfx -r`, `aerender`; C++ plug-in SDK.
- [K] Audition: ExtendScript support is limited; Favorites and batch processing are the main automation.
- [D] Adobe previewed local MCP integrations for Premiere, AE, Photoshop, Illustrator, early 2027 (third-party report of Adobe's announcement).

## Most-used features (judgement, not data)

No survey or usage statistic was found. This ranking is model judgement; the only supporting facts are that Motion is applied to every clip by default, and Cross Dissolve and Constant Power are the default transitions [S].

1. Cut/trim: Selection, Razor, Ripple delete, Q/W ripple trim. 2. Insert/overwrite, three-point editing. 3. Motion (position, scale, crop) and Opacity. 4. Keyframes with easing. 5. Cross Dissolve / Dip to Black. 6. Audio gain, levels, fades, Constant Power. 7. Colour correction (Lumetri, now Color Mode) and LUTs. 8. Text titles and MOGRTs. 9. Captions from transcript. 10. Speed change and time remapping. 11. Adjustment layers and nesting. 12. Masks with tracking. 13. Multi-camera editing. 14. Dialogue cleanup and ducking (Essential Sound, Enhance Speech). 15. Export with H.264 presets.

## Sources (pages actually opened)

- https://ae-scripting.docsforadobe.dev/matchnames/effects/firstparty/
- https://ae-scripting.docsforadobe.dev/matchnames/layer/shapelayer/
- https://ae-scripting.docsforadobe.dev/matchnames/layer/textlayer/
- https://ae-scripting.docsforadobe.dev/matchnames/layer/layerstyles/
- https://ae-scripting.docsforadobe.dev/matchnames/layer/3dlayer/
- https://ae-scripting.docsforadobe.dev/matchnames/layer/cameralayer/
- https://ae-scripting.docsforadobe.dev/matchnames/layer/lightlayer/
- https://ae-scripting.docsforadobe.dev/matchnames/layer/avlayer/
- https://ae-scripting.docsforadobe.dev/layer/avlayer/
- https://ae-scripting.docsforadobe.dev/layer/lightlayer/
- https://ae-scripting.docsforadobe.dev/item/compitem/
- https://ae-expressions.docsforadobe.dev/ (general/*, layer/*, objects/property, objects/key, objects/path-property, text/* pages)
- https://ppro-scripting.docsforadobe.dev/
- https://developer.adobe.com/premiere/uxp/
- https://github.com/mirage-hq/Tesseract-Converter (crates/premiere_file/src/schema/effects.rs)
- https://github.com/Pouf/py-premiere (scripts/uxp/exports/constants.json)
- https://github.com/AdobeDocs/uxp-premiere-pro-samples (sample-panels/premiere-api/src/effects.ts)
- https://community.adobe.com/announcements-727/welcome-to-adobe-premiere-27-0-1655028
- https://community.adobe.com/announcements-727/new-in-adobe-premiere-27-0-meet-color-mode-1655034
- https://community.adobe.com/announcements-727/what-s-new-in-adobe-premiere-26-5-september-2026-1641187
- https://community.adobe.com/announcements-727/what-s-new-in-adobe-premiere-26-3-june-2026-1628369
- https://community.adobe.com/announcements-727/welcome-to-premiere-26-2-1557825
- https://community.adobe.com/announcements-527/after-effects-27-0-is-here-ai-assistant-3d-materials-and-what-to-try-first-1653289
- https://community.adobe.com/announcements-542/what-s-new-in-adobe-audition-26-3-june-2026-1628529
- https://www.typoanim.com/blog/how-to-use-color-mode-in-premiere-pro-2027
- https://creativehut.org/library/premiere-pro-color-mode/
- https://premiereproclub.com/premiere-pro-2026-updates/
- https://cutpromedia.com/adobe-max-2026-premiere-video-announcements/
- https://nofilmschool.com/adobe-max-2026-updates
- https://nofilmschool.com/adobe-premiere-update-27-0
- https://www.newsshooter.com/2026/01/20/whats-new-in-adobe-premiere-pro-26-0/
- https://www.provideocoalition.com/after-effect-26-2-april-2026-release/
- https://www.cgchannel.com/2026/04/adobe-releases-after-effects-26-2/
- https://www.cgchannel.com/2026/11/adobe-releases-after-effects-27-0/

Refused (403): every helpx.adobe.com URL tried, awn.com. Adobe Help content marked [S] came from search summaries, mainly of pages under helpx.adobe.com/premiere/desktop/, /after-effects/, /audition/desktop/effects-reference/.

## Not verified

- Full current Premiere effect list (26.x/27.0 modern set), including 3 of the 8 new 27.0 effects, and each effect's Legacy/Removed status. Adobe pages conflict (e.g. Bevel Alpha and Posterize appear both as removed/legacy and as new).
- Modern transition category names (Adobe pages disagree).
- Every parameter list, range and default tagged [K], including all Lumetri ranges, Warp Stabilizer defaults, shutter defaults.
- Premiere audio effect list: only part confirmed. Audition: Delay/Reverb/Generate names largely [K]; Audition has no primary page opened beyond the 26.3 note.
- Color Mode numeric ranges.
- AE effects added after Sept 2024 other than those listed; individual animation preset names.
- Export format list for AE and audio/broadcast formats in Premiere.
- Caption translation language count; caption file format list.

To close these: open the helpx pages in a normal browser ("List of effects and transitions", "Audio effects library", Audition "Effects reference", AE "Effect list"), or dump `getMatchNames()` from an installed Premiere/AE.
