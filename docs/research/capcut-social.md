# Social / creator video editors: feature inventory

Gathered 2026-12-23. Facts only, no design decisions.

**How to read the tags**
- No tag: from the vendor's own page or docs (see Sources).
- `[3P]`: third party (community code, blog, news, comparison page).
- `[E]`: estimate from general knowledge, not checked against a source. Treat as a starting value.

## 1. CapCut (desktop, mobile, web; free + Pro)

### 1.1 Editing primitives
- Trim, split, merge, arrange; multi-layer timeline; overlays / picture-in-picture.
- Speed: constant and curve; optional pitch change with speed `[3P]`.
- Video-segment properties `[3P]`: position x/y (unit = half canvas width/height), rotation (deg, clockwise), uniform scale or separate scale x/y, opacity 0..1, brightness / contrast / saturation -1..1, volume (1.0 = original).
- Keyframes `[3P]`: all properties above; text and stickers take keyframes; audio volume keyframes.
- Audio fade in / out; video-with-audio fade `[3P]`.
- Background fill (bottom track only) `[3P]`: colour `#RRGGBBAA`, or blur with 4 levels 0.0625 / 0.375 / 0.75 / 1.0.
- Blend modes (10) `[3P]`: multiply, color dodge, color burn, linear burn, soft light, hard light, screen, overlay, lighten, darken.
- Chroma key `[3P]`: key colour; intensity 0..100 (default 20), shadow 0..100, edge smooth 0..100, spill 0..100.
- Filter intensity 0..100 (default 100) `[3P]`.
- Motion tracking / camera tracking: face, body, hand or custom region; attach text/graphics, censor, stabilise.
- Stabilise, reverse, freeze frame `[E]`; auto reframe.

### 1.2 Masks
- Shapes, English names `[3P]` (9): Split (linear), Filmstrip (mirror), Circle, Rectangle, Stars, Heart, Text, Brush, Pen.
- Parameters `[3P]`: centre x/y, size (fraction of material height), width (rectangle), rotation deg, feather 0..100, invert, round corner 0..100 (rectangle). Heart default aspect 1.115, star 1.05.

### 1.3 Cutout, retouch, relight
- Auto background removal; custom cutout (brush); chroma key.
- Portrait retouch: smooth skin, blemish clean-up, face presets; face and body reshape.
- AI Relight: multiple lights; intensity, colour, radius, direction, position.
- Colour: adjust (brightness, contrast, saturation as above), filters, AI colour correction; video enhancer / upscaler.

### 1.4 Speed curve presets
- Preset names: Montage, Bullet, Jump Cut, Hero (official pages); Flash In, Flash Out `[3P]`; plus custom curve (drag points).
- Point data is **not publicly documented**. Shapes below are `[E]`, x = position in source (0..1), y = speed multiplier:
  - Montage: fast, sharp dip to slow in the middle, fast out. (0,1) (0.25,5) (0.45,0.5) (0.6,0.5) (0.8,5) (1,1)
  - Hero: fast in, long slow centre, fast out. (0,3) (0.3,3) (0.4,0.3) (0.6,0.3) (0.7,3) (1,3)
  - Bullet: very fast, abrupt very slow plateau, very fast. (0,5) (0.35,5) (0.42,0.2) (0.58,0.2) (0.65,5) (1,5)
  - Jump Cut: normal with short fast spike(s) that skip through. (0,1) (0.35,1) (0.5,6) (0.65,1) (1,1)
  - Flash In: starts very fast, eases to 1x. (0,6) (0.3,3) (0.6,1) (1,1)
  - Flash Out: 1x, accelerates hard at the end. (0,1) (0.4,1) (0.7,3) (1,6)
- A community clone stores curves as `speed_points[{x,y}]` and ships its own `hero-time` = (0,2) (0.3,2) (0.4,0.3) (0.6,0.3) (0.7,2) (1,2); its author marks the format unverified `[3P]`.

### 1.5 Effects catalogue

Names come from community dumps of CapCut / JianYing draft metadata `[3P]`. Availability varies by region, platform and version; CapCut publishes no full list. Entry counts in the dumps (most CapCut-dump entries carry Chinese names; only English names are listed here):
- CapCut dump (pyCapCut): audio_scene_effect 213, filter 454, font 348, mask 6, mix_mode 10, speech_to_song 6, text_intro 182, text_loop 81, text_outro 100, tone_effect 11, transition 1137, video_character_effect 254, video_group_animation 108, video_intro 251, video_outro 219, video_scene_effect 1583.
- JianYing dump (pyJianYingDraft, China sibling app): audio_scene_effect 85, filter 1052, font 798, mask 6, mix_mode 10, speech_to_song 6, text_intro 145, text_loop 93, text_outro 97, tone_effect 57, transition 453, video_character_effect 240, video_group_animation 123, video_intro 155, video_outro 124, video_scene_effect 1097.

#### Video (scene) effects, 340 English names
1998; 3D Love; 3D LoveII; 3D Surround; 4K HDR; 70's; 70s; 90s; AD Lens; Alt. B&W; Angel; Astral; B&W Frame; B&W Sketch; B&W VHS; Back to Focus; Backlit Focus; Bad TV; Beat Shots; Betamax; Binoculars; Black Flash; Black Flash 2; Black Noise; Blackout; Blinds; Blinds 2; Blink; Blinking; Blu-ray Scanning; Blue Mosaic; Blur; Blurry Focus; Bouncing Glow; Butterflies; Butterfly; Butterfly Color; Butterfly Dream; By the Fireplace; Camcorder; Camcorder 2; Camcorder 3; Camera Beats; Camera Beats 2; Camera Dance; Camera Focus; Camera Focus 2; Camera Shake; Cartoon Border; CCD; CD; Cherry Blossom; Chromatic; Chromatic Quirk; Chrome Blur; Chrome Disco; Chromo-zoom; Cinema; Circuit; Close Up; Club Mood; Cold Lab; Collision Sparks; Color Diamond; Color Flame; Color Glitch; Color Glitch 2; Color Negative; Color Phosphor; Colorful; Confetti II; Constellation; Curvy Blur; Daily; Daily 2; Daily 4; Dark Night; Defrost; Delay; Develop; Diamond Halo; Diamond Zoom; Disco; Disco Ball 1; Distort; Distorted; Dizzy; Doll; Dolly Back; Dot Silkscreen; Dreamy Halo; Dripping Blood; Dual Screens; DVD; Edge Glow; Edgy; Electro Border; Electro Heart; Energy; Ethereal; Explosion; Fade In; Fade Out; Feathers; Film 2; Film Frame; Film Frame 2; Fire; Fire Edges; Firefly; Fireworks 2; Fisheye; Fisheye 2; Fisheye 4; Fisheye Shine; Fisheye Spark; Flame Frame; Flames; Flames 2; Flash; Flash Light; Flashing Frame; Flicker; Flickery Shots; Flipped; Floating Hearts; Focus Shake; Folds; Folds 2; Folds 4; Folds 5; Four Screens; Frame 1; Free Focus; Frosted Quality; Fuzzy; Gentle Ripples; Ghosting; Girl's Secrets; Glamor Shots; Gleam; Glitch; Glitch Intro; Glowburst; Gold Dust; Gold Sequins; Gold Sparkles; Grain; Graphic 3; Halo; Halo 2; Hazy; HDR; Heart Disco; Heart Kisses; Heart Magnifier; Heartbeat; Horizontal Close; Horizontal Open; Infrared Lights; Insta; Invisible Person; Iridescent; Jackpot Spin; Jitter; Jittered Ripples; Jittered Ripples 2; Jittered Ripples 3; JVC; kirakira; Landscape Close; Leak 1; Leak 2; Level Glitch; Level Glitch 2; Light leak; Lightflow Scan; Lightning; Lightning Crack; Lightning Twist; Low Exposure; Luminance; Magic; Magnifying Glass; Meteor; Milky Way 2; Mini Stars; Mini stars II; Mini Zoom; Mirror; Mist; Mosaic; Motion Blur; Move Track; Negative Strobe; Neon; Neon Flash; Neon Outline; Neon Swing; New Year; Night Snow; Nine Screens; Noise; Noise 1; Noise 2; OH; Oh My God; Old; Old Footage; Old TV 2; Orange Negative; Painting; Paper Tear; Passion; Photo Frame; Pink Hearts; Pixel Blur; Pixel Glitch; Pixel Scan; Player 3; Polychromatic; Pool Reflection; Portrait Open; Pulse; Pulse Line; Purple Mist; Question Marks; Quick Math; Radiating Love; Rain; Rainbow Haze; Rainbow Neon; Rainbow Sparkle; Rainbow Twist; Rebound Swing; Retro Cam; Retro Film; Reversal Film; RGB Border; RGB Shake; Ripple; Ripples; Ripples Clear; Rippling; Rolling Film; Rotary Focus; Sci-Fi Scan; Screen Pulse; Shadow; Shake; Shake 2; Shake 3; Shaky Dolly; Shaky Ripples; Sharpen Edges; Shockwave; Six Screens; Slide Viral; Slit Lighting; Snapshot; Snow Glitch; Snowfall; Snowflakes; Soft; Soft Rose; Spark; Spark 2; Sparkle Spiral; Spectrum Scan; Spin & Shake; Spin & Shake 2; Spinning Focus; Spinning Space; Splice; Split Screen; Spooky Camera; Star; Star Rain; Star Rain 2; Starry; Step Printing; Stretch & Swivel; Stretched Rays; Striped Glass; Strobe; Stuck Frame; Sun; Sunset 4; Sunshine; Super Like; Surreal; Swing; Take Selfie; The End; Three Screens; Throb; Thunderbolt; Thunderbolt 2; To Color; Torn Frames; Tracking Shot 2; Train Window; Tree Shade; Tree Shade 2; Trendy Graffiti; Tri-layer Mirror; Trippy; TV Colored Lines; TV Girl; TV Lines; TV Off; TV On; Twisted Focus; Unreal; VCR; Vertical Blur; Vertical Close; Vertical Open; Vignette; Vintage Flash; Vortex Setting; VX1000; Warning; Waterfall; Whiplash; Whippy Twist; White Border; White Diffusion; White Flash; White Out; White Sprockets; Wide Angle; Window; Wipe Board; Wobbly Black; Wonderland; WOW; X-Signal; Xmas Stars; Zoom Lens

Parameter vocabulary across video scene effects (number of effects exposing it): effects_adjust_speed (1113); effects_adjust_intensity (398); effects_adjust_filter (329); effects_adjust_size (284); effects_adjust_blur (211); effects_adjust_background_animation (211); effects_adjust_luminance (207); effects_adjust_color (183); effects_adjust_range (147); effects_adjust_texture (124); effects_adjust_horizontal_shift (96); effects_adjust_number (91); effects_adjust_vertical_shift (88); effects_adjust_distortion (82); effects_adjust_rotate (65); effects_adjust_horizontal_chromatic (63); effects_adjust_noise (62); effects_adjust_sharpen (57); effects_adjust_vertical_chromatic (32); effects_adjust_soft (28); sticker (16). All are 0..1 sliders.

#### Body / character effects, 99 English names
(follow a detected person)

<3 Love; Apparate 1; Aura; Axis Rotation; Big Head; Big Mouth; BOOM！; Bright Idea; Bubbles 2; Butterfly Wings; Chroma Diffusion; Club Hearts; Color Fringe; Consciousness; Cool; Crackling; CRASH!; Cutout Poster; Distorted Whirl; Doll; Dopelgangers; Dot Shadow; Electric Shock; Electric Storm; Electro Border; Embarrassed Face; Eye Reflection; Face Glitch; Face Mosaic; Firework; Flame Eyes; Flame Outline; Flame Trails; Flame Wings 1; Flame Wings 2; Flipped; Fluoro Flash; Frame Scatter; Frame Scatter 2; Gas Flow; Gas Waves; Geometric Lasers; Ghost; Gorilla Face; Halo; Halo 2; Heart Background; Heart Flames; Heart Lenses; Hellfire; Hurricane; In My Heart; Light Trails; Lightning; Lightning Bound; Lightning Eyes; Like; Looping Arrows; Lovestruck; Loving Gaze; Man; Man 2; Man 3; Man 4; Mechanical; Motion Pattern; Musical Notes; Musical Notes 2; Neon Doodle; Neon Motion; Neon Variation; Phantom; Phantom Face; Pop-Out; Radiate Bolts; Revolving Flames; Revolving Text; Sad; Scan; Scan 2; Shape Trails; Shape Trails 2; Sinking; Sound Wave; Speed Streaks; Star Trails; Starlight; Streamer Stroke; Struck; Technology 2; Thermal Aura; Thermal Aura 2; Totem Flames; Tyndall Effect; Woman; Woman 2; Woman 3; Woman 4; X

#### Filters, 78 English names
UI categories seen: Featured/Hits, Life, Movies `[3P]`.

1980; Anime B&W; Anora; Badbunny; Blue Hour; Blur; BW 2; BW 3; Candlelight; Center Light; Cinematic Dusk; Cool CCD; cowboy retro; Cozy Xmas; Crisp Air; Cyan Nature; Cyber Shot; Cyber Shot 2; Cyberpunk; Daisies Glow; Dark Gold; Dark Humble; Deadpool; Dreamy Halo; Dune 1; Dune 2; Enhance; Fall Foliage; Flash CCD; Focus; Glowing Tan; Gritty Noir; GTA I; GTA II; GTA III; HD Dark; Kendall; Leaf Gaze; Like Jennie; Lo-Fi; Lover Blue; Lucid Plus; Moody Fall; Mulled Wine; Nostalgic Negative; Party Tonight; Peach Fuzz; Peach Fuzz 2; Pink World; Platinum Bell; Poor Things; Purple Sunset; Reindeer; Sea Blue; Short n' Sweet; Soft Grain; Soft Light; Somber Green; Speakeasy; Summer Shine; Sun-drenched; Sunlight; Sunsoaked; Tangerine Dream; Throwback Vintage; Tropical Velvet; Twilight Star; Tyler's Play; VHS I; VHS II; VHS III; Vintage Pink; Vivid; Vivid 2; Wild Venture; Wong Kar-wai; Wreath; Yellowed Memories

#### Transitions, 157 English names, default duration in seconds
Official category names: Trending, Basic, Camera, Overlay, Light Effect, Split, Distortion, Glitch, Blur, Social Media, Slide, MG, Mask. The dumps carry **no category field**, so the grouping below is mine `[E]`.

- **Basic / Overlay (dissolves, fades, mixes)** (13): Mix (1); Black Fade (0.466666); White Flash (0.466666); Dissolve (0.466666); Dissolve II (0.466666); Dissolve III (0.466666); Gradient Wipe (0.466666); Black smoke (0.466666); White smoke (0.466666); B&W Flash (2); Blanch (0.466666); Then and Now (0.466666); Montage Snippets (2)
- **Light effect** (17): Burn (0.466666); Camera Glow (1); Dazzle Pulse (0.7); Film Burn (0.7); Flash (0.466666); Light Beam (0.466666); Light Leaks (1); Light Sweep II (0.8); Lightflow Scan (1.467); Lumin Flash (0.8); Neon (0.6); Neon 2 (0.5); Subject Flash (1); Thermal Imaging 3 (1); Twinkle Zoom (1); Transform Shimmer (0.466666); Hot Shimmers (1)
- **Camera (zoom, rotate, shake)** (26): Pull in (0.466666); Pull Out (0.466666); Inhale (0.6); Shaky Inhale (1); Shake 3 (0.8); Shake down (1.3); Rotate CW II (0.8); Rotate CCW II (0.8); CW Swirl (0.466666); Anti-CW Swirl (0.466666); Center Rotate (1); Zoom Shake 2 (1); Zoom Transition (1); Zoom to Change (0.8); Snap Zoom (0.9); Bump (0.6); Whirl (1.5); Whirlpool (0.466666); Axis Rotation (0.8); Jerky Camera (0.9); Swirl (1.8); Flip & Zoom (1.2); Rotate & Change (0.6); Woosh (0.466666); Shrink (1.1); Snapshot (1)
- **Blur** (6): Blur (0.466666); Horizontal Blur (0.466666); Radial Blur (0.466666); Blurred Highlight (0.466666); Vertical Blur (0.466666); Vertical Blur II (0.6)
- **Glitch** (13): Color Glitch (0.466666); Glitch (0.466666); RGB Glitch (1); Urban Glitch (1); Signal Glitch 2 (0.67); Strobe (0.466666); Blocks (0.466666); Mosaic (0.466666); TV Flickers (1); Dirty Frame (2); Rainbow Filter (1); Rainbow Warp (1); Rainbow Twist (1)
- **Slide / Wipe / Split** (42): Left (0.466666); Right (0.466666); Up (0.466666); Slide (0.466666); Wipe Right (0.466666); Wipe Left (0.466666); Wipe Up (0.466666); Open (0.466666); Open Horizontally (0.466666); Open Vertically (0.466666); Split (0.466666); Split III (0.466666); Split IV (0.466666); Horizontal Slice (0.466666); Vertical Slices (0.466666); Diagonal Slices (0.466666); Circular Slices II (0.8); Dots Right (0.466666); Wave Left (0.466666); Wave Right (0.466666); Clock wipe (0.466666); Windmill (0.466666); Push Away 2 (1); Swipe Left (1.3); Slide Drop (1.27); Sideway Bounce (1); Drop 3 (1.1); Drop & Expand (1); Split Drop (2.03); Split Drop 1 (2); Corner Slide (1); Stretch (1.2); Stretch ll (0.6); Stretch Left (0.466666); Stretch Right (0.466666); Squeeze (0.466666); Horizontal Lines (0.466666); 2-Screen Swipe (0.9); Horizontal Triptych (1); Reveal Brush (2); Whip Tear (0.83); Pass Through 3 (0.8)
- **Distortion / 3D** (24): Cube (0.466666); Cube Rotate (1); Cubic Flip (0.8); Flip (1); Flip II (0.466666); Flip Page (0.7); Fold Over (1); Cutout Flip (0.8); Page Turning (0.466666); Paper Flip (1); Switch (0.466666); Shutter (0.466666); Shutter II (0.6); Distortion (0.466666); Elastic & Glowing (0.8); Slosh (0.6); Curling Wave (0.466666); Big Wave (0.833); Wide Ripple (2); Color Swirl (1); Turn Table (0.7); Kaleidoscope (1.45); Bottom Left II (0.666666); Dreamy Bubbles (1)
- **MG (motion graphics) / Social media** (16): Cartoon Swirl (0.466666); Flame (0.466666); Blue Lines (0.466666); Cloud (0.466666); Snow (0.466666); White Ink (0.466666); Particles (0.466666); Lightning (0.466666); Little Devil (0.466666); Like (0.466666); Super Like (0.466666); Recorder (0.466666); Blink (0.466666); Vintage Screening (0.466666); Hand gesture (2); Slide Interface (1.83)

#### Clip animations: In (59)
2025; Anime Frame; Blinds; Chroma Wave; Crisscross Shake; Cross Open; CRT Bands; Cubic Flip; Drop down; Fade In; Flame Risen; Flip; Focus; Folding Fan; Gray Mask; Lumin Flash; Lumin Matrix; Mini Zoom; Oblique Lines; Out of Body; Puzzle; Puzzled up; Retro Fade-in; Retro Fade-in 2; RGB Scanlines; Rock Horizontally; Rock Vertically; Roll Right; Rotate; Rotation Opening; Screen Wipe; Shake 1; Shake 2; Shake 3; Shake Down; Skew Shake; Slide Down; Slide Left; Slide Right; Slide Up; Spin Left; Spin Up 1; Spin Up 2; Swing; Swing Bottom; Swing Bottom Left; Swing Bottom Right; Swing Right; Swing Top Left; Swing Top Right; Tesseract; TV On; Vibrating Panels; Whirl; Wiper; Zoom 1; Zoom 2; Zoom In; Zoom Out

Default duration mostly 0.5 s; stylised ones 1 to 2.9 s.

#### Clip animations: Out (44)
2025; Anime Frame; Blurred Fade-in; Cash Out; Chroma Wave; Crisscross Shake; Cross Close; Cross Meld; CRT Bands; Cubic Flip; Drop down; Fade Out; Flame Risen; Flip; Focus; Folding Fan; Frame Shudder; Gray Mask; Grid Puzzle; Homing Light; Lumin Flash; Lumin Matrix; Mini Zoom; Oblique Lines; Out of Body; RGB Scanlines; Rotate; Rotate Out 1; Rotate Out 2; Rotation Closing; Screen Wipe; Shattered; Skew Shake; Slide Down; Slide Left; Slide Right; Slide Up; Tesseract; TV Off; Vibrating Panels; Waterdrop; Whirl; Zoom In; Zoom Out

#### Clip animations: Combo (106)
3D card 1; 3D card 2; 3D card 3; 3D card 4; 3D card 5; 3D card 6; Angle 1; Angle 2; Bend-Zoom; Bisect 1; Bisect 2; Bisect Domino 1; Bisect Domino 2; Blinds; Bounce 1; Bounce 2; Checker Slide 1; Checker Slide 2; Crystal 1; Crystal 2; Cube; Cube 2; Cube 3; Distort and stretch; Distort Left; Distort Right; Enlarge and bounce; Fall Bottom Left; Fall Bottom Right; Fall Left; Fall Right; Fall Spin; Fan Out; Flip 2; Flip 3; Flip 4; Flip 5; Flip 6; Flip II; Funhouse mirror 1; Funhouse mirror 2; Left Zoom; Magic Cube 1; Magic Cube 2; Pan Left; Pan Right; Pendulum 1; Pendulum 2; Pirate ship 1; Pirate ship 2; Pirate ship 3; Pirate ship 4; Puzzle; Quarter 1; Quarter 2; Revolving Checker 1; Revolving Checker 2; Right Zoom; Rise Spin; Roll In&Out 1; Roll In&Out 2; Roller-coaster 1; Roller-coaster 2; Shrink and bounce; Slice & Rotate 1; Slice & Rotate 2; Slide and wave; Sliding Doors 1; Slip and slide 1; Slip and slide 2; Smaller; Smartphone 1; Smartphone 2; Smartphone 3; Spin; Spin Fall; Spin In; Spin Out; Spin Rise; Spinning top 1; Spinning top 2; Split up & down 1; Split up & down 2; Stretch and distort; Sway In; Sway Out; Train 1; Train 2; Train 3; Train 4; Triplets 1; Triplets 2; Trisect 1; Trisect 2; Waltzer 1; Waltzer 2; Waltzer 3; Waltzer 4; Wave and slide; Wobble; Yo-yo 1; Yo-yo 2; Zoom 1; Zoom 2; Zoom Spin; Zoom-Roll

### 1.6 Text, captions, stickers

#### Text styling parameters `[3P]`
- Size (default 8.0), bold, italic, underline, RGB fill, opacity, align left/centre/right, vertical text, letter spacing, line spacing, auto wrap, max line width (default 0.82 of canvas).
- Border (stroke): colour, opacity, width 0..100 (default 40).
- Background box: colour, style 1 or 2, opacity, corner radius, height (0.14), width (0.14), horizontal / vertical offset (0.5).
- Shadow: colour, opacity, blur "diffuse" (15), distance (5), angle (-45 deg).
- Text effect (styled "flower text") and text bubble: applied by resource id; no names in the dumps.
- Text templates: yes (categories not captured).

#### Text animation In (78)
Blow In; Blur; Blur to the Left; Blur to the right; Blur Wipe Left; Blur Wipe Right; Boing; Bounce from TR; Bounce In; Bounce In TL; Bumper Car; Chroma Type; Click; Clock wipe; Concentrate; Dissolve; Dissolve Down; Ease In Right; Elastic Telescopic II; Fade In; Faulty text; Flicker; Flip and jump; Flip up; Flip Verbatim; Flipping; Float Down; Flutter; Fly In; Fold; Glitch; Golden Dust; Grow; Jolt Forward; Judder Up; Karaoke; Mini Zoom; Open; Pop Up; Random Bounce; Random Typewriter; Roll In; Rotation Verbatim; Set to the Right; Showing Down; Showing Left; Showing Right; Showing Up; Slanted Expand; Slide Down; Slide Left; Slide Right; Slide Up; Slingshot; Spin In 1; Spin In 2; Spiral; Spring; Squeeze; Sunrise; Throw Out; Trail; Turn Horizontal; Type 1; Type 2; Type 3; Typewriter; Wave in; Wipe Down; Wipe In LR; Wipe Left; Wipe Right; Wipe Up; Wiping In; Wobble; Zoom In; Zoom Out; Zoom Out 2

#### Text animation Out (66)
Blow Away; Blur; Blur Erase Left; Blur Erase Right; Blur to the Left; Boing; Bounce Out; Bounce Out TL; Bounce Out TR; Chromatic Aberration Tailing; Clock wipe; Dilute; Disband to the Left; Dissolve; Dissolve Up; Ease Out Right; Elastic Telescopic II; Expand; Fade Out; Faulty text; Flicker; Flip Down; Flip Verbatim; Flipping; Float Up; Flutter; Fly Out; Fold; Glitch; Grow; Horizontal Close; Ink Print; Jump and flip; Mini Zoom; Pop Down; Random Bounce; Random Typewriter; Roll Out; Rotation Verbatim; Slide Down; Slide Left; Slide Right; Slide Up; Slingshot; Spin Out 1; Spin Out 2; Spring; Stroke Fill; Sunset; Throw Back; Trail; Turn Horizontal; Type 1; Type 2; Type 3; Typewriter; Vrille; Wave out; Wipe Down; Wipe Left; Wipe Right; Wipe Up; Wiping Out; Zoom In; Zoom In 2; Zoom Out

#### Text animation Loop (52)
Blocks; Bullet Screen; Color Glitch; Converge; Dance; Donut; Emotional Loading; Enlarge Letters; Flare; Flash; Flip; Fold; Font Reel; Gushing; Ink Print; Jiggle; Jiggly; Jump; Jump Pieces; Page Turning I; Pixel Bounce; Pressing; Pulse; Random Bounce; Retro B&W; Rotate; Scream; Scroll Up; Scrolling; Shake; Shake 1; Shout Out; Space Type; Strong Tremble 1; Strong Tremble 2; Super Wavy; Super Wavy 2; Swing; Top Arch; Trailing Beating; Tremble; VHS; Wave; Wave 2; Wave 3; Wiper; Wobble; Wobble 2; Wobble 3; Wobbly Projector 1; Wobbly Projector 2; Wobbly Projector 3

#### English-named fonts (304)
Adobe Caslon Pro; ALEGREYA; Alekan; AlexBrush; Amatic-Bold; Amber Dawn; Analogue; Analogue-Italic; Anton; Arabic Color; Arabic Line; Arimo-Regular; Arno Pro; Asul; Athemi; Atomic-Marker; Avengeance; BANGERS; Barlow; BARRIO; BebasNeue; Belizio; Bellmesso-Regular; Biro; Biro Sloppy; Black MazeEN; Black Ops One-Regular; Bleach; Blithe-Regular; Born-Spirit-Regular; Bounce; Bree Serif; Broke-Grotesk-Bold-Italic; Broke-Grotesk-Regular; Brown Sugar; BROWN VOLKY; Brush; Buck Slant; Bulgera; Bungee-Regular; ButyricEN; Bytebit; Cactus; Cako Black; California; Calistoga; Callum Slanted; Callum-lt; Carattere-Regular; Cardin; Career-Mediumblack; Cartography; CC-Bouncy-Sans; CC-BrushBlot; CC-BubblyScript; CC-Captial; CC-CircleTangency; CC-Cursive Handwrite; CC-ElegantFlourish; CC-Flash; CC-Fusion; CC-LineScript; CC-Manga; CC-Mochi; CC-Note; CC-Orphe Sf; CC-Pixel Game; CC-PixieScript; CC-PlayDoh; CC-Quill; CC-Retro; CC-RetroBit; CC-Ribbon; CC-RubFilm; CC-Scrawl; CC-SoftEdge; CC-Squash; CC-Syrtis; CC-Teddy; CC-Telegram; CC-Wrap-Bd; Centaur MT Pro; Chippie-Regular; CHONK; ChunkFive; CINZEL; Clarify-Md; Classic; Classic2; Coda-Heavy; Coiny-Regular; Confetti; Consortium; Constane; Cookie; Copperplate CC-Bold; Core Sans D 77 Cn Black; Creamy-Cookies-Regular; CuriousCat; Didot-Medium; DistinctEN; DMSans-BoldItalic; Doodle; Dreamer; Dulcinea; DynaPuff-SemiBold; Eclectic; ED-Celandine-Regular; Ellios; EnframeEN; Engry; Eveleth; Eveleth-Th; Evora; Facon; Feisty; First-Regular; Forsaken; FredokaOne-Regular; Freehand; Froaky; FugazOne; Funny & Cute; Funtique; Futura LT Pro; Gallery; Geek; Ghostech; gildan-Italic; Giveny; Gloock-Regular; Gratefulness; Handwriting; Harley-Style; HeadlineEN; Hells Bells; Heritage-2-0; Heyho-Miguelo-Regular; Hiberna; HymnalEN; IM FELL; Imbue-Medium; Integrity; intellecta-typewriter; Italianno; Italic; ITC Galliard Pro; Jerky; Jumper; Karn; KaushanScript; KendallEN; Kilig; Kiln; Lacquer-Regular; Larken; Leftover; Letter; Ligahura Sans; Ligahura Slab; Love; Lovely-Scream-Queens; Lucette-Regular; Luxury; MADE-Awelier-Black; MADE-Mellow-Bold; Manier; Markerist; Marvin; Merienda; Mighty Rough; Missing-Lovely-Regular; Modern; Mokgech; Monster-Regular; Montra-Regular; Montserrat; MosaicEN; Murph-Oldtown-Regular; Neato-lt; Noodle; Northwell; Nostalgia-PeachCreme; Nunito; Oswald-ExtraLight; Pacific; Paint; Palatino LT Pro; Pearl; Pepperoni; PermanentMarker-Regular; Philosopher; Pinyon Script; Pirata One; Pixel; PlayfairDisplay-Italic; Plunct; Poly-Rg; Poppins-Bold; Power POW; Prata-Regular; Prohibition-Rough; Proto Shadow; Psychosis; PublicSans; Railway-Gank; Reaktona; ReenieBeanie-Regular; Rofuego; Romantic; Rubik-Bold; Sabotaged; Sage; Seaside-Harbor; SegmentEN; sequel100wide-75; Serein; serif; Serpent-Wrath-Regular; Shadow Beamer; Shiny Black; Shrikhand; Shrine; Slack; Sloop-Bd; Smackles-Regular; Smither; Solid; Specta; Spire; Splashed; Stories; Sunday Masthead-Rg; Superbusy; Superbusy Outline; Symphonie CAT; SymphonyPro; Tangerine; Terror; That-That-New-Pixel-Round; Thinker-Regular; Thrash; Thrive; TimesNRSevenMTStd; TKSmallWrite; Tooth-and-Nail; TreasureEN; Typer; Typewriter; Ugly-Dave-Alternates; Umbilical; UnifrakturMaguntia; Uninsta-EBlt; Unutterable; UrbanizingEN; UT-Forsaken-Village-Regular; Vega-Regular; Vertigo; Vintage; Vogue; Wargod; West-West-Condensed; Whicker-Regular; Wildeast; WildFat; Wokerz-Regular; Wonder; Zighead; ZY Aroma; ZY Aurora; ZY Azure; ZY Bliss; ZY Dreaming; ZY Elegant; ZY Energy; ZY Epiphany; ZY Eternity; ZY Etiquette; ZY Evangel; ZY Everlasting; ZY Fearless; ZY Fervent; ZY Flexible; ZY Harmony; ZY Heaven; ZY Honest; ZY Hope; ZY Innocent; ZY Jovial; ZY Modern; ZY Modest; ZY Oliver; ZY Palette; ZY Panorama; ZY Resolute; ZY Resolve; ZY Ruby; ZY Tactful; ZY Verdure; ZY Vert; ZY Vigour; ZY Wonder; ZYLAA lavender; ZYLAA Serein

#### Auto captions
- Speech to text in about 23 languages (vendor marketing); bilingual captions (recognise + translate).
- Keyword "Highlight": auto-detects and styles keywords; keywords, colour editable.
- "Identify filler words": highlights um / uh / like / you know in the transcript; delete or keep; preview before export.
- Caption templates, font, colour, background styling; SRT import/export `[E]`.
- Stickers: sticker library, AI sticker generator, emoji; keyframable and trackable.

### 1.7 Audio

#### Voice filters (15) `[3P]`
Big House; Deep; Echo; Electronic; Energetic; High; Lo-Fi; Low; Low Battery; Megaphone; Mic Hog; Sweet; Synth; Tremble; Vinyl

#### Voice characters (13) `[3P]`
Bestie; Chipmunk; Distorted; Elf; Elfy; Fussy male; Good Guy; Jessie; Queen; Robot; Santa; Squirrel; Trickster

#### Scene sounds, character voices and tone presets, 126 English names `[3P]`
1950s Announcer; 3D Surround Sound; 8-bit; Alien Distortion; Ambitious Guy; ASMR; Auditorium; Autotune; B&W TV; Bahh; Bandpass Reverb; Bar Performance; Bathroom; bestie; Bianca; Bibble; Big House; Booming; Botilda; Broadway 1; Broadway 2; Cassette Tape; Cat Translator; Comedy Gil; Commuting; Cranky Kitten; Crystal Clear; Daniel; David; Desert; Distorted Mic; Distrorted Electron; Divina; Doll; Double Trouble; Dramarama; Drip Vocals; Drowned Out; Echo II; Echo Plus; Ecko; Elfy; energetic; Ethereal; Ethereal II; Excited Female; Excited Male; E·T; Female Sales; Flirty Female; Flute Converter; Full Stack; Full Voice; Fuller Voice; Fussy Male; Giant; GingerBread; Gloria; Gloria 2; Good Guy; Granny; Gravelly Alien; Greek Guy; Guitar Delay; Hell; Homer; Ice Cave; In The Rain; In The Wind; In Womb; Indoor Voice; Intercom; Interference; John; Kiddo; Leo; Live broadcast; Live House; Live Music; Lois; Losing Sanity; Market Broadcast; Mermaid; Mic Malfunction; Movie Announcer; Muffler; Music Enhancer; Naive Girl; No Bass; Office; Old Hollywood; Opposite Duo; Parking Lot; Phone Call; Pierce G; Playful; Podcast; Police officer; Psychic; PsyElectro; Radiant Echo; Radio Announer; Rap Attitude; Retro Vibe; Rick; Roba; Santa; Simon; Singer Focus; Sound Widener; Space Robot; Spill the Tea; Squirrel; Street Anthem; Super Echo; teenager; The Voice; Tube TV; Valley; Valley Girl; Voice Crisper; Voice Focus; Werewolf; Wispy; Witch; Zombie

- Tone presets carry 1 to 2 sliders (pitch, timbre, or strength, 0..1).
- "Sing"/speech-to-song: Lofi, Folk, plus Hip-hop, Jazz, R&B, Reggae (translated from Chinese names) `[3P]`.

#### Other audio
- Volume, fade in/out; noise reduction; voice enhancer; vocal isolation `[E]`; loudness normalise `[E]`; beat detection / auto beat markers `[E]`.
- Text to speech; custom voices (clone); AI voice changer (male/female swap); AI song / music maker; music and SFX library.

### 1.8 AI tools
- Auto captions, filler-word removal, background remover, people remover, AI inpainting, text remover, video enhancer / upscaler, AI relight, retouch, camera tracking, auto reframe.
- Text to video, image to video, script to video, AI video models (Seedance, Sora 2, Veo 3.1, Kling, PixVerse and others), AI image generator, AI avatars, lip sync, dubbing/translation.
- AutoCut / auto highlights, "find standout moments", EditPilot (prompt to timeline edits), AI Content Assistant, Video Studio, AI colour correction.
- Templates: large library; clips are swapped into a fixed edit timed to music.

### 1.9 Export and plans
- Up to 4K (3840x2160); 2K (2560x1440); 1080p and lower; frame rates 24/25/30/50/60 (`[3P]`); a higher frame rate can limit the resolution offered.
- Desktop codec H.264 or HEVC, container MP4 or MOV, manual bitrate `[3P]`.
- Free: watermark/premium-asset limits, 1080p. Pro: premium templates, effects, fonts, music, advanced AI (with monthly AI credits), 4K60 without watermark, cloud storage (about 1 TB).

## 2. Descript

### 2.1 Text-based editing
- Transcript is the timeline: delete/cut/move text edits media; "Ignore" (strike, reversible) vs delete; gap clips; word gaps editable; edit boundaries; search by filler/gap/highlight; speakers; markers and chapters; colour highlights.
- Filler words (English only): um, uh, you know etc. Per instance or all: Delete / Delete and replace with gap / Ignore / Remove from transcript. "Avoid harsh cuts" skips unsafe ones.
- Remove Retakes: finds repeated lines and false starts, marks earlier versions as ignored.
- Shorten Word Gaps: match gaps "more than" or "between" durations, set target (e.g. 200 ms); one or all.
- Edit for Clarity: intensity Low / Medium / Heavy; optional "Reword for flow" using AI voice; can smooth jump cuts.
- Add Chapters; Find highlights; Create highlight reel; Create clips (count, length, layout).

### 2.2 Audio
- Studio Sound: denoise + de-reverb + voice enhance, intensity slider, per file.
- Regenerate (English): smooth cuts / jump cuts (audio, or audio+video with visible face); change spoken words with an authorised custom AI voice (formerly Overdub); TTS with AI speakers.
- 5-band parametric EQ; auto-leveling; ducking ("lower audio of other layers"); volume/pan; volume keyframes; room tone fill; AI music and SFX from prompt.

### 2.3 Video
- Scenes (visual segments marked in the script); layouts and layout packs (per type: Camera, Media, Chapter, Intro...; brand remix; AI generated); visual roles (Talking Head, Screen Recording, Graphics, Others); Quick Design (script to scene rough cut).
- Eye Contact (one face, not sideways footage); Green Screen; blur speaker background; glass blur; skin smoothing (strength + regions); colour adjustments and preset filters; Ken Burns; custom zoom; extend video (AI frames); AI transition from first to last frame; avatars.
- Automatic Multicam: styles "Automatic" or "Show only active speaker"; cutaways Occasional (every 30 s) / Frequent (every 10 s) / None.
- Center active speaker: 16:9, 1:1, 9:16; fixed crop per scene.
- Scene transitions (16): Smart, Blur, Clock Wipe, Color Dip, Crossfade, Fade, Cross-zoom, Double Wipe, Flip, Move Out, Push-Pull, Scale, Shake, Shape Wipe, Split, Wipe (parameters: duration, direction, feather, easing).
- Text/layer animations: Blur, Fade, Scale, Slide, Spin, Wipe; text-only Appear, Reveal, Pop, Bounce, Pulse, Glitch, Flicker, Wave, Wiggle; also Block reveal, Feathered slide, Glow slide, Stretch. Animate by character / word / line / paragraph.
- Captions: presets (searchable); font, size, align, colours and gradients, stroke; separate styling for active word (fill, stroke, background) and future words; line animation; one-word presets.
- Waveforms (audiograms); motion text from script.

### 2.4 Underlord (agent) and outputs
- Documented capability areas: Captions, Clips, Animations and transitions (e.g. zooms on emphasis), Translate, Audio levels, Slides to video, Web search, Audio analysis. Saved "skills"; model picker; runs from editor, API, MCP, Zapier.
- AI tool panel groups: Sound good (Edit for Clarity, Studio Sound, Remove Filler Words, Remove Retakes, Shorten Word Gaps, Add Chapters), Look good (Automatic Multicam, Center active speaker, ...), Repurpose (Create clips, highlight reel, find highlights, translate).
- Translate captions; dub with voice; lip sync; do-not-translate list.
- Export: MP4, GIF; MP3, WAV, M4A; SRT, VTT; DOCX/TXT/RTF/MD/HTML transcript; timeline export to Premiere, Final Cut, Resolve, Pro Tools; share pages.

## 3. OpusClip

- Input long video (up to 120 min for auto B-roll) or link; ClipAnything prompt-based clipping; clip length and timeframe selection; recipes; brand kit and brand template; custom fonts; brand vocabulary; own SRT upload.
- Virality score 0 to 99; factors: **Hook** (intro grabs attention, relates to topic), **Flow** (logical, satisfying ending), **Value** (useful, emotional, personal), **Trend** (matches current interests); extra prompt-relevance check.
- Captions: edit words and per-word timing, drag to reposition, font, size, colour, stroke, shadow, upper/lowercase; AI emoji; keyword highlight.
- Caption preset names: Karaoke, Beasty, Deep Diver, Mozi, Popline, Youshaei, Pod P, Simple, Think Media `[3P]` (looks in section 9).
- Speech Cleanup: remove fillers (checkbox per type, includes stutters); remove pauses (threshold slider, default 0.5 s); remove bad takes (retakes, restarts, self-corrections).
- AI B-roll: AI image / AI video / stock; "Find spots" from transcript; layouts Fill, Picture-in-Picture, Split.
- AI Reframe: active-speaker tracking; manual subject tracking of any object; aspect ratios; layouts.
- Viral hook: template fills opening seconds with words/theme + animated text + zoom + SFX. Auto headline: one-line title on top 10 clips.
- Motion graphics (names, big numbers, dates as animated cards); Auto SFX; auto colour correction (white balance, brightness, contrast); speech enhancement (noise, voice isolation, volume boost; two sliders); auto censor (mask text `**` or `--`; audio beep or mute); eye contact; upscale HD/4K; dubbing 25 languages with voice clone and lip-sync options `[E for lip sync]`; AI voiceover; music; up to 5 text overlays (box colour, radius 0..80 px, width 1..100%); intro/outro cards; thumbnails; scheduler; XML export to Premiere / Resolve.
- Transitions (14): Slide left, right, up, down, Flash black, Flash white, Blur, Push in, Light, Wink, Stretch, Flip, Film burn, Glitch. Default 0.5 s, range 0.2..5 s. **Auto Transition**: 0.5 s flash black at cuts where both clips >= 1 s and one >= 5 s. Older six: cross fade, cross zoom, zoom in, zoom out, fade in, fade out.

## 4. Submagic

- Templates (API, 42): Matt, Jess, Jack, Nick, Laura, Kelly 2, Caleb, Kendrick, Lewis, Doug, Carlos, Luke, Leila, Mark, Sara (default), Daniel, Dan 2, Hormozi 4, Dan, Devin, Tayo, Ella, Tracy, Hormozi 1, Hormozi 2, Hormozi 3, Hormozi 5, Jason, William, Leon, Ali, Beast, Maya, Karl, Iman, Umi, David, Noah, Gstaad, Malta, Nema, seth.
- A template sets font, size, colour, position, caption in/out animation, shapes/highlights, colour scheme, emoji display, layout. Looks are not documented.
- Hook title templates (13): tiktok (default), laura, steph, kevin, kelly, mark, logan, enrico, mike, devin, hormozi, masi, ali. Params: text 1..100 chars, top 0..80 (default 50), size 0..80 (default 30).
- API parameters: captionPositionX 0..100, captionPositionY 0..80; dictionary; magicZooms; magicBrolls + magicBrollsPercentage 0..100; removeSilencePace `natural` / `fast` (0.2..0.6 s) / `extra-fast` (0.1..0.2 s); removeBadTakes; cleanAudio; disableCaptions; music (volume, start offset, fade); custom B-roll items with start/end.
- B-roll layouts: cover, contain, rounded, square, split-50-50, split-35-65, split-50-50-bordered, split-35-65-bordered, pip-top-right, pip-bottom-right.
- Magic Clips: min/max clip length, face tracking.
- Product features: 118 languages; uncertain words marked red; 35+ animated caption styles; auto zoom, eye contact, teleprompter, translator, images/GIFs, transitions, auto edit ("Iris" agent, edit templates copied from a reel), SFX, background music, AI actors, auto description, publishing; export 1080p / 2K / 4K60 by plan.

## 5. Captions app (Mirage)

- Caption style controls: text colour, emphasis colour, active-word colour, active-word background, block background (padding, radius), AI colour scheme, stroke, shadow; emoji (size, timing, position); AI emphasis (underline, emphasize, supersize); words per line, lines per page; font.
- Per word: spelling, break (auto / line / page / none), colour, font, emoji (static or animated), timing, Supersize, Emphasize, background.
- Named editing styles (site): Tour, Strategist, Cozy, Vox-Style, Sequence, Open House, Aura, Bulletin, Tiles, Commentator, Chronicle. Original AI Edit collection: Align, Analog, Archive, Bloom, Blueprint, Byline, Chalk, Cinematic II, Clarity, Core, Elevate, Ember, Evo, Film, Focus, Form, Grit, Growth, Ignite, Impact II, Kai, Lift, Linen, Lumen, Magazine, Neon, Paper II, Prime, Prism Pro, Pulse, Rebel, Recess, Rocket, Sketch, Sonnet, Stack, Story, Velocity, Vinyl II, Volt, Y2K, Zine.
- Zoom: intensity 0 / 1 / 2; curve Linear / Ease / Instant; auto-placed on engaging moments.
- AI Trim (pauses, uhms); Denoise (one tap, no amount); Censor (bleep, per word with `**`); Eye Contact; Cutout (replace background); auto Title from captions (hides overlapping captions); transitions; music; sounds; voiceover; dubbing 30+ languages + Lipdub; B-roll generation; AI avatars and AI Twin; teleprompter; chat editing (motion graphics, kinetic captions, callouts, camera moves, tracked effects, beat-synced graphics); clips ranked for virality.
- Export: resolution, frame rate, bitrate.

## 6. Screen Studio (macOS)

- **Auto zoom**: zoom blocks created from clicks; per zoom level, duration (drag edges), Auto (click position) or Manual (pick a point), Instant (no animation), disable/remove. Keeps camera from covering cursor.
- **Cursor** (re-rendered from recorded mouse data): size; macOS or Touch type; always default arrow; hide; hide when idle; hide per section; loop position (ends where it started); rotate while moving; stop movement at end; remove shakes; reduce type flicker; smoothing can be disabled per section; click sound (choice + volume).
- **Animation**: cursor style Smooth / Medium / Rapid / None (another guide lists Slow / Mellow / Quick / Rapid); screen animation Focused (settles fast) or Smooth (fluid).
- **Motion blur**: one strength slider; advanced separate amounts for cursor movement, screen zoom, screen pan while zoomed.
- **Background**: Wallpaper / Gradient / Color (hex) / Image; Padding (0 = none), Rounded corners, Inset, Shadow. No numeric ranges or defaults published.
- **Aspect**: Auto, 16:9, 9:16, 1:1, 4:3, 3:4; "Always keep zoomed in" crop follows cursor.
- **Camera**: position, size, roundness, mirror, hide, auto-shrink during zoom; layouts timeline: Fullscreen camera, Split screen, Camera overlay, Screen only, Camera cutout, animated transitions; local background removal; portrait / studio light (macOS).
- Speed per segment; auto-detect typing and speed it up; mask (blur sensitive area) and highlight (opacity); crop; trim; transcript editing, filler and pause removal; captions (local Whisper Base/Small/Medium or Apple; language, vocabulary prompt); keyboard-shortcut overlay (label size, single keys, per-item disable); background music library; mic noise reduction + volume levelling; device frames for iPhone/iPad; speaker notes; presets; MCP for local agents.
- Export: MP4 or GIF; frame rate (up to 60), resolution (up to 4K), compression level; shareable links.

## 7. Others (distinctive items)

### 7.1 Filmora
- Planar tracking and built-in Mocha; motion tracking; camera tracking (head, body, custom); video mask, pen tool.
- One-click motion blur; flicker removal; lens correction; 360 video editor; adjustment layers; compound clips; multicam; speed ramping.
- Auto Beat Sync; Silence Detection; audio ducking; auto sync; AI audio stretch (fit duration); AI audio extender; vocal remover; audio visualizer; loudness normalisation to LUFS `[3P]`.
- Text on path; music-beat text animation; animated charts from CSV; video chapters with progress bar; subtitle extractor.
- AI: Smart Cutout, portrait cutout, object remover, relight, eye contact, face mosaic (auto face blur), beauty filter, colour match from reference, frame interpolation, enhancer to 4K, video extender, media analysis, smart short clips, AI Mate, 40 TTS voices, voice cloning 16 languages, translation with lip-sync.

### 7.2 VEED (web)
- Subtitles (burn-in or SRT/VTT/TXT), dynamic subtitles emphasising key phrases (pop, pulse, glide), translate; filler remover; eye contact; clean audio; background remover / green screen; progress bar generator; music visualizer; censor; teleprompter; reframe; clips; avatars; lip sync; voice clone; dubbing; screen/webcam recorder; APIs.

### 7.3 InShot (mobile)
- AI Cut (silence, filler words, breath sounds); auto and bilingual captions; TTS; speed 0.1x to 100x with curves; keyframes; chroma key; PiP; stabiliser; smart tracking; reverse; auto background removal; voice enhance; effects (Glitch, Clone, Fade, Noise, Beats); transitions; AI light; 4K60.

### 7.4 Riverside
- Text-based editor; Magic Audio (amount adjustable `[3P]`); Set pace / Remove Pauses with preview; Magic Clips (30 to 90 s `[3P]`, captions, b-roll + motion graphics, 4K); layouts and saved scenes; motion graphics (CTA, graphs, quotes); VideoDub (edit transcript, video and voice update); AI show notes; translation; separate local tracks per speaker `[E]`.

### 7.5 TikTok Studio
- Upload, film, edit, post; AutoCut (template-based auto edit with transitions/effects); auto captions; photo editor; scheduling and analytics `[E]`.

### 7.6 Edits (Instagram)
- Frame-accurate timeline; capture up to 10 min with resolution/fps/dynamic range, flash, zoom; 4K export without watermark (export length extended beyond 10 min on iOS in 2026 `[3P]`).
- Keyframes (position, rotation, scale) `[3P]`; speed curves `[3P]`; green screen; cutout; video overlay; transitions; fonts; text style library; captions incl. bilingual; voice and sound effects; filters; effects; stickers; voice enhance and noise removal.
- SAM 3 object effects applied to chosen people/objects (Scribble, Outline, Glitter, tag outfit, blur object); title cards; storyboards (script, teleprompter cues, clips, notes); templates matching clips to music beats; Reels remix; AI image-to-video (US); audio search by mood; multiple project versions; lock clips in templates; insights (skip rate etc.); AI assistant and desktop version announced June 2026 (shipping status unconfirmed) `[3P]`.

## 8. Short-form automation: cross-product parameters

| Feature | Documented values |
|---|---|
| Silence removal | OpusClip threshold default 0.5 s; Submagic fast 0.2..0.6 s, extra-fast 0.1..0.2 s; Descript target gap e.g. 200 ms |
| Auto zoom | Captions levels 0/1/2, curves Linear/Ease/Instant; Screen Studio per-zoom level, Instant toggle |
| Transitions | OpusClip 0.5 s (0.2..5 s); CapCut 0.4..1.0 s typical defaults |
| Hook title | Submagic top 50, size 30; OpusClip one line at start |
| Virality | OpusClip 0..99: Hook, Flow, Value, Trend |
| Emoji | OpusClip AI emoji toggle; Captions size/timing/position |

## 9. Caption style anatomy (25 looks)

Canvas 1080x1920. Size = font em size in px. Pos = vertical centre of caption block as % from top. "Active" = word being spoken. Pop `scale a>b>c` = keyframes over about 180 ms.

Source tags: rows 1 to 9 reproduce one open-source re-implementation of OpusClip-like presets (CLIP-MAKER) `[3P]`; these are not OpusClip's real values. In that code: size = ratio x 1080, stroke and shadow = ratio x size, default position 72%. Rows 10 to 25 are `[E]` recipes (row 10 and 11 cross-checked loosely with guides); none are vendor specifications.

| # | Look | Font / weight | Case | Words, lines | Size | Fill | Stroke / shadow | Box | Active word | Entry | Pos |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | Karaoke | Montserrat Black 900 | UPPER | 6, 2 | 84 | #FFFFFF | black 9 px / 2.5 px, 50% | none | progressive fill #FFE600 (spoken words stay) | none | 72 |
| 2 | Deep Diver | Barlow Condensed SemiBold 600 | Sentence | 8, 2 | 103 | #B5B5B5 | none | #F2F2F2 rounded behind block | #111111 | none | 72 |
| 3 | Youshaei | Poppins SemiBold 600 | UPPER | 5, 1 | 84 | #F4F1EA | none / 5 px, 56% | none | #2EE6C5 | none | 72 |
| 4 | Pod P | Anton 400 | UPPER | 2, 1 | 99 | #FFFFFF | #2A0A1A 7 px / 3 px | none | #FF2E93, stroke #8A0F4E | pop 92>115>100 | 72 |
| 5 | Mozi | Montserrat Black 900 | UPPER | 4, 2 | 92 | #FFFFFF | black 10 px / 3 px | none | #2BFF3A | pop 94>118>100 | 72 |
| 6 | Beasty | Bangers, italic | UPPER | 3, 1 | 95 | #FFFFFF | black 11 px / 4 px | none | same colour | bounce 68>135>92>100 over 240 ms | 72 |
| 7 | Simple | Anton | UPPER | 2, 1 | 103 | #FFFFFF | black 10 px | none | none | none | 72 |
| 8 | Popline | Montserrat ExtraBold 800 | UPPER | 5, 2 | 84 | #FFFFFF | none / 2.5 px | #7B3FE4 rounded behind active word | box moves word to word | none | 72 |
| 9 | Think Media | Bebas Neue | UPPER | 6, 2 | 108 | line 1 #FFFFFF, line 2 #FFD60A | black 7.5 px | none | none | pop 108 | 72 |
| 10 | Hormozi | Montserrat Black / The Bold Font | UPPER | 1 to 4, 1 to 2 | 90 to 110 | #FFFFFF | black 8 to 12 px / soft 4 px | none | keyword or active #F7C204 or #02FB23, scale 1.1 | pop 80>110>100 | 65 to 75 |
| 11 | MrBeast | Komika Axis (free: Bangers) | UPPER | 1 to 3, 1 | 120 to 150 | #FFFFFF | black 10 to 15 px / hard offset 8 px | none | key words #FFD700, #FF3B30 or #39FF14 | bounce/scale-up | 60 to 70 |
| 12 | One-word punch | Montserrat Black / Anton | UPPER | 1, 1 | 130 to 160 | #FFFFFF | black 8 px / 6 px | none | the word is the caption | scale 60>115>100, 150 ms | 50 to 60 |
| 13 | TikTok classic box | TikTok Sans / Proxima Nova SemiBold | Sentence | 4 to 7, 2 | 56 | #FFFFFF | none | black 75 to 100%, radius 12, per line | none | none | 68 |
| 14 | TikTok outline | TikTok Sans Bold | Sentence | 3 to 6, 2 | 64 | #FFFFFF | black 6 px | none | none | none | 70 |
| 15 | Instagram highlight | Inter / SF Pro Bold | Sentence | 3 to 6, 2 | 60 | #111111 | none | #FFFFFF radius 16 | none | fade 120 ms | 68 |
| 16 | Clean minimal (Ali-style) | Inter / Poppins Medium 500 | Sentence | 4 to 6, 1 | 52 | #FFFFFF | none / blur 12 px, 40% | none | unspoken words at 50% opacity | fade + rise 10 px | 75 |
| 17 | Netflix subtitle | Netflix Sans / Arial Medium | Sentence | to 42 chars, 2 | 48 | #FFFFFF | none / 2 px drop | none | none | none | 85 |
| 18 | Broadcast lower box | Roboto / Arial Regular | Sentence | 6 to 10, 2 | 44 | #FFFFFF | none | black 60%, square | none | none | 82 |
| 19 | Elegant serif mix | Playfair Display Italic + Inter | lower | 2 to 4, 1 to 2 | 60, keyword 110 | #FFFFFF | none / soft glow | none | keyword in big serif italic | blur-in 200 ms | 60 |
| 20 | Neon glow | Montserrat Bold / Orbitron | UPPER | 2 to 4, 1 | 80 | #FFFFFF | 2 px accent / glow 24 px #00E5FF or #FF00E5 | none | active takes accent colour | flicker-in | 68 |
| 21 | Typewriter | Courier Prime / Space Mono Bold | Sentence | 3 to 8, 2 | 58 | #FFFFFF | none / 3 px | black 70% optional | characters appear with voice, block cursor | per character | 65 |
| 22 | Gradient highlight | Poppins ExtraBold 800 | UPPER | 2 to 4, 2 | 86 | #FFFFFF | black 6 px / 6 px | none | gradient #FF8A00 to #FF2E63 fill | pop 108 | 70 |
| 23 | Green box karaoke | Montserrat ExtraBold | UPPER | 3 to 4, 1 to 2 | 82 | #FFFFFF | black 6 px | #22C55E radius 14 behind active | box slides between words | slide 80 ms | 70 |
| 24 | Stacked hierarchy | Anton + Inter | mixed | 3 to 6, 2 to 3 stacked | filler 56, keyword 160 | white, keyword accent | soft shadow | none | keyword enlarged ("supersize") | slide up per line | 55 |
| 25 | Comic sticker with emoji | Luckiest Guy / Fredoka Bold | UPPER | 2 to 3, 1 | 100 | #FFE600 | black 12 px then white 6 px outer / 8 px | none | active #FFFFFF, emoji 140 px above | bounce + 3 deg wiggle | 62 |

Common to short-form looks `[E]`: keep text inside safe area (avoid top about 10%, bottom about 20%, right about 12% for platform UI); break lines at pauses and punctuation; chunk timing follows word timestamps.

## Sources (opened)

CapCut and data dumps
- https://github.com/GuanYixuan/pyCapCut (cloned)
- https://github.com/GuanYixuan/pyJianYingDraft (cloned)
- https://github.com/sun-guannan/CapCutAPI (cloned; English CapCut names)
- https://github.com/p0nyo/capcut-mcp, https://github.com/renezander030/capcut-cli (cloned)
- https://www.capcut.com/tools/voice-changer
- https://www.capcut.com/tools/speed-ramp
- https://www.capcut.com/tools/filler-words
- https://capcut.com/tools
- https://capcut.com/resource/capcut-standard-vs-pro
- https://www.capcut.com/tools/relight-videos-with-ai
- https://www.capcut.com/resource/motion-camera-tracking
- https://www.capcut.com/help/export-videos-in-capcut
- https://apps.apple.com/us/app/capcut-photo-video-editor/id1500855883
- Seen only as search snippets: capcut.com/tools/free-video-transitions, /help/bilingual-subtitles, /desktop/captions-for-video

Descript (https://help.descript.com/llms.txt, plus .md pages): underlord-overview, sound-good-tools, repurpose-tools, studio-sound, filler-words, edit-for-clarity, shorten-word-gaps, eye-contact, regenerate-overview, captions, create-clips, automatic-multicam, center-active-speaker, transitions, smart-transitions, text-animations, effects overview, layout packs overview.

OpusClip: https://help.opus.pro/llms.txt and articles virality-score, change-captions, ai-emojis-keywords, add-transition-effects, speech-cleanup, ai-broll, apply-the-layouts, add-a-viral-hook, auto-headline, auto-sfx, add-motion-graphics, auto-color-correction, subject-tracking, speech-enhancement, how-to-censor-curse-words, video-dubbing, eye-contact-correction, upscale-a-video, add-text-overlays, intro-outro-cards; https://www.opus.pro/captions

Submagic: https://docs.submagic.co/llms.txt, /api-reference/templates.md, /hook-title-templates.md, /create-project.md, /update-project.md, /magic-clips.md; https://www.submagic.co/ai-caption; https://www.submagic.co/blog/how-to-make-alex-hormozi-captions

Captions: https://captions.ai/llms.txt, https://captions.ai/styles, https://help.mirage.app/llms.txt, captions.ai/help/docs: captions/styles, captions/word-effects, visual/zoom, visual/cutout, visual/title, audio/denoise, audio/censor, timeline/co-editor, timeline/transitions, timeline/trim, settings/export

Screen Studio: https://www.screen.studio/llms.txt, /llms-full.txt, screen.studio/guide pages

Others: https://filmora.wondershare.com/filmora-features.html; https://www.veed.io/tools; https://www.veed.io/tools/auto-subtitle-generator-online; https://apps.apple.com/us/app/inshot-video-editor/id997362197; https://riverside.com/magic-clips; https://riverside.com/university/product-updates; https://newsroom.tiktok.com/helping-creators-bring-creativity-to-life-with-tiktok-studio; https://about.fb.com/news/2025/04/introducing-edits-streamlined-video-creation-app/; https://apps.apple.com/us/app/edits-video-editor/id6738967378; https://www.socialmediatoday.com/news/edits-gets-improved-project-management-and-ai-features/828464/; https://techcrunch.com/2026/06/11/metas-edits-app-is-getting-an-ai-assistant-and-a-desktop-version/

Caption looks: https://github.com/ChristianVeneko/CLIP-MAKER (cloned); https://www.videocaptions.ai/how-to/style-captions-like-mrbeast

## Not verified
- CapCut: nothing was checked inside the running app. Effect/transition/filter names come from third-party dumps and may be old, renamed or region-locked. Chinese-named entries are not translated here (they are in the JSON). No category mapping exists for effects, filters or transitions.
- CapCut speed curve point data; text template, bubble, text-effect and sticker names; caption template names; retouch slider list; export bitrate ranges and ProRes/AV1; vocal isolation, loudness normalise and beat detection specifics; Free/Pro gating per feature (sources disagree).
- OpusClip preset looks and official preset list. Submagic template looks. Captions caption preset looks.
- Section 9 rows 10 to 25; font licences (several named fonts are proprietary).
- Screen Studio numeric ranges and defaults.
- TikTok Studio: official support page rendered empty; text-to-speech and effects in Studio unconfirmed. Edits: features change weekly; no official changelog read.
- Riverside help center returned 403.
