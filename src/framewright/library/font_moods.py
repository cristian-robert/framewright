"""What a typeface feels like, so an agent can search fonts by mood instead of by name."""

from __future__ import annotations

MOODS = {
    "futuristic sci-fi space tech digital": "Orbitron|Audiowide|Michroma|Oxanium|Exo 2|Rajdhani|Chakra Petch|Unbounded|Syncopate|Tomorrow|Megrim|Share Tech Mono|Saira|Aldrich|Electrolize|Quantico|Jura|Tektur|Sixtyfour|Iceland|Nova Square|Zen Dots|Wallpoet|Gruppo|Space Grotesk|Bruno Ace|Turret Road|Kode Mono",
    "gaming esports action racing sporty athletic": "Black Ops One|Russo One|Teko|Rajdhani|Bungee|Faster One|Racing Sans One|Oxanium|Chakra Petch|Saira Condensed|Big Shoulders|Anton|Barlow Condensed|Squada One|Goldman|Bowlby One|Alfa Slab One|Graduate|Staatliches|Changa One",
    "bold impact headline loud poster heavy hook": "Anton|Bebas Neue|League Gothic|Archivo Black|Oswald|Montserrat|Poppins|Passion One|Bowlby One|Alfa Slab One|Rubik Mono One|Dela Gothic One|Ultra|Titan One|Lilita One|Fjalla One|Big Shoulders|Saira Extra Condensed|Climate Crisis|Bungee",
    "clean modern neutral corporate interface tech startup": "Inter|DM Sans|Manrope|Plus Jakarta Sans|Figtree|Outfit|Sora|Urbanist|Public Sans|Work Sans|Albert Sans|Instrument Sans|Hanken Grotesk|Onest|Geologica|Red Hat Text|Be Vietnam Pro|Roboto|Open Sans|Host Grotesk",
    "elegant luxury fashion beauty wedding classy": "Playfair Display|Cormorant Garamond|Cormorant|Bodoni Moda|Italiana|Cinzel|Marcellus|Gilda Display|DM Serif Display|Instrument Serif|Forum|Great Vibes|Allura|Alex Brush|Parisienne|Poiret One|Josefin Sans|Tenor Sans|Libre Caslon Display|Bellefair",
    "editorial magazine literary book serious news": "Newsreader|Fraunces|Lora|Merriweather|EB Garamond|Libre Baskerville|Crimson Pro|Instrument Serif|Young Serif|Gloock|DM Serif Display|Playfair Display|Source Serif 4|Spectral|Libre Franklin|Bitter|Zilla Slab|IBM Plex Serif",
    "cinematic film trailer epic movie": "Cinzel|Trajan|Marcellus|Bebas Neue|Oswald|Anton|Cormorant Garamond|Forum|League Gothic|Montserrat|Josefin Sans|Italiana|Michroma|Saira Condensed|Limelight",
    "handwritten personal note casual diary": "Caveat|Kalam|Patrick Hand|Shadows Into Light|Indie Flower|Gloria Hallelujah|Reenie Beanie|Nothing You Could Do|Homemade Apple|Covered By Your Grace|Nanum Pen Script|Architects Daughter|Gochi Hand|Just Another Hand|Sue Ellen Francisco",
    "brush marker graffiti street urban": "Permanent Marker|Rock Salt|Knewave|Caveat Brush|Rubik Wet Paint|Sedgwick Ave Display|Finger Paint|Bangers|Kaushan Script|Yellowtail|Rubik Marker Hatch|Londrina Solid|Protest Revolution|Rubik Spray Paint",
    "script calligraphy signature romantic": "Dancing Script|Great Vibes|Sacramento|Satisfy|Allura|Alex Brush|Parisienne|Pacifico|Marck Script|Courgette|Tangerine|Pinyon Script|Mr Dafoe|Italianno|Herr Von Muellerhoff|Lobster",
    "retro seventies 70s groovy vintage": "Shrikhand|Righteous|Monoton|Lobster|Pacifico|Bungee Shade|Chonburi|Abril Fatface|Fascinate|Limelight|Bungee Inline|Rammetto One|Titan One|Oleo Script|Emilys Candy|Chango|Gasoek One",
    "eighties 80s synthwave neon arcade": "Monoton|Audiowide|Orbitron|Mr Dafoe|Press Start 2P|VT323|Tourney|Faster One|Bungee Shade|Tilt Neon|Neonderthaw|Sixtyfour|Megrim|Righteous",
    "pixel 8-bit video game retro computer terminal code": "Press Start 2P|VT323|Silkscreen|Pixelify Sans|DotGothic16|Sixtyfour|Jersey 10|Tiny5|Micro 5|Workbench|JetBrains Mono|Fira Code|Space Mono|IBM Plex Mono|Share Tech Mono",
    "cute playful kids fun bubbly friendly rounded": "Fredoka|Baloo 2|Lilita One|Luckiest Guy|Chewy|Titan One|Rubik Bubbles|Quicksand|Comfortaa|Nunito|Carter One|Sniglet|Bubblegum Sans|Modak|Grandstander|Coiny|DynaPuff|Varela Round",
    "comic cartoon superhero manga": "Bangers|Luckiest Guy|Comic Neue|Carter One|Knewave|Rammetto One|Lilita One|Boogaloo|Chewy|Shantell Sans|Bowlby One SC|Permanent Marker",
    "horror scary halloween creepy blood": "Creepster|Nosifer|Butcherman|Eater|Metal Mania|New Rocker|Rubik Wet Paint|Jolly Lodger|Frijole|Lacquer|Rubik Glitch|Griffy|Mystery Quest|UnifrakturMaguntia",
    "gothic medieval blackletter metal fantasy": "UnifrakturMaguntia|Pirata One|New Rocker|Metal Mania|Cinzel Decorative|MedievalSharp|Uncial Antiqua|Almendra|Grenze Gotisch|UnifrakturCook|Jacquard 24|Texturina|Metamorphous",
    "western cowboy saloon rustic wood": "Rye|Sancreek|Ewert|Smokum|Special Elite|Arbutus|Alfa Slab One|Holtwood One SC|Bevan|Diplomata",
    "art deco twenties gatsby jazz": "Poiret One|Limelight|Megrim|Monoton|Federo|Fascinate|Josefin Sans|Italiana|Gruppo|Forum|Cinzel Decorative",
    "glitch distorted cyberpunk broken": "Rubik Glitch|Climate Crisis|Rubik Dirt|Tourney|Sixtyfour|Share Tech Mono|Wallpoet|Nosifer|Rubik Broken Fax|Kablammo|Workbench|Chakra Petch",
    "typewriter old document crime detective": "Special Elite|Courier Prime|Cutive Mono|Kite One|Space Mono|Anonymous Pro|Cousine|Nanum Gothic Coding",
    "stencil military army industrial": "Stardos Stencil|Black Ops One|Allerta Stencil|Big Shoulders Stencil|Saira Stencil One|Wallpoet|Quantico|Emblema One|Sirin Stencil",
    "grunge distressed rough worn": "Rubik Dirt|Rock Salt|Special Elite|Rubik Wet Paint|Permanent Marker|Lacquer|Londrina Sketch|Cabin Sketch|Rubik Distressed|Protest Revolution",
    "condensed narrow tall subtitle sports numbers": "Bebas Neue|Oswald|Barlow Condensed|Saira Condensed|Saira Extra Condensed|League Gothic|Anton|Archivo Narrow|Fjalla One|Teko|Big Shoulders|Pathway Gothic One|Roboto Condensed|Sofia Sans Extra Condensed",
    "wide extended expanded": "Unbounded|Michroma|Syncopate|Encode Sans Expanded|Syne|Krona One|Dela Gothic One|Climate Crisis|Zen Dots|Wix Madefor Display",
    "quirky artistic experimental unusual": "Syne|Bricolage Grotesque|Climate Crisis|Rubik Glitch|Fascinate|Rampart One|Kablammo|Nabla|Honk|Foldit|Bungee Shade|Monoton|Megrim",
}


def moods() -> dict[str, str]:
    """family (lower case, letters and digits) -> mood words"""
    out: dict[str, list[str]] = {}
    for words, names in MOODS.items():
        for n in names.split("|"):
            out.setdefault("".join(ch for ch in n.lower() if ch.isalnum()), []).append(words)
    return {k: " ".join(v) for k, v in out.items()}
