"""An agent that knows the job but none of our names finds the recipe, and the operations, without reading much."""

import re

import pytest

from framewright.core.errors import UserError
from framewright.ops.registry import all_ops
from framewright.server import guide

JOBS = {
    "ugc promo with an ai generated person": "AI CLIP", "make a promo from this Muse clip": "AI CLIP", "app store": "APP STORE", "app store preview video and the store screenshots for my iPhone app": "APP STORE", "Google Play listing": "APP STORE", "carousel": "CAROUSEL", "6 slides for LinkedIn from this text, plus the PDF": "CAROUSEL",
    "trailer": "GAME TRAILER", "game trailer, 30 seconds, cut to the music": "GAME TRAILER", "client feedback": "CLIENT CHANGES", "the client says the logo is too small and the music is too loud": "CLIENT CHANGES", "before after": "BEFORE / AFTER",
    "before/after video of our website redesign": "BEFORE / AFTER", "weekly numbers": "WEEKLY NUMBERS", "weekly update video with the numbers from this CSV, animated charts": "WEEKLY NUMBERS", "ad in all formats": "AD IN ALL",
    "turn this 40 minute call into 5 shorts with captions": "LONG VIDEO", "podcast": "PODCAST", "app demo": "APP DEMO", "thumbnail": "THUMBNAIL", "slideshow": "SLIDESHOW", "tutorial": "SCREEN RECORDING TUTORIAL",
    "make me a promo video": "PRODUCT PROMO", "reclamă pentru produsul meu": "PRODUCT PROMO", "fă-mi un clip de promovare": "PRODUCT PROMO", "reel from this recording": "TALKING HEAD", "un reel din filmarea asta": "TALKING HEAD",
    "make a short promo from this clip": "TALKING HEAD", "fă un carusel": "CAROUSEL",
    "genereaza un clip": "make", "generează un video": "make", "generate a video": "make", "make a video": "make", "what can you make": "make", "ce poți să generezi": "make",
    "video from my voiceover": "style:glass", "video cu vocea mea": "style:glass", "i have a voice memo, make a video": "style:glass",
    "make it look expensive": "styles", "să arate scump": "styles", "make it look professional": "styles",
}  # fmt: skip


def test_a_job_in_plain_words_leads_to_its_recipe():
    wrong = {q: guide.find(q)[:2] for q, want in JOBS.items() if not guide.find(q) or not guide.find(q)[0].startswith(want)}
    assert not wrong, wrong
    assert guide.get("app store").startswith("APP STORE") and 'store(what="screenshots"' in guide.get("app store")


def test_a_page_opens_for_a_request_as_a_recipe_does(run):
    assert guide.get("generează un clip").startswith("WHAT CAN BE MADE") and guide.get("make it look expensive").startswith("VIDEO STYLES")
    assert guide.get("video from my voiceover").startswith("STYLE GLASS") and guide.get("make me a promo video").startswith("PRODUCT PROMO")
    assert run("catalog", query="genereaza un clip").data["found"]["recipes"][0] == 'help("make")'


def test_what_nobody_has_a_recipe_for_gives_the_list():
    with pytest.raises(UserError, match="CAROUSEL"):
        guide.get("quantum entanglement")
    assert guide.get("text").startswith("TEXT CLIPS") and guide.get("trim").startswith("trim(")  # topics and operations come before recipes


def test_every_recipe_is_named_and_short():
    names = guide.recipes()
    assert all(n in guide.get("recipes") for n in names) and not [n for n, t in names.items() if len(t) > 1400]
    assert not [k for k in guide.ALSO if not any(n.startswith(k) for n in names)]


def test_operations_by_task_are_complete_and_cheap():
    short, full = guide.get("ops"), guide.get("ops full")
    assert not [o for o in all_ops() if not re.search(rf"\b{o}\b", short)] and not [o for o in all_ops() if f"- {o}(" not in full]
    assert len(short) < 3500 < len(full)


def test_descriptions_are_whole_sentences():
    from framewright.server.tools import TOOLS

    assert guide.sentence("One line that\ngoes on here. Then more.") == "One line that goes on here"
    assert guide.sentence('Formats: 16:9, e.g. 1.5 or "a.b". Next') == 'Formats: 16:9, e.g. 1.5 or "a.b"'
    for t in TOOLS.values():
        s = guide.sentence(t.doc)
        assert " ".join(t.doc.split()).startswith(s) and s.count("(") == s.count(")"), s


def test_the_catalogue_leads_to_recipes_and_drops_chance_hits(run):
    r = run("catalog", query="app store").data["found"]
    assert r["recipes"][0].startswith('help("APP STORE') and "clapperboard" not in str(r) and "shear" not in str(r)
    assert "before_after" in str(run("catalog", query="before after").data["found"])
    assert "gaussian_blur" in str(run("catalog", query="blur", kind="effects").data)
