"""How written text is read aloud, in Romanian and English."""

from __future__ import annotations

import pytest

from framewright.ai._speech_spoken import book, other_reading, ro_int, say, speakable
from framewright.core.errors import UserError

RO = [
    ("23.225", "douăzeci și trei de mii două sute douăzeci și cinci"),
    ("39.000+", "peste treizeci și nouă de mii"),
    ("39.000+ teste", "peste treizeci și nouă de mii de teste"),
    ("Peste 39.000 de teste de backend.", "Peste treizeci și nouă de mii de teste de backend."),
    ("1.299,99 lei", "o mie două sute nouăzeci și nouă de lei și nouăzeci și nouă de bani"),
    ("19 lei, 20 lei, 101 lei, 1 leu, 2 lei", "nouăsprezece lei, douăzeci de lei, o sută unu lei, un leu, doi lei"),
    ("100 de lei", "o sută de lei"),
    ("9,99 €/lună", "nouă euro și nouăzeci și nouă de cenți pe lună"),
    ("€5", "cinci euro"),
    ("10k lei", "zece mii de lei"),
    ("1,5 mil. euro", "unu virgulă cinci milioane de euro"),
    ("$12", "doisprezece dolari"),
    ("0,50 lei", "cincizeci de bani"),
    ("-20% azi", "minus douăzeci la sută azi"),
    ("3,5%", "trei virgulă cinci la sută"),
    ("100% gratuit", "sută la sută gratuit"),
    ("nota 4,9", "nota patru virgulă nouă"),
    ("3,05", "trei virgulă zero cinci"),
    ("iOS 18.2", "iOS optsprezece punct doi"),
    ("versiunea 2.0.1", "versiunea doi punct zero punct unu"),
    ("24.12.2026", "douăzeci și patru decembrie două mii douăzeci și șase"),
    ("1 ianuarie 2027", "întâi ianuarie două mii douăzeci și șapte"),
    ("2026-12-24", "douăzeci și patru decembrie două mii douăzeci și șase"),
    ("pe 24.12", "pe douăzeci și patru decembrie"),
    ("la 18:30", "la optsprezece și treizeci"),
    ("ora 9:05", "ora nouă și cinci"),
    ("ora 12", "ora douăsprezece"),
    ("între orele 10 și 22", "între orele zece și douăzeci și două"),
    ("orele 9-17", "orele nouă până la șaptesprezece"),
    ("24/7", "douăzeci și patru din șapte"),
    ("2 aplicații, 12 clienți, 12 mașini", "două aplicații, doisprezece clienți, douăsprezece mașini"),
    ("1 aplicație și 1 telefon", "o aplicație și un telefon"),
    ("în 30 zile", "în treizeci de zile"),
    ("5-10 minute", "cinci până la zece minute"),
    ("5 kg, 1 kg, 2 h, 128 GB", "cinci kilograme, un kilogram, două ore, o sută douăzeci și opt de gigabaiți"),
    ("120 km/h", "o sută douăzeci de kilometri pe oră"),
    ("al 3-lea an, a 2-a zi", "al treilea an, a doua zi"),
    ("nr. 1", "numărul unu"),
    ("0721 234 567", "zero șapte doi unu, doi trei patru, cinci șase șapte"),
    ("+40 721 234 567", "plus patru zero, șapte doi unu, doi trei patru, cinci șase șapte"),
    ("https://www.exemplu.ro/preturi", "exemplu punct ro slash preturi"),
    ("contact@exemplu.ro.", "contact arond exemplu punct ro."),
    ("AI-ul tău, un API și TVA prin SMS", "AI-ul tău, un API și te-ve-a prin es-em-es"),  # said in English, and the Romanian way
    ("un DJ, ID-ul și un BMW", "un DJ, ID-ul și un be-em-ve"),
    ("filmat în 4K, nu 10k", "filmat în patru ca, nu zece mii"),
    ("ACUM GRATIS", "ACUM GRATIS"),
    ("website-ul, update-uri și Black Friday", "website-ul, update-uri și Black Friday"),
    ("Pâine & lapte", "Pâine și lapte"),
    ("în 2026 lansăm", "în două mii douăzeci și șase lansăm"),
    ("1.000.000 de descărcări", "un milion de descărcări"),
    ("2.000.000 de oameni", "două milioane de oameni"),
]
EN = [
    ("23,225 tests", "twenty-three thousand two hundred twenty-five tests"),
    ("39,000+ users", "more than thirty-nine thousand users"),
    ("$1,299.99", "one thousand two hundred ninety-nine dollars and ninety-nine cents"),
    ("$5M raised", "five million dollars raised"),
    ("€9.99/month", "nine euros and ninety-nine cents a month"),
    ("1.299,99 lei", "one thousand two hundred ninety-nine lei and ninety-nine bani"),
    ("50% off", "fifty percent off"),
    ("12/24/2026", "December twenty-fourth, twenty twenty-six"),
    ("24.12.2026", "December twenty-fourth, twenty twenty-six"),
    ("December 24, 2026", "December twenty-fourth twenty twenty-six"),
    ("6:30 pm, 9 am, 18:05", "six thirty P M, nine A M, eighteen oh five"),
    ("Ends at 6:30 PM.", "Ends at six thirty P M."),
    ("at 7 p.m. sharp", "at seven P M sharp"),
    ("in 2026", "in twenty twenty-six"),
    ("since 2005", "since two thousand five"),
    ("the 1st, 2nd and 21st", "the first, second and twenty-first"),
    ("rated 4.9", "rated four point nine"),
    ("5 kg and 1 kg", "five kilograms and one kilogram"),
    ("10-20 minutes", "ten to twenty minutes"),
    ("24/7 support", "twenty-four seven support"),
    ("bluefoxship.com", "bluefoxship dot com"),
    ("hi@example.com", "hi at example dot com"),
    ("iOS and SMS", "eye oh ess and S M S"),
    ("#1 app", "number one app"),
]


@pytest.mark.parametrize(("written", "spoken"), RO)
def test_romanian(written, spoken):
    assert say(written, "ro") == spoken


@pytest.mark.parametrize(("written", "spoken"), EN)
def test_english(written, spoken):
    assert say(written, "en") == spoken


def test_romanian_numbers_agree():
    assert ro_int(21, "f") == "douăzeci și una" and ro_int(22, "f") == "douăzeci și două" and ro_int(22) == "douăzeci și doi"
    assert ro_int(2_100_019) == "două milioane o sută de mii nouăsprezece"
    assert ro_int(1000) == "o mie" and ro_int(21_000) == "douăzeci și una de mii" and ro_int(200) == "două sute"


@pytest.mark.parametrize("text", [w for w, _ in RO] + ["Oferta e 1.299,99 lei pe 24.12.2026, la 18:30, pe www.exemplu.ro!"])
def test_every_written_word_keeps_its_own_part(text):
    got = speakable(text, "ro")
    assert [s.text for s in got] == text.split()
    assert " ".join(s.say for s in got if s.say) == say(text, "ro")
    assert not any("\x1f" in s.say for s in got)


def test_money_is_split_between_number_and_currency():
    got = {s.text: s.say for s in speakable("Doar 1.299,99 lei azi", "ro")}
    assert got["1.299,99"] == "o mie două sute nouăzeci și nouă" and got["lei"] == "de lei și nouăzeci și nouă de bani"


def test_the_own_list_wins_and_keeps_endings():
    mine = book({"plyro": "pliro", "bluefoxship": "blu fox șip", "ro": {"API": "a-pe-i"}, "en": {"plyro": "plee roh"}}, "ro")
    assert mine == {"plyro": "pliro", "bluefoxship": "blu fox șip", "API": "a-pe-i"}
    assert say("Plyro-ul are un API pe bluefoxship.com.", "ro", mine) == "pliro-ul are un a-pe-i pe blu fox șip punct com."
    assert [s.text for s in speakable("Plyro, azi", "ro", mine)] == ["Plyro,", "azi"]
    assert book({"plyro": "pliro", "en": {"plyro": "plee roh"}}, "en-GB") == {"plyro": "plee roh"}
    assert say("It's plyro's day", "en", {"plyro": "plee roh"}) == "It's plee roh's day"
    two = speakable("Blue Fox Ship testează", "ro", {"blue fox ship": "blu fox șip"})
    assert [s.say for s in two] == ["blu", "fox", "șip", "testează"]
    assert say("plyrom", "ro", mine) == "plyrom"
    assert say("Scriem în Node.js", "ro", {"node": "noud"}) == "Scriem în noud.js"


def test_numbers_can_be_left_to_the_voice():
    light = lambda t, lang, own=None: " ".join(x.say for x in speakable(t, lang, own, full=False))
    assert light("Costă $1,299.99 on 12/24/2026, SMS or API.", "en") == "Costă $1,299.99 on 12/24/2026, SMS or API."
    assert light("See bluefoxship.com and x.com", "en", {"bluefoxship": "blue fox ship"}) == "See blue fox ship dot com and x.com"
    assert light("Plyro kostet 5 €", "de", {"plyro": "plihro"}) == "plihro kostet 5 €"


def test_another_reading_to_propose():
    assert other_reading("dashboard,", "dashboard,", "ro") == "deșbord,"
    assert other_reading("SMS-uri", "SMS-uri", "ro") == "es-em-es-uri"
    assert other_reading("Update", "apdeit", "ro") == "Update"
    assert other_reading("casa", "casa", "ro") is None and other_reading("dashboard", "dashboard", "en") is None


def test_lists_as_text_and_mistakes():
    assert book("plyro = pliro\nAI -> ei-ai", "ro") == {"plyro": "pliro", "AI": "ei-ai"}
    assert book(None, "ro") == {}
    with pytest.raises(UserError, match="could not read"):
        book("plyro", "ro")
    with pytest.raises(UserError, match="must map"):
        book(["plyro"], "ro")
    with pytest.raises(UserError, match="must be text"):
        book({"plyro": 3}, "ro")


def test_other_languages_only_use_the_list():
    assert say("Das kostet 1.299 Euro", "de") == "Das kostet 1.299 Euro"
    assert say("plyro kostet 5 Euro", "de", {"plyro": "plihro"}) == "plihro kostet 5 Euro"
