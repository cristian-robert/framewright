"""Is this somebody's name? Asked of the language tools of macOS, for names that are on no list."""

from __future__ import annotations

import re
from functools import lru_cache
from typing import Any

FRAMES = ("My name is {}.", "I spoke with {} yesterday.", "{} sent you a message.", "{}")
UTF16 = "utf-16-le"


@lru_cache(1)
def _tagger() -> Any:
    try:
        import objc

        ns: dict[str, Any] = {}
        objc.loadBundle("NaturalLanguage", ns, bundle_path="/System/Library/Frameworks/NaturalLanguage.framework", scan_classes=False)
        return objc.lookUpClass("NLTagger")
    except Exception:  # not a Mac with these tools: names come from the list and the labels alone
        return None


@lru_cache(4000)
def person(words: str) -> bool:
    """Two or three capitalised words that read as a person in most sentences they are put into. Alone they say too little."""
    cls = _tagger()
    if cls is None:
        return False
    import objc

    votes = 0
    with objc.autorelease_pool():
        for f in FRAMES:
            s = f.format(words)
            at = f.index("{")
            k = cls.alloc().initWithTagSchemes_(["NameType"])
            k.setString_(s)
            k.setLanguage_range_("en", (0, len(s.encode(UTF16)) // 2))
            got = []
            for m in re.finditer(r"[^\W\d_]+", words):
                r = k.tagAtIndex_unit_scheme_tokenRange_(len(s[: at + m.start()].encode(UTF16)) // 2, 0, "NameType", None)
                got.append(str(r[0] if isinstance(r, tuple) else r) == "PersonalName")
            votes += bool(got) and all(got)
    return votes >= 3
