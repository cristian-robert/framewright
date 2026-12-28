"""Everything the guide, the skill and the hints tell an agent to use must exist and validate."""

from __future__ import annotations

import json
import re
from pathlib import Path

from framewright.ai.registry import tools as media_tools
from framewright.ops.registry import all_ops
from framewright.server import guide
from framewright.server.tools import TOOLS

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src" / "framewright"


def texts() -> dict[str, str]:
    out = {str(p.relative_to(ROOT)): p.read_text() for p in SRC.rglob("*.py")}
    out["SKILL.md"] = (ROOT / "skills" / "framewright" / "SKILL.md").read_text()
    out["README.md"] = (ROOT / "README.md").read_text()
    return out


def objects(s: str):
    """Every {"op": ...} example, balanced braces, that is complete JSON."""
    for m in re.finditer(r'\{\s*"op"\s*:', s):
        depth = 0
        for i in range(m.start(), min(len(s), m.start() + 4000)):
            depth += (s[i] == "{") - (s[i] == "}")
            if depth == 0:
                try:
                    yield json.loads(s[m.start() : i + 1])
                except json.JSONDecodeError:
                    pass
                break


def test_ops_named_in_prose_exist():
    ops, bad = set(all_ops()), []
    for f, s in texts().items():
        for m in re.finditer(r"\bops? ([a-z]+(?:_[a-z]+)*)\b", s):
            w = m.group(1)
            if ("_" in w or f.endswith("qa.py")) and w not in ops and not f.endswith("render/registry.py"):  # shader inputs have an "op" of their own
                bad.append((f, w))
        if not f.endswith("render/registry.py"):
            bad += [(f, m.group(1)) for m in re.finditer(r'"op"\s*:\s*"([a-z_]+)"', s) if m.group(1) not in ops]
    assert not bad, bad


def test_media_tools_named_in_prose_exist():
    names, bad = set(media_tools()), []
    for f, s in texts().items():
        for m in re.finditer(r"media_tool[s]? ([a-z]+(?:_[a-z]+)+)\b", s):
            if m.group(1) not in names:
                bad.append((f, m.group(1)))
    assert not bad, bad


def test_library_ids_in_examples_exist():
    from framewright.audio.registry import all_fx
    from framewright.audio.sfx import SFX
    from framewright.library.captions import STYLES
    from framewright.library.luts import listing as luts
    from framewright.library.titles import listing as titles
    from framewright.render.registry import registry

    r = registry()
    look = {x["id"] for x in luts()}
    title = {x["id"] for x in titles()}
    bad = []
    seen = 0
    for f, s in texts().items():
        for o in objects(s):
            seen += 1
            k = o["op"]
            checks = {
                "add_effect": ("effect", r.effects), "transition": ("type", r.transitions), "sound": ("name", SFX), "look": ("name", look),
                "title": ("template", title), "captions": ("style", STYLES), "add_audio_effect": ("effect", all_fx()),
            }  # fmt: skip
            if k in checks and isinstance(o.get(checks[k][0]), str) and re.fullmatch(r"[\w:-]+", o[checks[k][0]]) and o[checks[k][0]] not in checks[k][1]:
                bad.append((f, k, o[checks[k][0]]))
    assert seen > 10
    assert not bad, bad


def test_tools_named_with_calls_exist():
    names = set(TOOLS) if isinstance(TOOLS, dict) else {t.name for t in TOOLS}
    guide_text = "\n".join(v for v in vars(guide).values() if isinstance(v, str)) + "\n".join(str(v) for d in vars(guide).values() if isinstance(d, dict) for v in d.values())
    called = set(re.findall(r"\b((?:project|media|export|view|listen|check|catalog|help|jobs|photo|interchange|quick)[a-z_]*)\(", guide_text))
    assert called and not called - names, called - names
