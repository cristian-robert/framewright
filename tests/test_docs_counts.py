"""The numbers in docs/features.md are the numbers of the program."""

from __future__ import annotations

import re
from pathlib import Path

DOC = Path(__file__).resolve().parents[1] / "docs/features.md"


def test_counts_in_the_feature_list(run):
    from framewright.photo.presets import PRESETS as RECIPES
    from framewright.photo import oneshot  # noqa: F401 - registers the steps
    from framewright.photo.schema import STEPS
    from framewright.render.compositor import BLEND
    from framewright.server.tools import TOOLS

    s = DOC.read_text()

    def total(kind):
        return run("catalog", kind=kind).data["total"]

    want = {
        r"(\d+) effects with [\d,]+ presets: colour": total("effects"), r"\| (\d+) \(172 own": total("transitions"), r"overlays \| (\d+)": total("generators"), r"(\d+) blend modes": len(BLEND), r"(\d+) designed title": total("titles"),
        r"(\d+) word-timed caption styles": total("caption_styles"), r"(\d+) animation presets": total("animations"), r"(\d+) looks": total("luts"), r"(\d+) export presets": total("export_presets"), r"(\d+) one-shot steps": len(STEPS),
        r"(\d+) video styles": total("video_styles"), r"and (\d+) recipes": len(RECIPES), r"\*\*(\d+) tools, not hundreds": len(TOOLS), r"; (\d+) effects with \d+ presets, VST3": total("audio_effects"),
    }  # fmt: skip
    wrong = {}
    for pat, n in want.items():
        m = re.search(pat, s)
        assert m, f"docs/features.md no longer says {pat!r}"
        if int(m.group(1).replace(",", "")) != n:
            wrong[pat] = f"says {m.group(1)}, the program has {n}"
    assert not wrong, wrong
