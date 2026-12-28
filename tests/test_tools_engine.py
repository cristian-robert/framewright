"""What the engine adds around media tools: ids instead of files, and a cache that never serves stale results."""

from __future__ import annotations

import numpy as np
import pytest

from framewright.ai import registry as reg
from framewright.ai.registry import P, Result
from framewright.core.errors import UserError
from framewright.core.model import Matte


@pytest.fixture
def probe_tool(monkeypatch):
    calls = []

    def fn(job, asset, p):
        calls.append(dict(p))
        return Result(data={"cuts": (job.analysis.get("scene_detect") or {}).get("cuts"), "p": {k: v for k, v in p.items() if isinstance(v, (str, dict))}})

    fn.__module__ = "framewright.ai.tools_basic"
    reg.tools()
    reg.tool("probe_tool", "video", "test only", {"mask": P(None, desc="m"), "track": P(None, desc="t")})(fn)
    yield calls
    reg.TOOLS.pop("probe_tool", None)


def test_cache_follows_earlier_analysis(run, engine, project, probe_tool):
    p, a, _ = project
    go = lambda **q: run("media_tool", project=p, tool="probe_tool", asset=a, params=q).data  # noqa: E731
    assert go()["cuts"] is None and go()["cuts"] is None and len(probe_tool) == 1  # reused
    f = engine.store(p).folder / "analysis" / a / "scene_detect.json"
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text('{"cuts": [1.0]}')
    assert go()["cuts"] == [1.0] and len(probe_tool) == 2  # the analysis it had read changed
    f.with_name("unrelated.json").write_text("{}")
    assert go()["cuts"] == [1.0] and len(probe_tool) == 2


def test_asset_and_track_ids_reach_tools(run, engine, project, probe_tool):
    p, a, b = project
    with engine.store(p).edit("t") as doc:
        doc.tracks_data["mt_1"] = {"t": [0, 1], "x": [0.1, 0.2], "y": [0.5, 0.5]}
    run("media_tool", project=p, tool="probe_tool", asset=a, params={"mask": b, "track": "mt_1"})
    assert probe_tool[-1]["mask"] == engine.store(p).doc.asset(b).path and probe_tool[-1]["track"]["x"] == [0.1, 0.2]
    with pytest.raises(UserError, match="motion track"):
        run("media_tool", project=p, tool="probe_tool", asset=a, params={"track": "mt_nope"})


def test_gray_matte_works_without_naming_a_mode(run, engine, project, tmp_path):
    from PIL import Image

    p, _, _ = project
    m = np.zeros((90, 160), np.uint8)
    m[:, 80:] = 255
    Image.fromarray(m).save(tmp_path / "m.png")
    mid = run("media_import", project=p, paths=[str(tmp_path / "m.png")]).data["assets"][0].split()[0]
    run("edit", project=p, ops=[{"op": "add", "color": "#FFFFFF", "duration": 2}, {"op": "matte", "clip": "$0", "by": mid}])
    f = engine.frames(engine.store(p).doc, None, [1.0], 160)[0][..., 0]
    assert Matte().mode == "auto" and f[45, 30] < 10 and f[45, 130] > 245


def test_numbers_are_accepted_for_audio_choices():
    from framewright.audio.registry import all_fx, apply_chain
    from framewright.core.anim import EvalCtx
    from framewright.core.model import AudioFx

    hit = next((s.id, k, o) for s in all_fx().values() for k, q in s.params.items() if q["type"] == "enum" for o in q["options"] if o.isdigit())
    x = np.random.default_rng(0).normal(0, 0.05, (4800, 2)).astype(np.float32)
    assert apply_chain(x, 48000, [AudioFx(type=hit[0], params={hit[1]: int(hit[2])})], EvalCtx(t=0)).shape == x.shape
