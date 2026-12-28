"""Pictures of a project's media come out of media/shown.py, where private places are covered. Whatever opens a media file in another way is
listed here with the reason why nothing private gets out of it. A new line needs such a reason, not just an entry."""

import ast
import re
from pathlib import Path

import framewright

ROOT = Path(framewright.__file__).parent
CALLS = {"load_image", "load_photo", "VideoReader", "ReaderPool", "imread", "VideoCapture", "render_svg", "read_bytes", "copyfile", "copy2", "copytree", "as_uri", "symlink_to", "hardlink_to", "FileResponse"}
OPEN = {"Image", "av", "PSDImage", "rawpy", "tifffile", "_pil()"}  # with .open()

FILES = {  # these never see a project: they work on a path they are given, or on files that Framewright brought along or has just made
    "capture/android.py": "the recording that has just been made", "capture/ios.py": "the recording that has just been made", "capture/mac.py": "the recording that has just been made",
    "capture/gate.py": "answers for a page while it is filmed", "capture/web.py": "a page while it is filmed", "capture/page.py": "pictures of a web page while they are fetched", "capture/setup.py": "files a test page answers with", "capture/steps.py": "the address of a page",
    "capture/stills.py": "a still while it is taken", "capture/timeline.py": "the recording that has just been made",
    "core/keys.py": "the security program's -i", "core/store.py": "the project's own history", "dev/sheet.py": "a tool for building Framewright, reads the files it is given",
    "library/chart_data.py": "tables of numbers", "media/decode.py": "the decoder itself", "media/icc.py": "colour profiles", "media/images.py": "the loader itself", "media/probe.py": "size and kind of a file",
    "media/shown.py": "the gateway",
    "photo/compose.py": "layers and logos of a photo call, named by path", "photo/cull.py": "sorts photos in folders, named by path", "photo/files.py": "opens the photo of a photo call, named by path",
    "photo/geometry.py": "a picture made from the present state of the photo", "photo/metadata.py": "what a file says about itself", "photo/recipes.py": "saved recipes",
    "photo/retouch.py": "a picture made from the present state of the photo", "photo/see.py": "a picture made from the present state of the photo, and masks",
    "render/landing.py": "a film that was exported here", "render/loops.py": "a loop that was exported here", "render/lottie.py": "animation files and fonts, which cannot have covers", "render/shapes.py": "draws the drawing it is given",
    "server/quick.py": "works on files named by path, without a project; it warns when a project covers something in one of them",
    "server/style_demo.py": "pictures that came with Framewright, and the small films it has just made of them",
    "stills/board.py": "sheets that were made here", "stills/files.py": "sheets that were made here", "stills/icons.py": "a logo named by path", "stills/inspect.py": "looks at finished files", "ai/_vision_fill.py": "its own files between two passes",
    "ai/_vision_models.py": "a program's -i while a model is unpacked", "ai/_vision_io.py": "Source, which draws the covers into every frame it hands out, see test_a_source_wants_a_covered_file",
}  # fmt: skip

PLACES = {  # module function: why
    "ai/_vision_private.py read_all": "the search for private places", "ai/_vision_private.py reading": "the search for private places, and the stamp of its own code",
    "ai/tools_basic.py quality_check": "measures black, frozen and blurred stretches, returns times",
    "ai/tools_enhance.py deinterlace": "reads file(asset), which has the covers drawn in",
    "ai/tools_enhance.py inpaint": "a mask",
    "ai/tools_textswap.py _clean": "its own results, made from covered frames",
    "audio/source.py load": "the sound",
    "capture/run.py _reading": "the address of a page", "capture/run.py _mac": "the address of a page", "capture/run.py pictures": "pictures of a guide that was just written with covers",
    "interchange/bundle.py _beside": "a covered copy", "interchange/bundle.py _trim": "gets the covered copy when there are covers", "interchange/bundle.py _same_pictures": "compares two copies, returns yes or no", "interchange/bundle.py unpack": "fonts that are installed",
    "interchange/dispatch.py parse_xml": "a timeline file", "interchange/fcpxml.py Writer.asset": "clips with covers were rendered before, see dispatch.hidden",
    "interchange/languages.py Walk._html": "the folder of a page, for its own files", "interchange/otio_io.py Writer.reference": "clips with covers were rendered before, see dispatch.hidden", "interchange/psd.py import_psd": "layers that are being imported",
    "media/small.py _make": "a smaller file for the renderer only, which draws the covers itself",
    "ops/_screen.py _scan": "looks for changes, returns times and boxes", "ops/marks.py trail": "follows an element, returns where it goes",
    "ops/private.py search": "the search for private places", "ops/qr.py _make": "the code that was just drawn, to read it back",

    "render/compositor.py Renderer.__init__": "decoders for video() and frame_of(), which start with shown()", "render/compositor.py Renderer.drawing": "a drawing that came through shown(), its covers are drawn over it", "render/export.py _code_stamp": "the stamp of its own code",
    "render/export.py ChunkEncoder.__init__": "frames that were rendered with covers", "render/export.py _export": "parts that were rendered with covers, and the sound", "render/export.py _subs": "subtitles",
    "render/export.py picture_differs": "a film that was exported here", "render/html.py _capture": "the page itself; its pictures are swapped for covered ones on the way in",
    "render/scene3d.py bake": "gets covered files from render/html.py", "render/scene3d.py serve": "gets covered files from render/html.py",
    "server/daemon.py create_app": "exports and previews; previews are deleted when something new is covered",
    "server/engine.py Engine.run_tool": "tools that say why they read without covers", "server/engine.py _tool_code": "the stamp of its own code", "server/pointing.py last_change": "the project's own history",
    "server/tools.py media_import": "fonts that are installed", "server/tools.py _vpx_alpha": "converts a file while it is imported", "server/tools.py _with_pictures": "pictures a tool made for the reply, from covered frames", "stills/store.py _finish": "sheets that were made here",
}  # fmt: skip

TOOLS = {  # media tools that read without covers: none of them may return a picture or words from it
    "hide_private": "finds the places", "scene_detect": "times", "quality_check": "times and numbers", "detect_faces": "boxes and times", "track": "boxes", "active_speaker": "times and boxes", "reframe_path": "a path",
}  # fmt: skip


def takes_bare(text: str) -> bool:
    """Whether bare() in this file is the one of the gateway."""
    return re.search(r"media\.shown import [^\n]*\bbare\b", text) is not None


def doors(tree: ast.AST) -> list[tuple[str, str, int]]:
    """(function or class it is in, what is called, line)"""
    out: list[tuple[str, str, int]] = []

    def walk(n: ast.AST, where: str) -> None:
        for c in ast.iter_child_nodes(n):
            w = where
            if isinstance(c, ast.ClassDef) or isinstance(c, ast.FunctionDef | ast.AsyncFunctionDef) and (not where or where.endswith(".")):
                w = where + c.name + ("." if isinstance(c, ast.ClassDef) else "")
            if isinstance(c, ast.Call):
                f = c.func
                name = f.attr if isinstance(f, ast.Attribute) else f.id if isinstance(f, ast.Name) else ""
                on = ast.unparse(f.value) if isinstance(f, ast.Attribute) else ""
                if name in CALLS or name == "bare" or name == "open" and on in OPEN or name == "copy" and on == "shutil":
                    out.append((w, name, c.lineno))
            if isinstance(c, ast.Constant) and c.value == "-i":
                out.append((w, "ffmpeg -i", c.lineno))
            walk(c, w)

    walk(tree, "")
    return out


def test_nothing_else_opens_media():
    seen: set[str] = set()
    new = []
    for f in sorted(ROOT.rglob("*.py")):
        rel = str(f.relative_to(ROOT))
        text = f.read_text()
        found = [q for q in doors(ast.parse(text)) if q[1] != "bare" or takes_bare(text)]
        if rel in FILES and found:
            seen.add(rel)
            assert not re.search(r"\bdoc\.assets\b|\.asset\(", text) or rel == "media/shown.py", f"{rel} works with a project now: list its functions one by one"
            continue
        for where, what, line in found:
            if f"{rel} {where}" in PLACES:
                seen.add(f"{rel} {where}")
            else:
                new.append(f"{rel}:{line} {where}: {what}")
    assert not new, "Read media through media/shown.py (shown, picture, Film, file). If nothing private can get out here, say why in this file:\n" + "\n".join(new)
    gone = (set(FILES) | set(PLACES)) - seen
    assert not gone, f"No longer needed here: {sorted(gone)}"


def test_every_bare_read_says_why():
    for f in ROOT.rglob("*.py"):
        for n in ast.walk(ast.parse(f.read_text())) if takes_bare(f.read_text()) else []:
            if isinstance(n, ast.Call) and (n.func.id if isinstance(n.func, ast.Name) else "") == "bare" and f.name != "engine.py":
                assert len(n.args) == 2 and isinstance(n.args[1], ast.Constant) and len(str(n.args[1].value)) > 5, f"{f.name}:{n.lineno}"


def test_tools_without_covers_are_known():
    from framewright.ai.registry import tools

    assert {t.id for t in tools().values() if t.bare} == set(TOOLS)


def test_a_source_wants_a_covered_file(tmp_path):
    import numpy as np
    import pytest
    from PIL import Image

    from framewright.ai._vision_io import Source
    from framewright.media.probe import probe
    from framewright.media.shown import Film, file, picture

    Image.fromarray(np.zeros((40, 40, 3), np.uint8)).save(tmp_path / "a.png")
    a = probe(tmp_path / "a.png")
    for way in (Source, picture, Film, file):
        with pytest.raises(TypeError, match="media.shown"):
            way(a)
