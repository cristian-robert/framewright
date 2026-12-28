"""The list of steps an agent writes for a recording, checked before anything starts."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, ValidationError

from ..core.errors import UserError
from ..core.model import explain

Do = Literal["open", "tap", "type", "scroll", "wait", "hover", "press", "select", "pause", "run", "shot"]
SAME = {"click": "tap", "goto": "open", "go": "open", "visit": "open", "wait_for": "wait", "fill": "type", "sleep": "pause", "key": "press", "choose": "select", "js": "run", "screenshot": "shot", "still": "shot", "photo": "shot"}
TARGET = ("text", "role", "name", "selector", "label", "placeholder", "testid", "in", "nth", "exact")
HOW = (
    'open {url}; tap {on, file}; type {into, text or secret}; scroll {to: text|"top"|"bottom"} or {by: px}; wait {for: text} or {gone: text}; hover {on}; press {key}; select {on, value}; pause {ms}; run {js}; shot {label, on, whole, transparent, boxes}. '
    'on/into/to/for: visible text, or {"role":"button","name":"Buy"}, {"selector":"#buy"}, {"testid":"buy"}, with "nth" and "in". Any step: label, film=false, optional=true, ms, timeout, note'
)


class Step(BaseModel):
    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    do: Do
    on: str | dict[str, Any] | None = None  # what is tapped, typed into, scrolled to or waited for
    gone: str | dict[str, Any] | None = None  # wait until this has left the screen
    url: str | None = None
    text: str | None = None  # what is typed
    secret: str | None = None  # environment variable with what is typed
    key: str | None = None
    value: str | None = None
    by: float | None = None
    ms: float | None = None  # pause: how long; scroll: one glide of this length; elsewhere: the rest after the step
    timeout: float = 12.0
    file: str | None = None
    js: str | None = None
    whole: bool = False  # shot: the whole page, not only what fits on the screen
    transparent: bool = False  # shot of an element: nothing behind it
    pad: float = 0.0  # shot of an element: room around it, in points
    boxes: dict[str, Any] = {}  # shot: more places to note, name: target
    label: str | None = None  # the name of this step in the log, the same in every take
    note: str | None = None  # text of this step in a step guide
    film: bool | None = None
    optional: bool = False

    @property
    def filmed(self) -> bool:
        return self.film is not False

    def target_name(self) -> str:
        return describe(self.on if self.on is not None else self.gone)

    def title(self) -> str:
        """Short name for the log: the given label, or what the step points at."""
        if self.label:
            return self.label
        if self.do == "open":
            return (self.url or "").split("?")[0].split("#")[0]
        if self.do == "press":
            return self.key or ""
        if self.do == "scroll" and self.on is None:
            return f"{self.by:+.0f} px"
        return self.target_name()


def describe(on: str | dict[str, Any] | None) -> str:
    if on is None:
        return ""
    if isinstance(on, str):
        return on
    return str(next((on[k] for k in ("name", "text", "label", "placeholder", "testid", "selector", "role") if on.get(k)), ""))


def parse(steps: Any) -> list[Step]:
    """Steps from a list, a JSON text or a .json file; wrong ones are named with their number."""
    if isinstance(steps, str):
        f = Path(steps).expanduser()
        if steps.lstrip()[:1] not in "[{" and not f.exists():
            raise UserError(f"No steps file {steps}", "Give the steps as a list, or the path of a .json file with one")
        try:
            steps = json.loads(steps if steps.lstrip()[:1] in "[{" else f.read_text())
        except (json.JSONDecodeError, UnicodeDecodeError) as e:
            raise UserError(f"The steps are not valid JSON: {e}") from None
    if isinstance(steps, dict) and "steps" in steps:
        steps = steps["steps"]
    if not isinstance(steps, list) or not steps:
        raise UserError("steps is empty", HOW)
    out = []
    for i, raw in enumerate(steps):
        if not isinstance(raw, dict):
            raise UserError(f"step {i} is not an object: {raw!r}", HOW)
        out.append(_one(i, raw))
    if out[0].do != "open":
        raise UserError("The first step must open a page", 'Start with {"do":"open","url":"https://..."}')
    for st in out:
        if st.film is None and st is out[0]:
            st.film = False  # the film starts on the finished page, not on a blank one
    names: dict[str, int] = {}
    for i, st in enumerate(out):
        if st.do == "shot":
            st.label = st.label or describe(st.on) or ("page" if st.whole else f"shot {len(names) + 1}")
            if st.label.casefold() in names:
                raise UserError(f"steps {names[st.label.casefold()]} and {i} are both the shot {st.label!r}", "Give every shot its own label")
            names[st.label.casefold()] = i
    return out


WORD = re.compile(r"\{\{\s*([\w.-]+)\s*\}\}")


def worded(x: Any, words: dict[str, str], code: bool = False) -> Any:
    """{{name}} in any text is replaced by the word of this language, so one list of steps serves them all."""
    if isinstance(x, str):

        def one(m: re.Match[str]) -> str:
            if m[1] not in words:
                if code:  # a script may use the same braces for itself
                    return m[0]
                raise UserError(f"No word {m[1]!r} for {words.get('locale') or 'this language'}", f"Known: {', '.join(words)}. Give options.words={{\"{words.get('lang') or 'en'}\": {{\"{m[1]}\": \"...\"}}}}")
            return str(words[m[1]])

        return WORD.sub(one, x)
    if isinstance(x, dict):
        return {k: worded(v, words, code or k in ("js", "script", "each_frame")) for k, v in x.items()}
    return [worded(v, words, code) for v in x] if isinstance(x, list) else x


def _one(i: int, raw: dict[str, Any]) -> Step:
    d = dict(raw)
    if "do" not in d and len(d) == 1:  # {"tap": "Buy"}
        k, v = next(iter(d.items()))
        d = {"do": k, **({"url": v} if k in ("open", "goto") else {"ms": v} if k in ("pause", "sleep") else {"key": v} if k == "press" else {"on": v})}
    d["do"] = SAME.get(str(d.get("do")), d.get("do"))
    do = d["do"]
    for other in ("into", "to", "for", "target"):
        if other in d and "on" not in d:
            d["on"] = d.pop(other)
    if "by_text" in d:
        d["on"] = d.pop("by_text")
    if "on" not in d and do in ("tap", "hover", "scroll", "wait", "select", "shot"):  # the parts of a target written straight into the step
        near = {k: d.pop(k) for k in TARGET if k in d and k != "label"}
        if near:
            d["on"] = near["text"] if set(near) == {"text"} else near
    elif "on" not in d and do == "type":
        near = {k: d.pop(k) for k in TARGET if k in d and k not in ("label", "text")}
        if near:
            d["on"] = near
    if isinstance(d.get("on"), dict) and (bad := set(d["on"]) - set(TARGET)):
        raise UserError(f"step {i} ({do}): a target has no {', '.join(sorted(bad))}", HOW)
    try:
        s = Step.model_validate(d)
    except ValidationError as e:
        raise UserError(f"step {i} ({do}): {explain(e)}", HOW) from None
    need = {
        "open": s.url, "tap": s.on, "hover": s.on, "type": s.text is not None or s.secret, "press": s.key, "select": s.on and s.value is not None,
        "scroll": s.on is not None or s.by is not None, "wait": s.on is not None or s.gone is not None, "pause": s.ms, "run": s.js, "shot": True,
    }[s.do]  # fmt: skip
    if not need:
        raise UserError(f"step {i} ({s.do}) is not complete", HOW)
    if s.text is not None and s.secret:
        raise UserError(f"step {i} (type) has both text and secret", "secret is the name of an environment variable with the text")
    if s.do != "shot" and (s.whole or s.transparent or s.pad or s.boxes):
        raise UserError(f"step {i} ({s.do}): whole, transparent, pad and boxes belong to a shot", HOW)
    if s.transparent and s.on is None:
        raise UserError(f"step {i} (shot): transparent needs an element", 'For example {"do":"shot","on":{"selector":".card"},"transparent":true}')
    if s.whole and s.on is not None:
        raise UserError(f"step {i} (shot) asks for the whole page and for one element", "Make two shots of it")
    for name, t in s.boxes.items():
        if not isinstance(t, (str, dict)) or (isinstance(t, dict) and set(t) - set(TARGET)):
            raise UserError(f"step {i} (shot): box {name!r} has no usable target", HOW)
    if s.file and not Path(s.file).expanduser().is_file():
        raise UserError(f"step {i} ({s.do}): no file {s.file}")
    if s.url and "://" not in s.url:
        p = Path(s.url).expanduser()
        s.url = p.resolve().as_uri() if p.exists() else ("http://" if s.url.split("/")[0].split(":")[0] in ("localhost", "127.0.0.1") else "https://") + s.url
    return s
