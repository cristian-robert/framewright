"""Offline translation with TranslateGemma 4B on MLX, keeping subtitle timing."""

from __future__ import annotations

import itertools
import re
from collections.abc import Callable
from typing import Any

from ..core.errors import UserError
from . import _speech_models as models
from ._speech_text import spread

LANGS = {
    "ar": "Arabic", "bg": "Bulgarian", "bn": "Bengali", "ca": "Catalan", "cs": "Czech", "da": "Danish", "de": "German", "el": "Greek", "en": "English", "es": "Spanish", "et": "Estonian", "fa": "Persian",
    "fi": "Finnish", "fil": "Filipino", "fr": "French", "gu": "Gujarati", "he": "Hebrew", "hi": "Hindi", "hr": "Croatian", "hu": "Hungarian", "id": "Indonesian", "is": "Icelandic", "it": "Italian", "ja": "Japanese",
    "kn": "Kannada", "ko": "Korean", "lt": "Lithuanian", "lv": "Latvian", "ml": "Malayalam", "mr": "Marathi", "nl": "Dutch", "no": "Norwegian", "pa": "Punjabi", "pl": "Polish", "pt": "Portuguese", "pt-BR": "Portuguese (Brazil)", "pt-PT": "Portuguese (Portugal)", "ro": "Romanian",
    "ru": "Russian", "sk": "Slovak", "sl": "Slovenian", "sr": "Serbian", "sv": "Swedish", "sw": "Swahili", "ta": "Tamil", "te": "Telugu", "th": "Thai", "tr": "Turkish", "uk": "Ukrainian", "ur": "Urdu", "vi": "Vietnamese", "zh": "Chinese", "zu": "Zulu",
}  # fmt: skip


def code(lang: str) -> str:
    s = lang.strip().replace("_", "-")
    for k, v in LANGS.items():
        if s.lower() in (k.lower(), v.lower()):
            return k
    if s.split("-")[0].lower() in LANGS:
        return s.split("-")[0].lower()
    raise UserError(f"Cannot translate to or from {lang!r}", f"Languages: {', '.join(LANGS)}")


def _model() -> tuple[Any, Any]:
    def make() -> tuple[Any, Any]:
        models.need("mlx_lm", "mlx-lm")
        from mlx_lm import load

        r = load(str(models.folder("translategemma-4b")), tokenizer_config={"eos_token": "<end_of_turn>"})
        return r[0], r[1]

    return models.warm("translategemma-4b", make)


def _ask(text: str, src: str, dst: str) -> str:
    from mlx_lm import generate

    model, tok = _model()
    msg = [{"role": "user", "content": [{"type": "text", "source_lang_code": src, "target_lang_code": dst, "text": text}]}]
    prompt = tok.apply_chat_template(msg, add_generation_prompt=True)
    out = generate(model, tok, prompt, max_tokens=int(len(text) * 1.2) + 80)
    models.rest()
    return out.split("<end_of_turn>")[0].strip()


def shorten(text: str, lang: str, limit: int) -> str:
    """The same sentence in about ``limit`` characters. A suggestion: a small model may lose a nuance or swap who does what."""
    from mlx_lm import generate

    models.folder("translategemma-4b")
    model, tok = _model()
    name = LANGS[code(lang)]
    ask = f"Rewrite this {name} sentence in {name} so that it is shorter, at most {limit} characters, with the same meaning. Answer with the sentence only.\n\n{text}"
    ids = tok.encode(f"<bos><start_of_turn>user\n{ask}<end_of_turn>\n<start_of_turn>model\n", add_special_tokens=False)
    out = generate(model, tok, ids, max_tokens=len(text) // 2 + 30).split("<end_of_turn>")[0].strip().split("\n")[0]
    models.rest()
    return out.strip("\"“”„ ")


def clean(text: str, lang: str) -> str:
    """What a reader needs: no hesitations, stutters or cut-off words."""
    from ._speech_text import is_filler, plain

    out: list[str] = []
    for w in text.split():
        if is_filler(w, lang) and plain(w) not in ("ah", "hmm", "eh") or (w.endswith("-") and len(w) < 6 and len(w) > 1):
            continue
        if out and plain(out[-1]) == plain(w) and plain(w) and out[-1][-1:] not in ".?!,":
            out[-1] = w
            continue
        out.append(w)
    return " ".join(out)


def groups(segs: list[dict[str, Any]]) -> list[list[int]]:
    """Segments that form one sentence are translated together, so grammar survives the line breaks."""
    out: list[list[int]] = []
    for i, s in enumerate(segs):
        if out:
            j = out[-1][-1]
            p = segs[j]
            open_ = p["text"].rstrip("\"'”’») ")[-1:] not in ".?!…。？！"
            if open_ and len(out[-1]) < 4 and s["t0"] - p["t1"] < 1.5 and s.get("speaker") == p.get("speaker"):
                out[-1].append(i)
                continue
        out.append([i])
    return out


def split_like(text: str, parts: list[str]) -> list[str]:
    """Cut a translated sentence into as many pieces as the original had, near the same proportions, at good places."""
    ws = text.split()
    k = len(parts)
    if k == 1 or len(ws) < k:
        return [text] + [""] * (k - 1)
    size = [len(p) + 1 for p in parts]
    total = sum(size)
    out, start, acc = [], 0, 0
    ends = []
    c = 0
    for w in ws:
        c += len(w) + 1
        ends.append(c)
    for q in range(k - 1):
        acc += size[q]
        want = acc / total * ends[-1]
        lo, hi = start + 1, len(ws) - (k - 1 - q)
        best = min(range(lo, hi + 1), key=lambda n: abs(ends[n - 1] - want) - (10 if ws[n - 1][-1] in ".?!" else 7 if ws[n - 1][-1] in ",;:" else 0) + (4 if len(ws[n - 1]) <= 3 and ws[n - 1][-1].isalpha() else 0))
        out.append(" ".join(ws[start:best]))
        start = best
    out.append(" ".join(ws[start:]))
    return out


def translate(segs: list[dict[str, Any]], src: str, dst: str, progress: Callable[[float, str], None]) -> list[str]:
    """One translated text per segment."""
    models.folder("translategemma-4b", lambda f, m: progress(0.02, m))
    progress(0.04, "loading the translation model")
    _model()
    gs = groups(segs)
    out = [""] * len(segs)
    i = 0
    while i < len(gs):
        # a few sentences at once give the model context for pronouns and terms
        batch, size = [], 0
        while i < len(gs) and len(batch) < 6 and (not batch or size + sum(len(segs[k]["text"]) for k in gs[i]) < 700):
            batch.append(gs[i])
            size += sum(len(segs[k]["text"]) for k in gs[i])
            i += 1
        lines = [clean(" ".join(segs[k]["text"].strip() for k in g), src) for g in batch]
        got = [t.strip() for t in _ask("\n".join(lines), src, dst).split("\n") if t.strip()] if len(lines) > 1 else []
        if len(got) != len(lines) or any(len(g) > 4 * len(s) + 40 or len(g) * 5 < len(s) for g, s in zip(got, lines)):
            got = [" ".join(_ask(s, src, dst).split()) if re.search(r"\w", s) else s for s in lines]
        # "obosit(ă)", "cansado/a": a subtitle cannot offer both genders
        got = [re.sub(r"(?<=\w)(\((a|ă|e|o|os|as|in|innen)\)|/(a|ă|e|as|in|innen)\b)", "", t) for t in got]
        for g, t in zip(batch, got):
            for k, part in zip(g, split_like(t, [segs[k]["text"] for k in g])):
                out[k] = part
        progress(0.08 + 0.9 * i / len(gs), f"translated {batch[-1][-1] + 1} of {len(segs)} lines")
    return out


def rebuild(segs: list[dict[str, Any]], texts: list[str], words: list[dict[str, Any]], src: str, dst: str, model: str) -> dict[str, Any]:
    """Transcript in the new language: same segment times, word times spread over the time that was spoken."""
    ws: list[dict[str, Any]] = []
    out: list[dict[str, Any]] = []
    for i, (s, t) in enumerate(zip(segs, texts)):
        t = " ".join(str(t).split())
        if not t:
            if out and i:  # nothing left for this line: the one before stays on screen
                out[-1]["t1"] = s["t1"]
            continue
        mine = [w for w in words if s["t0"] - 0.01 <= (w["t0"] + w["t1"]) / 2 <= s["t1"] + 0.01]
        gaps = [(a["t1"], b["t0"]) for a, b in itertools.pairwise(mine) if b["t0"] - a["t1"] > 0.25]
        d = {"t0": s["t0"], "t1": s["t1"], "text": t, **({"speaker": s["speaker"]} if s.get("speaker") else {})}
        out.append(d)
        for w in spread(t, s["t0"], s["t1"], gaps):
            ws.append({**w, **({"speaker": s["speaker"]} if s.get("speaker") else {})})
    return {"lang": dst, "model": model, "translated_from": src, "words": ws, "segments": out, "text": " ".join(s["text"] for s in out)}
