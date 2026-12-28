"""Subtitle files: SRT, VTT, ASS and plain text, in and out."""

from __future__ import annotations

import re
from pathlib import Path

from ..core.errors import UserError
from ..core.model import Project, Sequence, Word
from ..core.timecode import parse_time, srt_time

Cue = tuple[float, float, str, str | None]


def _spoken(doc: Project, seq: Sequence) -> str:
    from ..core import transcript as tx

    return next((t["lang"] for tr in seq.tracks for c in tr.clips if c.asset and c.kind in ("video", "audio") and (t := tx.load(doc, c.asset)) and t.get("lang")), "und")


def languages(doc: Project, seq: Sequence) -> list[str]:
    """Languages captioned on the timeline, the first set first."""
    own = _spoken(doc, seq)
    caps = [c.captions.lang or own for tr in seq.tracks for c in tr.clips if c.kind == "captions" and c.enabled and c.captions]
    return list(dict.fromkeys(caps)) or [own]


def sequence_cues(doc: Project, seq: Sequence, lang: str | None = None) -> list[Cue]:
    """What the caption clips show, else the spoken words grouped into subtitle lines. One language: the main one unless named."""
    from ..core.transcript import timeline_words
    from ..library.captions import cues_for_export, paginate, resolve_style

    out: list[Cue] = []
    lang, own = lang or languages(doc, seq)[0], _spoken(doc, seq)
    for tr in seq.tracks:
        for c in tr.clips:
            if c.kind == "captions" and c.enabled and c.captions and (c.captions.lang or own) == lang:
                out += cues_for_export(doc, seq, c)
    if out:
        return sorted(out)
    from ..core.model import CaptionSpec

    s = resolve_style(CaptionSpec(style="netflix"))
    return [(p.start, p.end, " ".join(w.text for w in p.words), p.words[0].speaker) for p in paginate(timeline_words(doc, seq), s, 0.8)]


def to_srt(cues: list[Cue]) -> str:
    return "\n".join(f"{i}\n{srt_time(a)} --> {srt_time(b)}\n{t}\n" for i, (a, b, t, _) in enumerate(cues, 1))


def to_vtt(cues: list[Cue]) -> str:
    return "WEBVTT\n\n" + "\n".join(f"{srt_time(a, '.')} --> {srt_time(b, '.')}\n{f'<v {s}>' if s else ''}{t}\n" for a, b, t, s in cues)


def to_ass(cues: list[Cue], w: int, h: int) -> str:
    def tc(t: float) -> str:
        cs = round(t * 100)
        return f"{cs // 360000}:{cs // 6000 % 60:02d}:{cs // 100 % 60:02d}.{cs % 100:02d}"

    head = (
        f"[Script Info]\nScriptType: v4.00+\nPlayResX: {w}\nPlayResY: {h}\n\n[V4+ Styles]\n"
        "Format: Name,Fontname,Fontsize,PrimaryColour,SecondaryColour,OutlineColour,BackColour,Bold,Italic,Underline,StrikeOut,ScaleX,ScaleY,Spacing,Angle,BorderStyle,Outline,Shadow,Alignment,MarginL,MarginR,MarginV,Encoding\n"
        f"Style: Default,Inter,{round(h * 0.05)},&H00FFFFFF,&H00FFFFFF,&H00000000,&H80000000,-1,0,0,0,100,100,0,0,1,3,1,2,60,60,{round(h * 0.08)},1\n\n"
        "[Events]\nFormat: Layer,Start,End,Style,Name,MarginL,MarginR,MarginV,Effect,Text\n"
    )
    return head + "\n".join(f"Dialogue: 0,{tc(a)},{tc(b)},Default,{s or ''},0,0,0,,{t.replace(chr(10), chr(92) + 'N')}" for a, b, t, s in cues) + "\n"


def to_txt(cues: list[Cue]) -> str:
    return "\n".join(t for _, _, t, _ in cues) + "\n"


def to_ttml(cues: list[Cue], lang: str) -> str:
    """TTML / DFXP, the subtitle format broadcasters and streaming services ask for."""
    from xml.sax.saxutils import escape

    rows = "\n".join(f'      <p xml:id="s{i}" begin="{srt_time(a, ".")}" end="{srt_time(b, ".")}" region="bottom">{escape(t).replace(chr(10), "<br/>")}</p>' for i, (a, b, t, _) in enumerate(cues, 1))
    return (
        f'<?xml version="1.0" encoding="UTF-8"?>\n<tt xmlns="http://www.w3.org/ns/ttml" xmlns:tts="http://www.w3.org/ns/ttml#styling" xmlns:ttp="http://www.w3.org/ns/ttml#parameter" ttp:timeBase="media" xml:lang="{escape(lang)}">\n'
        '  <head>\n    <styling><style xml:id="base" tts:fontFamily="proportionalSansSerif" tts:fontSize="100%" tts:color="white" tts:textAlign="center"/></styling>\n'
        '    <layout><region xml:id="bottom" style="base" tts:origin="10% 75%" tts:extent="80% 20%" tts:displayAlign="after"/></layout>\n  </head>\n'
        f"  <body>\n    <div>\n{rows}\n    </div>\n  </body>\n</tt>\n"
    )


def write(doc: Project, seq: Sequence, path: str) -> dict[str, object]:
    """The language comes from the file name when it has one: film.ro.srt."""
    langs = languages(doc, seq)
    named = Path(path).suffixes[-2].lstrip(".").lower() if len(Path(path).suffixes) > 1 else ""
    lang = named if named in langs else langs[0]
    cues = sequence_cues(doc, seq, lang)
    if not cues:
        raise UserError("There are no captions or transcribed speech on the timeline", "Run media_transcribe first, or add a captions clip.")
    p = Path(path).expanduser()
    fmt = p.suffix.lower().lstrip(".")
    make = {"srt": lambda: to_srt(cues), "vtt": lambda: to_vtt(cues), "ass": lambda: to_ass(cues, seq.width, seq.height), "txt": lambda: to_txt(cues), "ttml": lambda: to_ttml(cues, lang), "dfxp": lambda: to_ttml(cues, lang)}
    if fmt not in make:
        raise UserError(f"Cannot write subtitles as .{fmt}", "Use .srt, .vtt, .ass, .ttml or .txt")
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(make[fmt]())
    rest = [q for q in langs if q != lang]
    return {"path": str(p), "cues": len(cues), "language": lang, **({"other_languages": f"{', '.join(rest)}: name the file like {p.stem.split('.')[0]}.{rest[0]}{p.suffix}"} if rest else {})}


def read(path: str) -> list[Word]:
    p = Path(path).expanduser()
    if not p.exists():
        raise UserError(f"File not found: {p}")
    s = p.read_text(encoding="utf-8-sig", errors="replace").replace("\r", "")
    out: list[Word] = []
    if p.suffix.lower() == ".ass":
        for m in re.finditer(r"^Dialogue:\s*[^,]*,([^,]+),([^,]+),[^,]*,([^,]*),[^,]*,[^,]*,[^,]*,[^,]*,(.*)$", s, re.M):
            t = re.sub(r"\{[^}]*\}", "", m.group(4)).replace("\\N", " ").replace("\\n", " ").strip()
            out.append(Word(t0=parse_time(m.group(1)), t1=parse_time(m.group(2)), text=t, speaker=m.group(3) or None))
        return out
    if p.suffix.lower() in (".ttml", ".dfxp"):
        from html import unescape

        for m in re.finditer(r"<(?:\w+:)?p\b([^>]*)>(.*?)</(?:\w+:)?p>", s, re.S):
            at = dict(re.findall(r'(\w+)="([^"]*)"', m.group(1)))
            t = unescape(re.sub(r"<[^>]+>", " ", m.group(2)))
            if "begin" in at and "end" in at and t.strip():
                q = [float(v[:-1]) if v.endswith("s") else parse_time(v) for v in (at["begin"], at["end"])]
                out.append(Word(t0=q[0], t1=q[1], text=" ".join(t.split())))
    for m in re.finditer(r"((?:\d+:)?\d+:\d+[.,]\d+)\s*-->\s*((?:\d+:)?\d+:\d+[.,]\d+)[^\n]*\n((?:.+\n?)*)", s):
        t = re.sub(r"<[^>]+>", "", m.group(3)).strip().replace("\n", " ")
        if t:
            out.append(Word(t0=parse_time(m.group(1)), t1=parse_time(m.group(2)), text=t))
    if not out:
        raise UserError(f"No subtitle cues found in {p.name}")
    return out


def words_from_cues(cues: list[Word]) -> list[Word]:
    """Spread each cue's time over its words by length, for word-animated styles."""
    out = []
    for c in cues:
        ws = c.text.split()
        total = sum(len(w) + 1 for w in ws) or 1
        t = c.t0
        for w in ws:
            d = (c.t1 - c.t0) * (len(w) + 1) / total
            out.append(Word(t0=round(t, 3), t1=round(t + d * 0.96, 3), text=w, speaker=c.speaker))
            t += d
    return out
