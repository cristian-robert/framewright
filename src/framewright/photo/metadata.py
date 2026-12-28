"""EXIF, IPTC and XMP: read them from a photo, change title, caption, creator, copyright, keywords and rating in all three, write them
into a file without touching its picture.

Text is UTF-8 everywhere. The same fact goes to every place where programs look for it:
  title      XMP dc:title        IPTC 2:05
  caption    XMP dc:description  IPTC 2:120   EXIF ImageDescription
  creator    XMP dc:creator      IPTC 2:80    EXIF Artist
  copyright  XMP dc:rights       IPTC 2:116   EXIF Copyright
  keywords   XMP dc:subject      IPTC 2:25
  rating     XMP xmp:Rating                   EXIF Rating
"""

from __future__ import annotations

import struct
import zlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from xml.etree import ElementTree as ET

from ..core.errors import UserError

FIELDS = ("title", "caption", "creator", "copyright", "keywords", "rating")
HOLDS = (".jpg", ".jpeg", ".png", ".webp", ".tif", ".tiff")  # files whose metadata this module can replace
Ifd = dict[int, tuple[int, int, Any]]  # tag -> (type, count, bytes or a nested Ifd)
_SIZE = {1: 1, 2: 1, 3: 2, 4: 4, 5: 8, 6: 1, 7: 1, 8: 2, 9: 4, 10: 8, 11: 4, 12: 8, 13: 4}
SUB = (34665, 34853, 40965)  # EXIF, GPS, interoperability
ABOUT = {270, 271, 272, 274, 282, 283, 296, 305, 306, 315, 18246, 18249, 33432, 34665, 34853, 40091, 40092, 40093, 40094, 40095}  # tags about the photo; the others describe how a TIFF is stored
XAP = b"http://ns.adobe.com/xap/1.0/\0"
XAP_MORE = b"http://ns.adobe.com/xmp/extension/\0"
IRB = b"Photoshop 3.0\0"
NS = {
    "x": "adobe:ns:meta/", "rdf": "http://www.w3.org/1999/02/22-rdf-syntax-ns#", "dc": "http://purl.org/dc/elements/1.1/", "xmp": "http://ns.adobe.com/xap/1.0/", "xmpRights": "http://ns.adobe.com/xap/1.0/rights/",
    "xmpMM": "http://ns.adobe.com/xap/1.0/mm/", "photoshop": "http://ns.adobe.com/photoshop/1.0/", "tiff": "http://ns.adobe.com/tiff/1.0/", "exif": "http://ns.adobe.com/exif/1.0/", "exifEX": "http://cipa.jp/exif/1.0/",
    "aux": "http://ns.adobe.com/exif/1.0/aux/", "crs": "http://ns.adobe.com/camera-raw-settings/1.0/", "lr": "http://ns.adobe.com/lightroom/1.0/", "Iptc4xmpCore": "http://iptc.org/std/Iptc4xmpCore/1.0/xmlns/", "Iptc4xmpExt": "http://iptc.org/std/Iptc4xmpExt/2008-02-29/",
    "stRef": "http://ns.adobe.com/xap/1.0/sType/ResourceRef#", "stEvt": "http://ns.adobe.com/xap/1.0/sType/ResourceEvent#", "plus": "http://ns.useplus.org/ldf/xmp/1.0/", "MicrosoftPhoto": "http://ns.microsoft.com/photo/1.0/",
    "hdrgm": "http://ns.adobe.com/hdr-gain-map/1.0/", "GContainer": "http://ns.google.com/photos/1.0/container/",
}  # fmt: skip
for _p, _u in NS.items():
    ET.register_namespace(_p, _u)
_LANG = "{http://www.w3.org/XML/1998/namespace}lang"
_IPTC = {"title": (5, 64), "caption": (120, 2000), "creator": (80, 32), "copyright": (116, 128), "keywords": (25, 64)}  # dataset, longest text in bytes


@dataclass
class Meta:
    exif: Ifd = field(default_factory=dict)
    order: str = "<"
    maker_at: int = 0  # where the maker note stood: some cameras store positions in it
    xmp: ET.Element | None = None  # rdf:RDF
    iptc: list[tuple[int, int, bytes]] = field(default_factory=list)

    def __bool__(self) -> bool:
        return bool(self.exif) or self.xmp is not None or bool(self.iptc)

    @property
    def gps(self) -> bool:
        return bool(self.exif.get(34853)) or (self.xmp is not None and any(_name(k).startswith("GPS") for d in self.xmp for k in (*d.attrib, *(c.tag for c in d))))


# --------------------------------------------------------------------------- TIFF structure, which EXIF shares


def _header(b: bytes) -> tuple[str, int]:
    e = {b"II": "<", b"MM": ">"}.get(bytes(b[:2]))
    if e is None or struct.unpack(e + "H", b[2:4])[0] != 42:
        raise UserError("The TIFF or EXIF structure of this file cannot be read")
    return e, struct.unpack(e + "I", b[4:8])[0]


def _read(b: bytes, at: int, e: str, keep: set[int] | None = None, spans: list[tuple[int, int, int]] | None = None) -> tuple[Ifd, int, int]:
    """Entries of one directory, the position of the next one, and where the maker note is. spans collects (tag, start, end) of stored data."""
    out: Ifd = {}
    maker = 0
    if not 8 <= at <= len(b) - 2:
        return out, 0, 0
    n = struct.unpack(e + "H", b[at : at + 2])[0]
    if at + 2 + 12 * n > len(b):
        return out, 0, 0
    for i in range(n):
        q = at + 2 + 12 * i
        tag, typ, count = struct.unpack(e + "HHI", b[q : q + 8])
        size = _SIZE.get(typ, 0) * count
        if not size or (keep is not None and tag not in keep):
            continue
        pos = q + 8 if size <= 4 else struct.unpack(e + "I", b[q + 8 : q + 12])[0]
        if pos + size > len(b):
            continue
        if tag in SUB:
            down, _, m = _read(b, struct.unpack(e + "I", b[q + 8 : q + 12])[0], e, None, spans)
            maker = maker or m
            if down:
                out[tag] = (4, 1, down)
            continue
        if tag == 37500:
            maker = pos
        if spans is not None and size > 4:
            spans.append((tag, pos, pos + size))
        out[tag] = (typ, count, bytes(b[pos : pos + size]))
    end = at + 2 + 12 * n
    if spans is not None:
        spans.append((0, at, end))
    return out, struct.unpack(e + "I", b[end : end + 4])[0] if end + 4 <= len(b) else 0, maker


def _append(buf: bytearray, d: Ifd, e: str, maker_at: int = 0, following: int = 0) -> int:
    """Writes a directory and its data at the end of buf. Returns its position."""
    subs = {t: _append(buf, v[2], e, maker_at) for t, v in d.items() if isinstance(v[2], dict)}
    if len(buf) % 2:
        buf.append(0)
    at = len(buf)
    buf += struct.pack(e + "H", len(d)) + bytes(12 * len(d)) + struct.pack(e + "I", following)
    for i, tag in enumerate(sorted(d)):
        typ, count, data = d[tag]
        if tag in subs:
            typ, count, val = 4, 1, struct.pack(e + "I", subs[tag])
        elif len(data) <= 4:
            val = data.ljust(4, b"\0")
        else:
            if len(buf) % 2:
                buf.append(0)
            if tag == 37500 and len(buf) < maker_at:
                buf += bytes(maker_at - len(buf))
            val = struct.pack(e + "I", len(buf))
            buf += data
        q = at + 2 + 12 * i
        buf[q : q + 12] = struct.pack(e + "HHI", tag, typ, count) + val
    return at


def exif_bytes(m: Meta) -> bytes | None:
    """The EXIF block with its "Exif" mark, small enough for a JPEG."""
    if not m.exif:
        return None
    for less in (None, 37500):  # the maker note goes when there is no room for it
        d = {t: (v[0], v[1], {k: q for k, q in v[2].items() if k != less}) if t == 34665 else v for t, v in m.exif.items()}
        buf = bytearray((b"II*\0" if m.order == "<" else b"MM\0*") + bytes(4))
        at = _append(buf, d, m.order, m.maker_at)
        buf[4:8] = struct.pack(m.order + "I", at)
        if len(buf) < 65000:
            return b"Exif\0\0" + bytes(buf)
    return None


# --------------------------------------------------------------------------- XMP


def _name(q: str) -> str:
    return q.rsplit("}", 1)[-1]


def _q(prop: str) -> str:
    p, n = prop.split(":")
    return f"{{{NS[p]}}}{n}"


def _parse_xmp(b: bytes | str | None) -> ET.Element | None:
    if not b:
        return None
    raw = b.encode() if isinstance(b, str) else bytes(b)
    if b"<!DOCTYPE" in raw or b"<!ENTITY" in raw:
        return None
    for a, z in ((b"<x:xmpmeta", b"</x:xmpmeta>"), (b"<rdf:RDF", b"</rdf:RDF>")):
        i, j = raw.find(a), raw.rfind(z)
        if 0 <= i < j:
            try:
                root = ET.fromstring(raw[i : j + len(z)])
            except ET.ParseError:
                continue
            return root if root.tag == _q("rdf:RDF") else root.find(f".//{_q('rdf:RDF')}")
    return None


def xmp_bytes(m: Meta) -> bytes | None:
    if m.xmp is None or not any(len(d) or any(_name(k) != "about" for k in d.attrib) for d in m.xmp):
        return None
    top = ET.Element(_q("x:xmpmeta"))
    top.append(m.xmp)
    return b'<?xpacket begin="\xef\xbb\xbf" id="W5M0MpCehiHzreSzNTczkc9d"?>\n' + ET.tostring(top, encoding="utf-8") + b'\n<?xpacket end="w"?>'


def _drop(rdf: ET.Element, *props: str) -> None:
    for d in rdf.findall(_q("rdf:Description")):
        for p in props:
            pre, n = p.split(":")
            full = lambda t, pre=pre, n=n: t.startswith(f"{{{NS[pre]}}}") if n == "*" else t == _q(f"{pre}:{n}")
            for k in [k for k in d.attrib if full(k)]:
                del d.attrib[k]
            for c in [c for c in d if full(c.tag)]:
                d.remove(c)


def _set(rdf: ET.Element, prop: str, kind: str, value: Any) -> None:
    """kind: Alt (text with a language), Seq, Bag, or text."""
    _drop(rdf, prop)
    if value in ("", [], None):
        return
    d = rdf.find(_q("rdf:Description"))
    if d is None:
        d = ET.SubElement(rdf, _q("rdf:Description"), {_q("rdf:about"): ""})
    e = ET.SubElement(d, _q(prop))
    if kind == "text":
        e.text = str(value)
        return
    box = ET.SubElement(e, _q(f"rdf:{kind}"))
    for v in value if isinstance(value, list) else [value]:
        ET.SubElement(box, _q("rdf:li"), {_LANG: "x-default"} if kind == "Alt" else {}).text = str(v)


def _get(rdf: ET.Element | None, prop: str) -> list[str]:
    if rdf is None:
        return []
    for d in rdf.findall(_q("rdf:Description")):
        if _q(prop) in d.attrib:
            return [d.attrib[_q(prop)]]
        if (e := d.find(_q(prop))) is not None:
            li = [q.text or "" for q in e.iter(_q("rdf:li"))]
            return [x.strip() for x in li or [e.text or ""] if x.strip()]
    return []


# --------------------------------------------------------------------------- IPTC


def _parse_iptc(b: bytes) -> list[tuple[int, int, bytes]]:
    out, i = [], 0
    while i + 5 <= len(b) and b[i] == 0x1C:
        rec, ds, n = b[i + 1], b[i + 2], struct.unpack(">H", b[i + 3 : i + 5])[0]
        i += 5
        if n & 0x8000:
            k = n & 0x7FFF
            n = int.from_bytes(b[i : i + k], "big")
            i += k
        out.append((rec, ds, b[i : i + n]))
        i += n
    if out and (1, 90, b"\x1b%G") not in out:  # older files use one byte a letter
        out = [(r, d, v if r != 2 or d == 0 else _utf8(v).encode()) for r, d, v in out if (r, d) != (1, 90)]
    return out


def iptc_bytes(m: Meta) -> bytes | None:
    rows = [r for r in m.iptc if r[0] != 1 and r[:2] != (2, 0)]
    if not rows:
        return None
    rows = [(1, 90, b"\x1b%G"), (2, 0, b"\0\4"), *sorted(rows, key=lambda r: r[:2])]
    return b"".join(bytes((0x1C, r, d)) + struct.pack(">H", len(v)) + v for r, d, v in rows if len(v) < 0x8000)


def _resources(b: bytes) -> list[tuple[int, bytes, bytes]]:
    """Photoshop image resources: (id, name, data)."""
    out, i = [], 0
    while i + 12 <= len(b) and b[i : i + 4] == b"8BIM":
        rid = struct.unpack(">H", b[i + 4 : i + 6])[0]
        n = b[i + 6] + 1
        n += n % 2
        size = struct.unpack(">I", b[i + 6 + n : i + 10 + n])[0]
        at = i + 10 + n
        out.append((rid, b[i + 6 : i + 6 + n], b[at : at + size]))
        i = at + size + size % 2
    return out


def _pack_resources(r: list[tuple[int, bytes, bytes]]) -> bytes:
    return b"".join(b"8BIM" + struct.pack(">H", i) + n + struct.pack(">I", len(d)) + d + b"\0" * (len(d) % 2) for i, n, d in r)


def _utf8(v: bytes) -> str:
    try:
        return v.decode("utf-8").strip("\0 ")
    except UnicodeDecodeError:
        return v.decode("latin-1").strip("\0 ")


# --------------------------------------------------------------------------- files


def _segments(b: bytes) -> tuple[list[tuple[int, bytes]], int]:
    """JPEG marker segments before the picture data, and where the rest starts."""
    out, i = [], 2
    while i + 4 <= len(b) and b[i] == 0xFF:
        k = b[i + 1]
        if k == 0xFF:
            i += 1
            continue
        if k == 0xDA or 0xD0 <= k <= 0xD9:
            break
        n = struct.unpack(">H", b[i + 2 : i + 4])[0]
        out.append((k, b[i + 4 : i + 2 + n]))
        i += 2 + n
    return out, i


def _chunks(b: bytes) -> list[tuple[bytes, bytes]]:
    out, i = [], 8
    while i + 8 <= len(b):
        n = struct.unpack(">I", b[i : i + 4])[0]
        out.append((b[i + 4 : i + 8], b[i + 8 : i + 8 + n]))
        i += 12 + n
    return out


def _riff(b: bytes) -> list[tuple[bytes, bytes]]:
    out, i = [], 12
    while i + 8 <= len(b):
        n = struct.unpack("<I", b[i + 4 : i + 8])[0]
        out.append((b[i : i + 4], b[i + 8 : i + 8 + n]))
        i += 8 + n + n % 2
    return out


def read(path: Path) -> Meta:
    """Never fails: a photo with damaged metadata is still a photo."""
    try:
        return _load(path)
    except (OSError, UserError, struct.error, IndexError, ValueError):
        return Meta()


def _load(path: Path) -> Meta:
    m = Meta()
    exif = xmp = iptc = None
    with path.open("rb") as h:
        head = h.read(16)
    if head[:2] == b"\xff\xd8":
        for k, d in _segments(path.read_bytes())[0]:
            if k == 0xE1 and d.startswith(b"Exif\0\0"):
                exif = exif or d[6:]
            elif k == 0xE1 and d.startswith(XAP):
                xmp = xmp or d[len(XAP) :]
            elif k == 0xED and d.startswith(IRB):
                iptc = iptc or next((v for i, _, v in _resources(d[len(IRB) :]) if i == 0x0404), None)
    elif head[:4] in (b"II*\0", b"MM\0*"):
        b = path.read_bytes()
        e, at = _header(b)
        d, _, m.maker_at = _read(b, at, e, ABOUT | {700, 33723})
        m.order = e
        xmp, iptc = (d.pop(t, (0, 0, None))[2] for t in (700, 33723))
        m.exif = d
    else:
        from ..media.images import _pil

        try:
            with _pil().open(path) as im:
                exif, xmp = im.info.get("exif"), im.info.get("xmp") or im.info.get("XML:com.adobe.xmp")
        except Exception:  # a RAW or PSD file, which Pillow may not know
            return m
        exif = exif.removeprefix(b"Exif\0\0") if exif else None
    if exif:
        m.order, at = _header(exif)
        m.exif, _, m.maker_at = _read(exif, at, m.order, ABOUT)
    m.xmp = _parse_xmp(xmp)
    m.iptc = _parse_iptc(iptc) if iptc else []
    return m


def summary(m: Meta) -> dict[str, Any]:
    """What a person would want to know. XMP counts first, then IPTC, then EXIF."""
    out: dict[str, Any] = {}
    for name, prop, tag in (("title", "dc:title", 0), ("caption", "dc:description", 270), ("creator", "dc:creator", 315), ("copyright", "dc:rights", 33432)):
        v = _get(m.xmp, prop) or [_utf8(d) for r, n, d in m.iptc if r == 2 and n == _IPTC[name][0]] or ([_utf8(m.exif[tag][2])] if tag in m.exif else [])
        if v and v[0]:
            out[name] = ", ".join(v) if name == "creator" else v[0]
    if kw := _get(m.xmp, "dc:subject") or [_utf8(d) for r, n, d in m.iptc if (r, n) == (2, 25)]:
        out["keywords"] = kw
    rate = _get(m.xmp, "xmp:Rating") or ([str(struct.unpack(m.order + "H", m.exif[18246][2][:2])[0])] if 18246 in m.exif and len(m.exif[18246][2]) >= 2 else [])
    if rate and rate[0].lstrip("-").replace(".", "", 1).isdigit():
        out["rating"] = int(float(rate[0]))
    return out


def change(m: Meta, o: dict[str, Any]) -> None:
    """Set fields. None leaves a field as it is, "" or [] empties it."""
    given = {k: v for k, v in o.items() if k in FIELDS and v is not None}
    if not given:
        return
    if m.xmp is None:
        m.xmp = ET.Element(_q("rdf:RDF"))
    for name, v in given.items():
        if name == "rating":
            _set(m.xmp, "xmp:Rating", "text", str(v))
            m.exif[18246] = (3, 1, struct.pack(m.order + "H", v))
            continue
        prop, kind = {"title": ("dc:title", "Alt"), "caption": ("dc:description", "Alt"), "creator": ("dc:creator", "Seq"), "copyright": ("dc:rights", "Alt"), "keywords": ("dc:subject", "Bag")}[name]
        _set(m.xmp, prop, kind, v)
        ds, most = _IPTC[name]
        m.iptc = [r for r in m.iptc if r[:2] != (2, ds)] + [(2, ds, str(x).encode()[:most].decode(errors="ignore").encode()) for x in (v if isinstance(v, list) else [v]) if x]
        tag = {"caption": 270, "creator": 315, "copyright": 33432}.get(name)
        if tag:
            m.exif.pop(tag, None)
            text = ("; ".join(v) if isinstance(v, list) else v).encode()
            if text:
                m.exif[tag] = (2, len(text) + 1, text + b"\0")
        if name == "copyright":
            _set(m.xmp, "xmpRights:Marked", "text", "True" if v else "")


def drop_place(m: Meta) -> None:
    """Location out: GPS position and the place names people type in."""
    m.exif.pop(34853, None)
    m.iptc = [r for r in m.iptc if r[:2] not in ((2, 90), (2, 92), (2, 95), (2, 100), (2, 101), (2, 26), (2, 27))]
    if m.xmp is not None:
        for d in m.xmp.findall(_q("rdf:Description")):
            for k in [k for k in d.attrib if _name(k).startswith("GPS")]:
                del d.attrib[k]
            for c in [c for c in d if _name(c.tag).startswith("GPS")]:
                d.remove(c)
        _drop(m.xmp, "photoshop:City", "photoshop:State", "photoshop:Country", "Iptc4xmpCore:Location", "Iptc4xmpCore:CountryCode", "Iptc4xmpExt:LocationShown", "Iptc4xmpExt:LocationCreated")


def renew(m: Meta, w: int, h: int, dpi: float | None, space: str | None) -> None:
    """Facts about the file that an edit makes wrong: orientation, size, resolution, colour space, camera raw settings, thumbnails."""
    e = m.order
    if m.exif:
        m.exif[274] = (3, 1, struct.pack(e + "H", 1))
        if dpi:
            r = struct.pack(e + "II", round(dpi * 100), 100)
            m.exif |= {282: (5, 1, r), 283: (5, 1, r), 296: (3, 1, struct.pack(e + "H", 2))}
        sub = m.exif.get(34665)
        if sub:
            d = sub[2]
            if 40962 in d:
                d |= {40962: (4, 1, struct.pack(e + "I", w)), 40963: (4, 1, struct.pack(e + "I", h))}
            if 40961 in d or space != "srgb":
                d[40961] = (3, 1, struct.pack(e + "H", 1 if space == "srgb" else 0xFFFF))
    if m.xmp is not None:
        _drop(m.xmp, "tiff:Orientation", "tiff:ImageWidth", "tiff:ImageLength", "tiff:XResolution", "tiff:YResolution", "tiff:ResolutionUnit", "tiff:BitsPerSample", "tiff:Compression", "tiff:PhotometricInterpretation", "tiff:SamplesPerPixel", "tiff:PlanarConfiguration",
              "exif:PixelXDimension", "exif:PixelYDimension", "exif:ColorSpace", "photoshop:ICCProfile", "photoshop:ColorMode", "xmp:Thumbnails", "crs:*", "hdrgm:*", "GContainer:*")  # fmt: skip


def _picture_end(b: bytes, i: int) -> int:
    """End of the first picture of a JPEG; phones append gain maps and depth, each with metadata of its own."""
    while i + 4 <= len(b):
        i = b.find(b"\xff", i)
        if i < 0:
            return len(b)
        k = b[i + 1]
        if k == 0xD9:
            return i + 2
        i += 2 if k == 0 or 0xD0 <= k <= 0xD7 else 1 if k == 0xFF else 2 + struct.unpack(">H", b[i + 2 : i + 4])[0]
    return len(b)


def put(b: bytes, m: Meta, bare: bool = False) -> bytes:
    """The same file with this metadata instead of its own. The picture data is copied as it is. bare: nothing else but the
    picture and its colour profile stays."""
    exif, xmp, iptc = exif_bytes(m), xmp_bytes(m), iptc_bytes(m)
    if b[:2] == b"\xff\xd8":
        segs, at = _segments(b)
        res = [r for k, d in segs if k == 0xED and d.startswith(IRB) for r in _resources(d[len(IRB) :]) if r[0] not in (0x0404, 0x0425)]
        rest = [(k, d) for k, d in segs if not (k == 0xE1 and d.startswith((b"Exif\0\0", XAP, XAP_MORE))) and not (k == 0xED and d.startswith(IRB))]
        tail = b[at:]
        if bare:
            res = []
            rest = [(k, d) for k, d in rest if k in (0xE0, 0xEE) or (k == 0xE2 and d.startswith(b"ICC_PROFILE")) or not (0xE0 <= k <= 0xEF or k == 0xFE)]
            tail = b[at : _picture_end(b, at)]
        new = [(0xE1, exif)] if exif else []
        if xmp and len(XAP + xmp) < 65530:
            new.append((0xE1, XAP + xmp))
        if iptc:
            res.append((0x0404, b"\0\0", iptc))
        if res and len(irb := IRB + _pack_resources(res)) < 65530:
            new.append((0xED, irb))
        i = 1 if rest and rest[0][0] == 0xE0 else 0
        return b"\xff\xd8" + b"".join(b"\xff" + bytes((k,)) + struct.pack(">H", len(d) + 2) + d for k, d in (*rest[:i], *new, *rest[i:])) + tail
    if b[:8] == b"\x89PNG\r\n\x1a\n":
        old = [(n, d) for n, d in _chunks(b) if not (n == b"eXIf" or n == b"iTXt" and d.startswith(b"XML:com.adobe.xmp\0") or n in (b"zTXt", b"tEXt") and d.startswith(b"Raw profile type"))]
        if bare:
            old = [(n, d) for n, d in old if n not in (b"tEXt", b"zTXt", b"iTXt", b"tIME")]
        new = [(b"eXIf", exif[6:])] if exif else []
        if xmp:
            new.append((b"iTXt", b"XML:com.adobe.xmp\0\0\0\0\0" + xmp))
        i = next(j for j, (n, _) in enumerate(old) if n in (b"IDAT", b"PLTE"))
        return b[:8] + b"".join(struct.pack(">I", len(d)) + n + d + struct.pack(">I", zlib.crc32(n + d)) for n, d in (*old[:i], *new, *old[i:]))
    if b[:4] == b"RIFF" and b[8:12] == b"WEBP":
        return _put_webp(b, exif, xmp)
    if b[:4] in (b"II*\0", b"MM\0*"):
        return _put_tiff(b, m, xmp, iptc)
    raise UserError("The metadata of this file type cannot be changed without saving the picture again")


def _put_webp(b: bytes, exif: bytes | None, xmp: bytes | None) -> bytes:
    parts = [(n, d) for n, d in _riff(b) if n not in (b"EXIF", b"XMP ")]
    first = parts[0]
    if first[0] != b"VP8X":
        d = first[1]
        if first[0] == b"VP8L":
            v = struct.unpack("<I", d[1:5])[0]
            w, h, alpha = (v & 0x3FFF) + 1, (v >> 14 & 0x3FFF) + 1, v >> 28 & 1
        else:
            w, h, alpha = struct.unpack("<H", d[6:8])[0] & 0x3FFF, struct.unpack("<H", d[8:10])[0] & 0x3FFF, 0
        parts.insert(0, (b"VP8X", bytes((alpha << 4, 0, 0, 0)) + (w - 1).to_bytes(3, "little") + (h - 1).to_bytes(3, "little")))
    flags = parts[0][1][0] & ~0x0C | (8 if exif else 0) | (4 if xmp else 0)
    parts[0] = (b"VP8X", bytes((flags,)) + parts[0][1][1:])
    parts += [(b"EXIF", exif[6:])] if exif else []
    parts += [(b"XMP ", xmp)] if xmp else []
    body = b"WEBP" + b"".join(n + struct.pack("<I", len(d)) + d + b"\0" * (len(d) % 2) for n, d in parts)
    return b"RIFF" + struct.pack("<I", len(body)) + body


def _put_tiff(b: bytes, m: Meta, xmp: bytes | None, iptc: bytes | None) -> bytes:
    """A new directory at the end of the file points to the old picture data; old metadata is overwritten with zeros."""
    e, at = _header(b)
    spans: list[tuple[int, int, int]] = []
    d, following, _ = _read(b, at, e, None, spans)
    if following:
        raise UserError("This TIFF holds several pictures")
    buf = bytearray(b)
    inside = {t for v in d.values() if isinstance(v[2], dict) for t in v[2]}
    for tag, x, y in spans:
        if tag in ABOUT | {700, 33723, 34377} or (tag in inside and tag not in d) or (tag == 0 and x != at):
            buf[x:y] = bytes(y - x)
    new = {t: v for t, v in d.items() if t not in (ABOUT - {274, 282, 283, 296}) | {700, 33723, 34377}}
    about = m.exif if m.order == e else _swap(m.exif, m.order, e)
    new |= {t: v for t, v in about.items() if t not in (282, 283, 296) or t not in new}
    if xmp:
        new[700] = (1, len(xmp), xmp)
    if iptc:
        new[33723] = (7, len(iptc), iptc)
    pos = _append(buf, new, e, m.maker_at)
    buf[4:8] = struct.pack(e + "I", pos)
    return bytes(buf)


def _swap(d: Ifd, a: str, b: str) -> Ifd:
    """Entries in the other byte order."""
    out: Ifd = {}
    for t, (typ, n, v) in d.items():
        if isinstance(v, dict):
            out[t] = (typ, n, _swap(v, a, b))
            continue
        unit = {3: 2, 8: 2, 4: 4, 9: 4, 5: 4, 10: 4, 11: 4, 12: 8}.get(typ, 1)
        out[t] = (typ, n, b"".join(v[i : i + unit][::-1] for i in range(0, len(v), unit)) if unit > 1 else v)
    return out


def with_profile(b: bytes, icc: bytes, dpi: float | None) -> bytes:
    """A TIFF with an ICC profile and a resolution, for writers that leave them out."""
    e, at = _header(b)
    d, following, _ = _read(b, at, e)
    d[34675] = (7, len(icc), icc)
    if dpi:
        r = struct.pack(e + "II", round(dpi * 100), 100)
        d |= {282: (5, 1, r), 283: (5, 1, r), 296: (3, 1, struct.pack(e + "H", 2))}
    buf = bytearray(b)
    buf[4:8] = struct.pack(e + "I", _append(buf, d, e, 0, following))
    return bytes(buf)
