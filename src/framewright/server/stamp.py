"""Fingerprint of the installed source."""

import hashlib
from pathlib import Path


def code_stamp() -> str:
    fs = sorted(Path(__file__).resolve().parent.parent.rglob("*.py"))
    return hashlib.sha1(repr([(str(f), f.stat().st_mtime) for f in fs]).encode()).hexdigest()[:12]
