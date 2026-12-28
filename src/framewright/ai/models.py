"""Model files: one manifest, downloaded on first use into the models folder."""

from __future__ import annotations

import hashlib
import shutil
import tarfile
import zipfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from ..core.errors import UserError
from ..core.paths import models_dir

KEEP_FREE_GB = 8.0


@dataclass(frozen=True)
class Model:
    name: str
    url: str
    mb: float
    licence: str
    file: str = ""  # path inside the models folder; default models/<name>/<basename>
    unpack: bool = False  # .tar.bz2 / .zip
    sha256: str = ""

    @property
    def path(self) -> Path:
        return models_dir() / (self.file or f"{self.name}/{self.url.rsplit('/', 1)[-1].split('?')[0]}")


MANIFEST: dict[str, Model] = {}


def register(*ms: Model) -> None:
    for m in ms:
        MANIFEST[m.name] = m


def have(name: str) -> bool:
    return MANIFEST[name].path.exists()


def ensure(name: str, progress: Callable[[float, str], None] | None = None) -> Path:
    """Path of a model file, downloading it when missing."""
    import httpx

    m = MANIFEST.get(name)
    if m is None:
        raise UserError(f"Unknown model {name!r}")
    if m.path.exists():
        return m.path
    root = models_dir()
    free = shutil.disk_usage(root).free / 1e9
    if free - m.mb * (2 if m.unpack else 1) / 1000 < KEEP_FREE_GB:
        raise UserError(f"Not enough disk space for model {name} ({m.mb:.0f} MB): {free:.1f} GB free", f"Framewright keeps {KEEP_FREE_GB:.0f} GB free. Clear space or set FRAMEWRIGHT_MODELS to another disk.")
    dest = root / name / m.url.rsplit("/", 1)[-1].split("?")[0] if m.unpack else m.path
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    try:
        with httpx.stream("GET", m.url, follow_redirects=True, timeout=60) as r:
            r.raise_for_status()
            total = int(r.headers.get("content-length") or m.mb * 1e6)
            got = 0
            h = hashlib.sha256()
            with part.open("wb") as f:
                for chunk in r.iter_bytes(1 << 20):
                    f.write(chunk)
                    h.update(chunk)
                    got += len(chunk)
                    if progress:
                        progress(got / total, f"downloading {name} ({got / 1e6:.0f}/{total / 1e6:.0f} MB)")
    except httpx.HTTPError as e:
        part.unlink(missing_ok=True)
        raise UserError(f"Could not download model {name}: {e}", "Check the internet connection and try again.") from None
    if m.sha256 and h.hexdigest() != m.sha256:
        part.unlink(missing_ok=True)
        raise UserError(f"Model {name} failed its checksum")
    part.replace(dest)
    if m.unpack:
        # unpack aside and move into place last, so an interrupted run never looks installed
        folder = root / name
        tmp = root / f".{name}.unpack"
        shutil.rmtree(tmp, ignore_errors=True)
        tmp.mkdir()
        if dest.suffix == ".zip":
            with zipfile.ZipFile(dest) as z:
                for n in z.namelist():
                    if Path(n).is_absolute() or ".." in Path(n).parts:
                        raise UserError(f"Unsafe path in archive {name}")
                z.extractall(tmp)
        else:
            with tarfile.open(dest) as t:
                t.extractall(tmp, filter="data")
        for f in tmp.iterdir():
            target = folder / f.name
            if target.exists():
                shutil.rmtree(target) if target.is_dir() else target.unlink()
            shutil.move(f, target)
        shutil.rmtree(tmp, ignore_errors=True)
        dest.unlink()
        if not m.path.exists():
            raise UserError(f"Archive for {name} did not contain {m.path}")
    return m.path


def listing() -> list[dict[str, object]]:
    return [{"name": m.name, "mb": m.mb, "licence": m.licence, "installed": m.path.exists()} for m in MANIFEST.values()]
