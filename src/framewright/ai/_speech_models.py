"""Model files of the speech and audio tools, and the loaders that keep them warm."""

from __future__ import annotations

import gc
import sys
import threading
from collections import OrderedDict
from collections.abc import Callable
from pathlib import Path
from typing import Any

from ..core.errors import UserError
from .models import MANIFEST, Model, ensure, register

HF = "https://huggingface.co"
SHERPA = "https://github.com/k2-fsa/sherpa-onnx/releases/download"


def _hf(prefix: str, repo: str, rev: str, licence: str, files: dict[str, tuple[float, str]]) -> None:
    """One manifest entry per file, all in models/<prefix>/ ; the first file carries the bare name."""
    for i, (f, (mb, sha)) in enumerate(files.items()):
        base = f.rsplit("/", 1)[-1]
        register(Model(prefix if i == 0 else f"{prefix}/{base}", f"{HF}/{repo}/resolve/{rev}/{f}", mb, licence, file=f"{prefix}/{base}", sha256=sha))


_hf("parakeet-v3", "aitytech/Parakeet-TDT-0.6B-v3-MLX-FP16", "0fdbd4731a3f5507e7f5a35a57009b95542e5ff6", "CC-BY-4.0", {
    "model.safetensors": (1254, "038b0263daa4193fa42768b9ba368f5c06fae25aa1e9e6a400997811be82a09c"),
    "config.json": (0.3, ""),
})  # fmt: skip
_hf("whisper-turbo", "mlx-community/whisper-large-v3-turbo", "a4aaeec0636e6fef84abdcbe3544cb2bf7e9f6fb", "MIT", {
    "weights.safetensors": (1614, "951ed3fc1203e6a62467abb2144a96ce7eafca8fa77e3704fdb8635ff3e7f8a6"),
    "config.json": (0.1, ""),
})  # fmt: skip
_hf("whisper-large", "mlx-community/whisper-large-v3-mlx-4bit", "d12b5d0043a6fe0c59af321617fba041d4e8e0c8", "MIT", {
    "weights.npz": (974, "3bfa3c4e42344ea87a5b81a73992a867088ae076d377042e384b657adea81db9"),
    "config.json": (0.1, ""),
})  # fmt: skip
_hf("translategemma-4b", "mlx-community/translategemma-4b-it-4bit", "5788ec08c047f3f2e17808101b8d9566ac930d58", "Gemma terms", {
    "model.safetensors": (2183, "113acb0c29997a3015af84bec2c8f967cb7b15f8959d1c26b9628b921e324c40"),
    "model.safetensors.index.json": (0.1, ""),
    "config.json": (0.1, ""),
    "generation_config.json": (0.1, ""),
    "chat_template.jinja": (0.1, ""),
    "tokenizer.json": (33.4, "4667f2089529e8e7657cfb6d1c19910ae71ff5f28aa7ab2ff2763330affad795"),
    "tokenizer_config.json": (1.2, ""),
    "added_tokens.json": (0.1, ""),
    "special_tokens_map.json": (0.1, ""),
})  # fmt: skip
_hf("htdemucs", "ssmall256/demucs-mlx", "main", "MIT", {
    "htdemucs.safetensors": (168, "339d267a7a6983a11eedbdc00413c602a65e9b9103f695fb5c2b2a481cd9d297"),
    "htdemucs_config.json": (0.1, "23657b19db14771aecf366ceedbf846c1386836c10043c97f4569acf05526b78"),
})  # fmt: skip
register(
    Model("silero-vad", f"{SHERPA}/asr-models/silero_vad.onnx", 0.7, "MIT", sha256="9e2449e1087496d8d4caba907f23e0bd3f78d91fa552479bb9c23ac09cbb1fd6"),
    Model("pyannote-seg", f"{SHERPA}/speaker-segmentation-models/sherpa-onnx-pyannote-segmentation-3-0.tar.bz2", 7, "MIT", file="pyannote-seg/sherpa-onnx-pyannote-segmentation-3-0/model.onnx", unpack=True),
    Model("speaker-embed", f"{SHERPA}/speaker-recongition-models/wespeaker_en_voxceleb_resnet34_LM.onnx", 26.5, "CC-BY-4.0 (VoxCeleb)", sha256="ce2c5db3fb2c438f1d58de35577c951bc27ea0d41ef74968de4a480a1a59e39b"),
    Model("beat-this", "https://cloud.cp.jku.at/public.php/dav/files/7ik4RrBKTS273gp/small0.ckpt", 8.5, "MIT", file="beat-this/small0.ckpt"),
)  # fmt: skip


def folder(name: str, progress: Callable[[float, str], None] | None = None) -> Path:
    """Folder holding every file of a model, downloading what is missing."""
    p = ensure(name, progress)
    for k in [k for k in MANIFEST if k.startswith(name + "/")]:
        ensure(k, progress)
    return p.parent


# Two loaded models at most: speech models are 1-2.5 GB each and share memory with the renderer.
_warm: OrderedDict[str, Any] = OrderedDict()
_lock = threading.RLock()
KEEP = 2
CACHE = 4 << 30  # what MLX may hold on to between two calculations; without a limit it keeps nearly all the memory of the Mac


def warm(key: str, make: Callable[[], Any]) -> Any:
    with _lock:
        if key in _warm:
            _warm.move_to_end(key)
            return _warm[key]
        while len(_warm) >= KEEP:
            _warm.popitem(last=False)
            _free()
        v = _warm[key] = make()
        mx = sys.modules.get("mlx.core")
        if mx is not None:
            mx.set_cache_limit(CACHE)
        return v


def is_warm(key: str) -> bool:
    return key in _warm


def unload(key: str | None = None) -> None:
    with _lock:
        if key is None:
            _warm.clear()
        else:
            _warm.pop(key, None)
        _free()


def rest() -> None:
    """Between two items: give back what the last calculation needed, keep the models."""
    mx = sys.modules.get("mlx.core")
    if mx is not None:
        mx.clear_cache()


def _free() -> None:
    whisper = sys.modules.get("mlx_whisper.transcribe")
    if whisper is not None and not any(m is whisper.ModelHolder.model for m in _warm.values()):
        whisper.ModelHolder.model = None  # it keeps its own reference
    gc.collect()
    rest()


def need(module: str, package: str) -> Any:
    import importlib

    try:
        return importlib.import_module(module)
    except ImportError as e:
        raise UserError(f"The Python package {package} is not installed ({e})", f"Install it with: uv pip install '{package}'") from None
