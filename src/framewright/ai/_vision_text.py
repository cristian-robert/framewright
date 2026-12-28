"""Words to pictures: text-to-box detection (Grounding DINO) and picture/text embeddings (SigLIP 2)."""

from __future__ import annotations

from functools import lru_cache
from typing import Any

import numpy as np

from ..core.errors import UserError
from . import _vision_models as M
from ._vision_apple import onnx
from ._vision_util import iou
from .models import ensure

MEAN, STD = np.array([0.485, 0.456, 0.406], np.float32), np.array([0.229, 0.224, 0.225], np.float32)


@lru_cache(2)
def _tokenizer(name: str) -> Any:
    try:
        from tokenizers import Tokenizer
    except ImportError:
        raise UserError("Text search needs the tokenizers package", "Run: ./setup.sh ai") from None
    return Tokenizer.from_file(str(ensure(name)))


def find(img: np.ndarray, text: str, progress: M.Progress = None, threshold: float = 0.25) -> list[dict[str, Any]]:
    """Boxes (0..1) that match a description, best first. Several things can be asked for with commas."""
    import cv2

    s = onnx(ensure("grounding-dino-tiny", progress))
    tok = _tokenizer("grounding-dino-tiny:tokenizer")
    phrases = [q.strip().lower() for q in text.replace(".", ",").split(",") if q.strip()]
    if not phrases:
        return []
    e = tok.encode(" . ".join(phrases) + " .")
    x = cv2.resize(img[..., :3], (800, 800), interpolation=cv2.INTER_AREA if img.shape[1] > 800 else cv2.INTER_LINEAR)
    x = ((x[..., ::-1].astype(np.float32) / 255 - MEAN) / STD).transpose(2, 0, 1)[None]
    n = len(e.ids)
    ids = np.array([e.ids], np.int64)
    logits, boxes = s.run(None, {"pixel_values": x, "input_ids": ids, "token_type_ids": np.zeros((1, n), np.int64), "attention_mask": np.ones((1, n), np.int64), "pixel_mask": np.ones((1, 800, 800), np.int64)})
    prob = 1 / (1 + np.exp(-logits[0, :, :n].astype(np.float64)))
    # tokens of each phrase lie between the full stops
    dot = tok.token_to_id(".")
    spans: list[list[int]] = [[]]
    for i, v in enumerate(e.ids[1:-1], 1):
        if v == dot:
            spans.append([])
        else:
            spans[-1].append(i)
    hits: list[dict[str, Any]] = []
    for name, sp in zip(phrases, [q for q in spans if q]):
        sc = prob[:, sp].max(1)
        for k in np.argsort(-sc)[:60]:
            if sc[k] < threshold:
                break
            cx, cy, w, h = boxes[0, k]
            b = [float(np.clip(v, 0, 1)) for v in (cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2)]
            if all(iou(b, o["box"]) < 0.7 for o in hits if o["label"] == name):
                hits.append({"label": name, "score": round(float(sc[k]), 3), "box": [round(v, 4) for v in b]})
    return sorted(hits, key=lambda o: -o["score"])


def embed_pictures(imgs: list[np.ndarray], progress: M.Progress = None) -> np.ndarray:
    """Unit vectors for BGR pictures of 224 x 224."""
    s = onnx(ensure("siglip2-base:vision", progress), keep=3)
    x = np.stack([(i[..., 2::-1].astype(np.float32) / 127.5 - 1).transpose(2, 0, 1) for i in imgs])
    v = np.concatenate([s.run(["pooler_output"], {"pixel_values": x[k : k + 1]})[0] for k in range(len(x))])
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def embed_texts(texts: list[str], progress: M.Progress = None) -> np.ndarray:
    s = onnx(ensure("siglip2-base:text", progress), keep=3)
    tok = _tokenizer("siglip2-base:tokenizer")
    out = []
    for t in texts:
        ids = [i for i in tok.encode(t.lower().strip(), add_special_tokens=False).ids if i > 2][:63] + [1]
        out.append(s.run(["pooler_output"], {"input_ids": np.array([ids + [0] * (64 - len(ids))], np.int64)})[0][0])
    v = np.stack(out)
    return v / np.linalg.norm(v, axis=1, keepdims=True)
