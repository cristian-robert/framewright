"""ACE-Step 1.5 turbo on MLX, from the published weights: words in, 48 kHz stereo out. Text-to-music and seamless loops.

Follows the reference implementation, https://github.com/ace-step/ACE-Step-1.5, (c) 2026 ACEStep, MIT licence (ACE-STEP-LICENSE): the prompt layout, the condition
encoder, the diffusion transformer, the sampler with its wavelet correction and the Oobleck decoder.
"""

from __future__ import annotations

import json
import math
import os
import zipfile
from collections.abc import Callable
from typing import Any

import numpy as np

from ..core.errors import UserError
from . import _music_models
from . import _speech_models as models
from .models import ensure

RATE, HOP, FPS = 48000, 1920, 25  # one latent frame is 1920 samples
SHIFT = 3.0
STEPS = 8
CACHE = 4 << 30  # MLX keeps freed memory by size and every length has new sizes: without a limit a series of tracks takes all there is
MOST = min(24 << 30, int(0.6 * os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")))
PIECE = 250  # latent frames per decoded piece
Tell = Callable[[float, str], None]


# --------------------------------------------------------------------------- layers, as functions over the weights


class Net:
    """The weights by their published names, and the few layers the model is made of."""

    def __init__(self, w: dict[str, Any], cfg: dict[str, Any]):
        self.w, self.cfg = w, cfg
        self.heads, self.kv, self.dim = cfg["num_attention_heads"], cfg["num_key_value_heads"], cfg["head_dim"]
        self.eps, self.window = cfg["rms_norm_eps"], cfg.get("sliding_window") or 128
        self.ropes: dict[int, tuple[Any, Any]] = {}
        self.masks: dict[int, Any] = {}

    def linear(self, name: str, x: Any) -> Any:
        y = x @ self.w[f"{name}.weight"].T
        return y + self.w[f"{name}.bias"] if f"{name}.bias" in self.w else y

    def norm(self, name: str, x: Any) -> Any:
        import mlx.core as mx

        return mx.fast.rms_norm(x, self.w[f"{name}.weight"], self.eps)

    def rope(self, n: int) -> tuple[Any, Any]:
        import mlx.core as mx

        if n not in self.ropes:
            f = 1.0 / (self.cfg["rope_theta"] ** (mx.arange(0, self.dim, 2).astype(mx.float32) / self.dim))
            a = mx.arange(n).astype(mx.float32)[:, None] * f[None]
            a = mx.concatenate([a, a], axis=-1)
            self.ropes[n] = (mx.cos(a), mx.sin(a))
        return self.ropes[n]

    def near(self, n: int, dtype: Any) -> Any:
        """Sliding attention: every place sees the window on both sides of it."""
        import mlx.core as mx

        if n not in self.masks:
            i = mx.arange(n)
            self.masks[n] = mx.where(mx.abs(i[:, None] - i[None]) <= self.window, 0.0, -1e9).astype(dtype)[None, None]
        return self.masks[n]

    def attend(self, name: str, x: Any, other: Any = None, local: bool = False, kept: dict[str, Any] | None = None) -> Any:
        import mlx.core as mx

        b, n, _ = x.shape

        def split(y: Any, heads: int) -> Any:
            return y.reshape(b, -1, heads, self.dim)

        q = self.norm(f"{name}.q_norm", split(self.linear(f"{name}.q_proj", x), self.heads)).transpose(0, 2, 1, 3)
        if kept is not None and name in kept:
            k, v = kept[name]
        else:
            src = x if other is None else other
            k = self.norm(f"{name}.k_norm", split(self.linear(f"{name}.k_proj", src), self.kv)).transpose(0, 2, 1, 3)
            v = split(self.linear(f"{name}.v_proj", src), self.kv).transpose(0, 2, 1, 3)
            if kept is not None and other is not None:
                kept[name] = (k, v)  # the words do not change from step to step
        if other is None:
            cos, sin = self.rope(n)

            def turn(y: Any) -> Any:
                h = y.shape[-1] // 2
                return (y * cos + mx.concatenate([-y[..., h:], y[..., :h]], axis=-1) * sin).astype(y.dtype)

            q, k = turn(q), turn(k)
        out = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.dim**-0.5, mask=self.near(n, x.dtype) if local else None)
        return self.linear(f"{name}.o_proj", out.transpose(0, 2, 1, 3).reshape(b, n, -1))

    def mlp(self, name: str, x: Any) -> Any:
        from mlx import nn

        return self.linear(f"{name}.down_proj", nn.silu(self.linear(f"{name}.gate_proj", x)) * self.linear(f"{name}.up_proj", x))

    def encoder(self, name: str, x: Any, layers: int) -> Any:
        x = self.linear(f"{name}.embed_tokens", x)
        for i in range(layers):
            p = f"{name}.layers.{i}"
            x = x + self.attend(f"{p}.self_attn", self.norm(f"{p}.input_layernorm", x), local=self.cfg["layer_types"][i] == "sliding_attention")
            x = x + self.mlp(f"{p}.mlp", self.norm(f"{p}.post_attention_layernorm", x))
        return self.norm(f"{name}.norm", x)

    def clock(self, name: str, t: Any, dtype: Any) -> tuple[Any, Any]:
        import mlx.core as mx
        from mlx import nn

        a = (t * 1000.0)[:, None] * mx.exp(-math.log(10000) * mx.arange(128).astype(mx.float32) / 128)[None]
        e = self.linear(f"{name}.linear_2", nn.silu(self.linear(f"{name}.linear_1", mx.concatenate([mx.cos(a), mx.sin(a)], axis=-1).astype(dtype))))
        return e, self.linear(f"{name}.time_proj", nn.silu(e)).reshape(e.shape[0], 6, -1)

    def velocity(self, x: Any, t: float, words: Any, context: Any, kept: dict[str, Any]) -> Any:
        """One look of the diffusion transformer at the noisy latent."""
        import mlx.core as mx

        dtype, n = words.dtype, x.shape[1]
        now = mx.array([t], mx.float32)
        e0, p0 = self.clock("decoder.time_embed", now, dtype)
        e1, p1 = self.clock("decoder.time_embed_r", now - now, dtype)
        step, temb = p0 + p1, e0 + e1
        h = mx.concatenate([context, x], axis=-1).astype(dtype)
        if n % 2:
            h = mx.concatenate([h, mx.zeros((1, 1, h.shape[2]), dtype)], axis=1)
        h = mx.conv1d(h, self.w["decoder.proj_in.1.weight"], stride=2) + self.w["decoder.proj_in.1.bias"]
        if "words" not in kept:
            kept["words"] = self.linear("decoder.condition_embedder", words)
        for i in range(self.cfg["num_hidden_layers"]):
            p = f"decoder.layers.{i}"
            s1, k1, g1, s2, k2, g2 = mx.split(self.w[f"{p}.scale_shift_table"] + step, 6, axis=1)
            h = h + self.attend(f"{p}.self_attn", self.norm(f"{p}.self_attn_norm", h) * (1 + k1) + s1, local=self.cfg["layer_types"][i] == "sliding_attention") * g1
            h = h + self.attend(f"{p}.cross_attn", self.norm(f"{p}.cross_attn_norm", h), kept["words"], kept=kept)
            h = h + self.mlp(f"{p}.mlp", self.norm(f"{p}.mlp_norm", h) * (1 + k2) + s2) * g2
        s, k = mx.split(self.w["decoder.scale_shift_table"] + temb[:, None], 2, axis=1)
        h = self.norm("decoder.norm_out", h) * (1 + k) + s
        h = mx.conv_transpose1d(h, self.w["decoder.proj_out.1.weight"], stride=2) + self.w["decoder.proj_out.1.bias"]
        return h[:, :n].astype(mx.float32)


class Sound:
    """The Oobleck decoder: latent frames to samples."""

    UP = (10, 6, 4, 4, 2)

    def __init__(self, w: dict[str, Any]):
        self.w = w

    def snake(self, name: str, x: Any) -> Any:
        import mlx.core as mx

        a, b = mx.exp(self.w[f"{name}.alpha"]), mx.exp(self.w[f"{name}.beta"])
        return x + mx.sin(a * x) ** 2 / (b + 1e-9)

    def conv(self, name: str, x: Any, pad: int = 0, dilation: int = 1) -> Any:
        import mlx.core as mx

        y = mx.conv1d(x, self.w[f"{name}.weight"], padding=pad, dilation=dilation)
        return y + self.w[f"{name}.bias"] if f"{name}.bias" in self.w else y

    def decode(self, z: Any) -> Any:
        import mlx.core as mx

        x = self.conv("decoder.conv1", z, 3)
        for i, up in enumerate(self.UP):
            p = f"decoder.block.{i}"
            x = mx.conv_transpose1d(self.snake(f"{p}.snake1", x), self.w[f"{p}.conv_t1.weight"], stride=up, padding=math.ceil(up / 2)) + self.w[f"{p}.conv_t1.bias"]
            for j, d in ((1, 1), (2, 3), (3, 9)):
                r = f"{p}.res_unit{j}"
                x = x + self.conv(f"{r}.conv2", self.snake(f"{r}.snake2", self.conv(f"{r}.conv1", self.snake(f"{r}.snake1", x), 3 * d, d)))
            mx.eval(x)
        return self.conv("decoder.conv2", self.snake("decoder.snake1", x), 3)


# --------------------------------------------------------------------------- loading


def _silence() -> np.ndarray:
    """The latent of silence, 64 numbers per frame, out of the .pt file without running anything in it."""
    with zipfile.ZipFile(ensure("ace-step:silence")) as z:
        names = [n for n in z.namelist() if n.rsplit("/", 2)[-2] == "data"]
        raw = max((z.read(n) for n in names), key=len)
    a = np.frombuffer(raw, np.float32)
    return a.reshape(64, -1).T.copy()  # stored as channels x time


def _load() -> tuple[Net, Sound, Any, Any, np.ndarray]:
    import mlx.core as mx
    from mlx_lm.models import qwen3
    from tokenizers import Tokenizer

    cfg = json.loads(ensure("ace-step:config").read_text())
    cfg.setdefault("head_dim", cfg["hidden_size"] // cfg["num_attention_heads"])
    raw: Any = mx.load(str(ensure("ace-step")))
    w = {k: v.astype(mx.bfloat16) for k, v in raw.items() if k.startswith(("decoder.", "encoder."))}
    w["decoder.proj_in.1.weight"] = w["decoder.proj_in.1.weight"].swapaxes(1, 2)
    w["decoder.proj_out.1.weight"] = w["decoder.proj_out.1.weight"].transpose(1, 2, 0)
    mx.eval(w)
    net = Net(w, cfg)

    raw = mx.load(str(ensure("ace-step:vae")))
    v: dict[str, Any] = {}
    for k, x in raw.items():
        if not k.startswith("decoder."):
            continue
        if k.endswith(".weight_g"):
            base = k.removesuffix(".weight_g")
            d = raw[f"{base}.weight_v"]
            y = x * d / (mx.sqrt((d.reshape(d.shape[0], -1) ** 2).sum(1)).reshape(x.shape) + 1e-9)
            v[f"{base}.weight"] = y.transpose(1, 2, 0) if "conv_t1" in base else y.swapaxes(1, 2)
        elif k.endswith((".alpha", ".beta")):
            v[k] = x.reshape(-1)
        elif not k.endswith(".weight_v"):
            v[k] = x
    mx.eval(v)

    args = qwen3.ModelArgs.from_dict(json.loads(ensure("ace-step:words-config").read_text()))
    text = qwen3.Model(args)
    raw = mx.load(str(ensure("ace-step:words")))
    text.load_weights([(k if k.startswith("model.") else f"model.{k}", x) for k, x in raw.items() if "lm_head" not in k])
    text.eval()
    mx.eval(text.parameters())
    return net, Sound(v), text, Tokenizer.from_file(str(ensure("ace-step:tokens"))), _silence()


def fetch(tell: Tell) -> None:
    """Download what is missing, 6.3 GB the first time."""
    models.need("mlx_lm", "mlx-lm")
    for i, k in enumerate(_music_models.FILES):
        ensure(k, lambda f, m, i=i: tell((i + f) / len(_music_models.FILES), m))


def release() -> None:
    """Give the memory back, about 5 GB for the model alone. Loading it again takes a few seconds."""
    models.unload("ace-step")


def _room() -> None:
    import mlx.core as mx

    used = mx.get_active_memory() + mx.get_cache_memory()
    if used > MOST:
        raise UserError(f"Making this music took {used / 2**30:.0f} GB of memory and was stopped; the limit is {MOST / 2**30:.0f} GB", "Ask for a shorter track and lengthen it with media_tool remix_music")


def _all() -> tuple[Net, Sound, Any, Any, np.ndarray]:
    return models.warm("ace-step", _load)


# --------------------------------------------------------------------------- generation


def prompt(caption: str, seconds: float, bpm: int | None, key: str | None, meter: str | None) -> str:
    return (
        "# Instruction\nFill the audio semantic mask based on the given conditions:\n\n"
        f"# Caption\n{caption}\n\n# Metas\n- bpm: {bpm or 'N/A'}\n- timesignature: {meter or 'N/A'}\n- keyscale: {key or 'N/A'}\n- duration: {int(seconds)} seconds\n<|endoftext|>\n"
    )


def _words(net: Net, text: Any, tok: Any, silence: np.ndarray, caption: str, lyrics: str) -> Any:
    """The packed conditions: lyrics, timbre (always none), description."""
    import mlx.core as mx

    ids = mx.array([tok.encode(caption).ids[:256]])
    sing = mx.array([tok.encode(lyrics).ids[:2048]])
    told = net.linear("encoder.text_projector", text.model(ids).astype(mx.bfloat16))
    sung = net.encoder("encoder.lyric_encoder", text.model.embed_tokens(sing).astype(mx.bfloat16), net.cfg["num_lyric_encoder_hidden_layers"])
    like = net.encoder("encoder.timbre_encoder", mx.array(silence[None, :750]).astype(mx.bfloat16), net.cfg["num_timbre_encoder_hidden_layers"])[:, :1]
    out = mx.concatenate([sung, like, told], axis=1)
    mx.eval(out)
    return out


def _correct(x: Any, clean: Any, t: float) -> Any:
    """The reference's correction in the wavelet domain: push the slow and fast parts away from the predicted end a little."""
    import mlx.core as mx

    n = x.shape[1]
    if n % 2:
        x, clean = (mx.concatenate([v, mx.zeros_like(v[:, :1])], axis=1) for v in (x, clean))
    lo, hi = x[:, ::2] + x[:, 1::2], x[:, ::2] - x[:, 1::2]
    cl, ch = clean[:, ::2] + clean[:, 1::2], clean[:, ::2] - clean[:, 1::2]
    lo, hi = lo + 0.05 * t * (lo - cl), hi + 0.02 * (1 - t) * (hi - ch)
    return mx.stack([(lo + hi) / 2, (lo - hi) / 2], axis=2).reshape(x.shape)[:, :n]


def _paint(net: Net, words: Any, context: Any, noise: Any, tell: Callable[[float], None], keep: tuple[Any, Any] | None = None) -> Any:
    """Noise to latent in eight steps. ``keep``: (latent, mask) of what must stay, for a repaint."""
    import mlx.core as mx

    ts = [SHIFT * v / (1 + (SHIFT - 1) * v) for v in (1 - i / STEPS for i in range(STEPS))]
    x, kept = noise, {}
    for i, t in enumerate(ts):
        v = net.velocity(x, t, words, context, kept)
        clean = x - v * t
        after = ts[i + 1] if i + 1 < STEPS else 0.0
        x = _correct(x - v * (t - after), clean, t)
        if keep is not None:
            old, mine = keep
            x = mx.where(mine, x, after * noise + (1 - after) * old)
        mx.eval(x)
        _room()
        tell((i + 1) / STEPS)
    return x


def make(caption: str, seconds: float, seed: int, tell: Tell, bpm: int | None = None, key: str | None = None, meter: str | None = None, loop: bool = False, lyrics: str = "", language: str = "unknown") -> np.ndarray:
    """Stereo samples of exactly ``seconds``. With ``loop`` the end runs into the beginning. Without lyrics it is instrumental."""
    import mlx.core as mx

    if not 5 <= seconds <= 600:
        raise UserError(f"{seconds:g} s is outside 5..600 s", "The model writes pieces between 5 seconds and 10 minutes")
    if loop and abs(seconds * FPS - round(seconds * FPS)) > 1e-6:
        raise ValueError("a loop has to be a whole number of latent frames, or its end is cut off")
    mx.set_cache_limit(CACHE)
    net, sound, text, tok, silence = _all()
    try:
        return _make(net, sound, text, tok, silence, caption, seconds, seed, tell, bpm, key, meter, loop, lyrics, language)
    finally:
        net.masks.clear()
        net.ropes.clear()
        mx.clear_cache()


def _make(
    net: Net, sound: Sound, text: Any, tok: Any, silence: np.ndarray, caption: str, seconds: float, seed: int, tell: Tell, bpm: int | None, key: str | None, meter: str | None, loop: bool, lyrics: str, language: str
) -> np.ndarray:
    import mlx.core as mx

    n = math.ceil(seconds * FPS - 1e-9)
    tell(0.1, "reading the description")
    words = _words(net, text, tok, silence, prompt(caption, seconds, bpm, key, meter), f"# Languages\n{language}\n\n# Lyric\n{lyrics or '[Instrumental]'}<|endoftext|>")
    mx.random.seed(seed)
    still = mx.array(np.tile(silence, (math.ceil(n / len(silence)), 1))[None, :n])
    part = 0.55 if loop else 0.75
    x = _paint(net, words, mx.concatenate([still, mx.ones(still.shape)], axis=-1), mx.random.normal((1, n, 64)), lambda f: tell(0.1 + part * f, "writing the music"))
    if loop:  # turn it so that end and beginning meet in the middle, and let the model write that place again
        half, w = n // 2, int(np.clip(round(0.12 * n), 25, 100))
        x = mx.roll(x, half, axis=1)
        mine = np.zeros((1, n, 1), bool)
        mine[:, half - w : half + w] = True
        m = mx.array(mine)
        context = mx.concatenate([mx.where(m, still, x), mx.broadcast_to(m.astype(mx.float32), x.shape)], axis=-1)
        x = _paint(net, words, context, mx.random.normal((1, n, 64)), lambda f: tell(0.65 + 0.2 * f, "closing the loop"), (x, m))
        x = mx.roll(x, -half, axis=1)
    return _decode(sound, x, round(seconds * RATE), loop, lambda f: tell(0.85 + 0.15 * f, "making the sound"))


def _decode(sound: Sound, x: Any, samples: int, loop: bool, tell: Callable[[float], None]) -> np.ndarray:
    """In pieces with overlap, so that long tracks do not need much memory."""
    import mlx.core as mx

    n, piece, side = x.shape[1], PIECE, 24  # the decoder looks about 10 frames to each side
    out = np.zeros((n * HOP, 2), np.float32)
    for a in range(0, n, piece):
        b = min(n, a + piece)
        lo, hi = a - side, b + side
        z = x[:, mx.array(np.arange(lo, hi) % n)] if loop else x[:, max(0, lo) : min(n, hi)]
        first = side if loop else a - max(0, lo)
        y = np.array(sound.decode(z)[0], np.float32)
        out[a * HOP : b * HOP] = y[first * HOP : (first + b - a) * HOP]
        _room()
        tell(b / n)
    return out[:samples]
