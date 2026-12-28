"""Core audio effects. More live in fx_*.py modules, imported at the end."""

from __future__ import annotations

import importlib
import pkgutil

import numpy as np
import pedalboard as pb

from .registry import P, fx


def board(x: np.ndarray, sr: int, *plugins: pb.Plugin) -> np.ndarray:
    return pb.Pedalboard(list(plugins))(np.ascontiguousarray(x.T, np.float32), sr).T


@fx("gain", "Gain", "level", "Change the level", {"db": P(0.0, -60, 40, unit="dB")})
def gain(x, sr, p, env):
    e = env("db")
    return x * (10 ** (e / 20))[:, None] if e is not None else x * 10 ** (p["db"] / 20)


@fx("compressor", "Compressor", "dynamics", "Even out loud and quiet parts", {
    "threshold_db": P(-20.0, -60, 0), "ratio": P(3.0, 1, 20), "attack_ms": P(8.0, 0.1, 200), "release_ms": P(120.0, 5, 2000), "makeup_db": P(3.0, 0, 24),
}, presets={"voice": {"threshold_db": -22, "ratio": 3, "attack_ms": 6, "release_ms": 100, "makeup_db": 4}, "glue": {"threshold_db": -14, "ratio": 2, "attack_ms": 30, "release_ms": 250, "makeup_db": 1.5}, "smash": {"threshold_db": -34, "ratio": 10, "attack_ms": 1, "release_ms": 60, "makeup_db": 10}})  # fmt: skip
def compressor(x, sr, p, env):
    return board(x, sr, pb.Compressor(p["threshold_db"], p["ratio"], p["attack_ms"], p["release_ms"]), pb.Gain(p["makeup_db"]))


@fx("reverb", "Reverb", "space", "Room or hall ambience", {
    "room": P(0.45, 0, 1), "damping": P(0.5, 0, 1), "wet": P(0.25, 0, 1), "dry": P(0.85, 0, 1), "width": P(1.0, 0, 1),
}, presets={"room": {"room": 0.25, "wet": 0.16}, "hall": {"room": 0.8, "wet": 0.32, "damping": 0.35}, "cathedral": {"room": 0.97, "wet": 0.5, "damping": 0.2, "dry": 0.6}, "plate": {"room": 0.55, "damping": 0.1, "wet": 0.28}})  # fmt: skip
def reverb(x, sr, p, env):
    return board(x, sr, pb.Reverb(p["room"], p["damping"], p["wet"], p["dry"], p["width"]))


def _discover() -> None:
    from .. import audio

    for m in pkgutil.iter_modules(audio.__path__):
        if m.name.startswith("fx_"):
            importlib.import_module(f"framewright.audio.{m.name}")


_discover()
