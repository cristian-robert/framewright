"""Bridge to bin/fw-vision, the Swift helper for Apple Vision, Core ML and VTFrameProcessor.

Requests are JSON lines; arrays go through one shared-memory arena, so frames are never copied through a pipe.
"""

from __future__ import annotations

import atexit
import itertools
import json
import mmap
import os
import subprocess
import threading
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any

import numpy as np

from ..core.errors import UserError
from ..core.paths import REPO

ARENA = 1 << 31  # address space only; memory is used when touched
ALIGN = 4096
IDLE = 240.0  # seconds
DTYPES = {"u8": np.uint8, "u16": np.uint16, "f16": np.float16, "f32": np.float32, "i32": np.int32}
NAMES = {np.dtype(v): k for k, v in DTYPES.items()}


class HelperError(UserError):
    """fw-vision refused a request; ``str(e)`` starts with 'unsupported' or 'model-missing' when a fallback makes sense."""


class Apple:
    def __init__(self) -> None:
        exe = REPO / "bin" / "fw-vision"
        if not exe.exists():
            raise UserError("The Apple vision helper is not built", "Run: swift/build_vision.sh (needs Xcode command line tools)")
        import _posixshmem

        name = f"/fwv{os.getpid():x}{id(self) & 0xFFFFFF:x}"
        fd = _posixshmem.shm_open(name, os.O_CREAT | os.O_EXCL | os.O_RDWR, 0o600)
        try:
            _posixshmem.shm_unlink(name)
            os.ftruncate(fd, ARENA)
            self.mem = mmap.mmap(fd, ARENA)
            self.buf = np.frombuffer(self.mem, np.uint8)
            os.set_inheritable(fd, True)
            self.proc = subprocess.Popen([str(exe), str(fd), str(ARENA)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, pass_fds=(fd,))
        finally:
            os.close(fd)
        self.lock = threading.RLock()
        self.off = 0
        self.used = time.monotonic()
        threading.Thread(target=self._idle, daemon=True, name="fw-vision-idle").start()

    def _idle(self) -> None:
        """Give the memory of the models back when nobody has needed them for a while."""
        while self.proc.poll() is None:
            time.sleep(20)
            if time.monotonic() - self.used > IDLE and self.lock.acquire(blocking=False):
                try:
                    if _apple is self:
                        release()
                        return
                finally:
                    self.lock.release()

    def _pack(self, v: Any) -> Any:
        if isinstance(v, np.ndarray):
            a = v if v.dtype in NAMES else v.astype(np.float32)
            if self.off + a.nbytes > ARENA // 2:
                raise UserError("Picture too large for the vision helper", "Use a smaller size, or process a shorter side under 8K.")
            np.copyto(np.ndarray(a.shape, a.dtype, self.mem, self.off), a)
            d = {"off": self.off, "shape": list(a.shape), "dtype": NAMES[a.dtype]}
            self.off = (self.off + a.nbytes + ALIGN - 1) // ALIGN * ALIGN
            return d
        if isinstance(v, dict):
            return {k: self._pack(x) for k, x in v.items()}
        if isinstance(v, (list, tuple)):
            return [self._pack(x) for x in v]
        if isinstance(v, np.generic):
            return v.item()
        return v

    def _unpack(self, v: Any) -> Any:
        if isinstance(v, dict):
            if "off" in v and "dtype" in v:
                return np.ndarray(tuple(v["shape"]), DTYPES[v["dtype"]], self.mem, v["off"]).copy()
            return {k: self._unpack(x) for k, x in v.items()}
        if isinstance(v, list):
            return [self._unpack(x) for x in v]
        return v

    def call(self, op: str, **kw: Any) -> dict[str, Any]:
        with self.lock:
            self.off = 0
            self.used = time.monotonic()
            assert self.proc.stdin and self.proc.stdout
            try:
                self.proc.stdin.write(json.dumps({"op": op, **self._pack(kw)}).encode() + b"\n")
                self.proc.stdin.flush()
                line = self.proc.stdout.readline()
            except (BrokenPipeError, OSError):
                line = b""
            if not line:
                global _apple
                _apple = None
                _models.clear()
                raise HelperError(f"The Apple vision helper stopped during {op!r}", "Try again; if it repeats, free some memory or use a smaller size.")
            out = json.loads(line)
            if "error" in out:
                raise HelperError(out["error"])
            return self._unpack(out)

    def close(self) -> None:
        if self.proc.stdin:
            try:
                self.proc.stdin.close()
            except OSError:
                pass
        try:
            self.proc.wait(5)
        except subprocess.TimeoutExpired:
            self.proc.kill()


_apple: Apple | None = None
_start = threading.Lock()
_ids = itertools.count()


def apple() -> Apple:
    global _apple
    with _start:
        if _apple is None or _apple.proc.poll() is not None:
            _apple = Apple()
            _models.clear()
        return _apple


def session_id(prefix: str = "s") -> str:
    return f"{prefix}{next(_ids)}"


# --------------------------------------------------------------------------- Core ML

_models: OrderedDict[str, CoreML] = OrderedDict()
KEEP = 6


class CoreML:
    """A Core ML model living in the helper. ``run(name=array, ...)`` returns the named outputs."""

    def __init__(self, path: Path, units: str = "all"):
        self.path, self.units = path, units
        self._load()

    def _load(self) -> None:
        path, units = self.path, self.units
        self.host = apple()
        self.id = session_id("m")
        d = self.host.call("ml.load", id=self.id, path=str(path), units=units)
        self.inputs: dict[str, Any] = d["inputs"]
        self.outputs: dict[str, Any] = d["outputs"]

    def run(self, only: list[str] | None = None, **inputs: Any) -> dict[str, Any]:
        if self.host is not apple():
            self._load()
        kw: dict[str, Any] = {"outputs": only} if only else {}
        return self.host.call("ml.run", id=self.id, inputs=inputs, **kw)["outputs"]


def coreml(path: Path, units: str = "all") -> CoreML:
    key = f"{path}|{units}"
    m = _models.pop(key, None)
    if m is None or m.host is not apple():
        m = CoreML(path, units)
    _models[key] = m
    while len(_models) > KEEP:
        _, old = _models.popitem(last=False)
        old.host.call("ml.unload", id=old.id)
    return m


# --------------------------------------------------------------------------- ONNX

_onnx: OrderedDict[str, Any] = OrderedDict()


def onnx(path: Path, threads: int = 0, keep: int = 2) -> Any:
    """A warm ONNX Runtime session on the CPU."""
    key = str(path)
    s = _onnx.pop(key, None)
    if s is None:
        try:
            import onnxruntime as ort
        except ImportError:
            raise UserError("This tool needs onnxruntime", "Run: ./setup.sh ai") from None
        o = ort.SessionOptions()
        o.log_severity_level = 3
        if threads:
            o.intra_op_num_threads = threads
        while len(_onnx) >= keep:
            _onnx.popitem(last=False)
        s = ort.InferenceSession(key, o, providers=["CPUExecutionProvider"])
    _onnx[key] = s
    return s


def release() -> None:
    """Free every model and the helper process."""
    global _apple
    _onnx.clear()
    _models.clear()
    if _apple is not None:
        _apple.close()
        _apple = None


atexit.register(release)
