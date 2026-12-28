"""Model files of the vision tools. Hugging Face files are pinned to a revision and a checksum."""

from __future__ import annotations

import subprocess
from collections.abc import Callable
from pathlib import Path

from ..core.errors import UserError
from ..core.paths import models_dir
from .models import MANIFEST, Model, ensure, register

Progress = Callable[[float, str], None] | None
_SPEC = "Data/com.apple.CoreML/model.mlmodel"
_WEIGHTS = "Data/com.apple.CoreML/weights/weight.bin"

PACKAGES: dict[str, str] = {}  # name -> folder of an .mlpackage inside the models folder


def _package(name: str, repo: str, rev: str, folder: str, licence: str, spec: tuple[float, str], weights: tuple[float, str] | None) -> None:
    """An .mlpackage is a folder: register each of its files under one name."""
    base = f"https://huggingface.co/{repo}/resolve/{rev}/{folder}"
    leaf = folder.rsplit("/", 1)[-1]
    root = f"{name}/{leaf}"
    PACKAGES[name] = root
    main, extra = (weights, spec) if weights else (spec, None)
    register(Model(name, f"{base}/{_WEIGHTS if weights else _SPEC}", main[0], licence, f"{root}/{_WEIGHTS if weights else _SPEC}", sha256=main[1]))
    if extra:
        register(Model(f"{name}:spec", f"{base}/{_SPEC}", extra[0], licence, f"{root}/{_SPEC}", sha256=extra[1]))
    register(Model(f"{name}:manifest", f"{base}/Manifest.json", 0.001, licence, f"{root}/Manifest.json"))


def package(name: str, progress: Progress = None) -> Path:
    """Folder of an .mlpackage, downloaded when missing."""
    for part in (name, f"{name}:spec", f"{name}:manifest"):
        if part in MANIFEST:
            ensure(part, progress)
    return models_dir() / PACKAGES[name]


def _hf(repo: str, rev: str, path: str) -> str:
    return f"https://huggingface.co/{repo}/resolve/{rev}/{path}"


_SAM = "39181e292b7d3426ebca7dd96dcffd9c14608b92"
for _part, _s, _w in (
    ("vision_encoder", (0.23, "d65f65a030fe529c64990000bf072f6cb2e0a0660f1a363f2cef30460dc47513"), (71.8, "593a2481b36f06e0f04dc4861b4175b33ef114c79b5511c7f983d4a0187d4bb6")),
    ("mask_decoder", (0.14, "3384336f6dc26b9014e8b514412d0563ffe62a43d382b7f07ca3f036744678f9"), (9.9, "974601664dcb6baf1a3b9c40eafe7d280021148f940c32b0e2ade78bbd58a2d9")),
    ("memory_attention", (0.14, "83ffd584f22f691aaae4541c6ea6d1e4a51c01e5d5395295c67fd1148555d475"), (20.9, "29314f315966b74421e774b429d231890b54e0ca74155d7370122c7b13a2eac6")),
    ("memory_encoder", (0.04, "c665810b15cfd02fcdf0bd4f312ece7d032f83b1bba8e7a8d153c420b8c8a2d1"), (2.8, "c20e51cc3a389f544e773a4516afe160e60a71aae465001dc7a3823c42a6299f")),
    ("pointer_position", (0.01, "b266b201cb7de97052aa68b21b69d6ba1535d02b897938c908f1f0db5e25c6ea"), (0.03, "84d05a0f66ea1f214c89837a3a80c64dfea5514af6c7516276404be8499730c4")),
):
    _package(f"sam2.1-small/{_part}", "diffusionstudio/sam2.1-small-512-coreml", _SAM, f"{_part}.mlpackage", "Apache-2.0", _s, _w)

_package("depth-anything-v2-small", "apple/coreml-depth-anything-v2-small", "cfef6f6f2a70783dedc0bfae40cecbc2052285d3", "DepthAnythingV2SmallF16.mlpackage", "Apache-2.0", (0.4, "44ac97a3efcfd52113183fb2862ff59cd0368e9ec2e30a90a54980dd11407042"), (49.4, "fa60d9b6a155734f59029ebb882fd54e549bfaee3539c1a9cbd2cbbab64a0fed"))
_package("lama", "mlboydaisuke/LaMa-CoreML", "5ed76e3799ab4cad31381750d29880c267477e18", "LaMa.mlpackage", "Apache-2.0", (1.1, "06a100ef99e0fd16326a3a8c4a687d13f7b26f544ea906a75338932d8554f953"), (215.5, "d0541f6044a94cd4982bfdac074fc1ccfe11d8f1f590c299d6b5071b501fc184"))
_package("face-parsing", "mlboydaisuke/Face-Parsing-CoreML", "6af21c2f8341fcebf9bf81f37bf13dd12aae302c", "FaceParsing.mlpackage", "MIT (trained on CelebAMask-HQ)", (53.2, "e7ebd6cc3f53486becc0dbf3b74027bc045aa4158402936ea09c3625682be6bb"), None)
_ESR = "160fa0ade56631568e0e13511d98e0053e8ab8a9"
_package("realesrgan-general", "BitesBytesLab/RealESRGAN-General-x4v3-CoreML", _ESR, "mlpackage/realesr_general_x4v3_dni05_256_fp16.mlpackage", "BSD-3-Clause", (0.06, "974358c4c054d6a16707d55364054604a34261daad0cdf2c8240559900a24024"), (2.4, "4391bfe9a533849ac5d558633a25210d94b630c0d2dae5552b35f1ba47feca5e"))
_package("realesrgan-general-soft", "BitesBytesLab/RealESRGAN-General-x4v3-CoreML", _ESR, "mlpackage/realesr_general_wdn_x4v3_256_fp16.mlpackage", "BSD-3-Clause", (0.06, "c74c45863b52eddac9ba9139339a1ff1b0dea1d774fdf522ea86e54f04d2abb5"), (2.4, "4d80e924d758582af9d3994cb1d58e3f67d438f1c27c38d0c0b7cd7076c0b23d"))

_DINO = "ff690b0a8050566c290287545bd059350f3e9096"
_SIG = "dedd1e35000301332db9d8d769b3c0f9d5af72ad"
register(
    Model("birefnet-lite", _hf("metaclass/birefnet-lite-coreml", "519543b900332b0fd834ab7a40a17099b2d2e7cb", "fp16compute-fp32io/r1/BiRefNetLite-1024-FP16Compute-FP32IO-iOS17-r1.mlpackage.zip"), 82.3, "MIT", "birefnet-lite/BiRefNetLite-1024-FP16Compute-FP32IO.mlpackage", True, "46e7f3306069d1385761c0db86d65913dc3f980bf5348eb0c3db429e3f8414b7"),
    Model("birefnet-matting", _hf("ajx91/BiRefNet_HR-matting-CoreML", "98ab4588110ef5af6ede40ae0932258a16d12497", "BiRefNetHRMatting-1.aar"), 410.5, "MIT", sha256="8211ce1eca570ec99f9e2a0c94ef6ad550774b67869d762c925d9c4e547df4ae"),
    Model("grounding-dino-tiny", _hf("onnx-community/grounding-dino-tiny-ONNX", _DINO, "onnx/model_int8.onnx"), 203.8, "Apache-2.0", sha256="3bff430de583461ab3c1e8b99b19508f4fb238bf0fea0cde2c45f840a0082a26"),
    Model("grounding-dino-tiny:tokenizer", _hf("onnx-community/grounding-dino-tiny-ONNX", _DINO, "tokenizer.json"), 0.7, "Apache-2.0", "grounding-dino-tiny/tokenizer.json"),
    Model("sface", _hf("opencv/face_recognition_sface", "3d7082438a6e4551e840c9b2bb60b71e8da4b524", "face_recognition_sface_2021dec.onnx"), 38.7, "Apache-2.0", sha256="0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79"),
    Model("siglip2-base:vision", _hf("onnx-community/siglip2-base-patch16-224-ONNX", _SIG, "onnx/vision_model_int8.onnx"), 94.6, "Apache-2.0", "siglip2-base/vision_int8.onnx", sha256="0dd31785a2713f1113ef2272472165c69d580473dae38d7b47568ac587795e70"),
    Model("siglip2-base:text", _hf("onnx-community/siglip2-base-patch16-224-ONNX", _SIG, "onnx/text_model_int8.onnx"), 283.4, "Apache-2.0", "siglip2-base/text_int8.onnx", sha256="3a0603d3a00c05a80a6ded4743c16aaac7b1e62cdcc7e362e7ce418659b96400"),
    Model("siglip2-base:tokenizer", _hf("onnx-community/siglip2-base-patch16-224-ONNX", _SIG, "tokenizer.json"), 34.4, "Apache-2.0", "siglip2-base/tokenizer.json", sha256="cb9140fae3ac5122c972d37adf83e1248471a38147ad76f8215c8872c6fd8322"),
)  # fmt: skip


def birefnet_matting(progress: Progress = None) -> Path:
    """The 2048 px matting model ships as an Apple Archive."""
    root = models_dir() / "birefnet-matting"
    pkg = root / "BiRefNetHRMatting.mlpackage"
    if pkg.exists() or pkg.with_suffix(".mlmodelc").exists():
        return pkg
    arc = MANIFEST["birefnet-matting"].path
    if arc.exists() and arc.stat().st_size < 1e6:
        arc.unlink()  # the marker of an earlier unpacking whose result is gone
    arc = ensure("birefnet-matting", progress)
    r = subprocess.run(["/usr/bin/aa", "extract", "-i", str(arc), "-d", str(root)], capture_output=True, text=True)
    if r.returncode or not pkg.exists():
        raise UserError("Could not unpack the matting model", r.stderr.strip()[:200])
    arc.write_bytes(b"")  # unpacked: keep the name as a marker, not 410 MB twice
    return pkg
