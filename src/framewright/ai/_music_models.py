"""Model files for music from a text prompt: ACE-Step 1.5 turbo, MIT for code and weights, trained on licensed and royalty-free music (model card)."""

from __future__ import annotations

from .models import Model, register

_BASE = "https://huggingface.co/ACE-Music/Ace-Step1.5/resolve/19671f406d603126926c1b7e2adc169acbcade22"

FILES = {
    "ace-step": ("acestep-v15-turbo/model.safetensors", 4788, "MIT", "3f6e0797fad420a39bd33979eb6e840e30989e34a3794e843d23b60ec6e422d7"),
    "ace-step:config": ("acestep-v15-turbo/config.json", 0.1, "MIT", ""),
    "ace-step:silence": ("acestep-v15-turbo/silence_latent.pt", 3.8, "MIT", "a778e9dd942f5e8b2c09c55370782d318834432b03dabbcdf70e6ed49ad6358b"),
    "ace-step:vae": ("vae/diffusion_pytorch_model.safetensors", 338, "MIT", "da17edb604c40deaf09e9b24974e590d1ca83a374070e5d0884cfa4bed9a99b0"),
    "ace-step:words": ("Qwen3-Embedding-0.6B/model.safetensors", 1192, "Apache-2.0", "0437e45c94563b09e13cb7a64478fc406947a93cb34a7e05870fc8dcd48e23fd"),
    "ace-step:words-config": ("Qwen3-Embedding-0.6B/config.json", 0.1, "Apache-2.0", ""),
    "ace-step:tokens": ("Qwen3-Embedding-0.6B/tokenizer.json", 11.5, "Apache-2.0", "def76fb086971c7867b829c23a26261e38d9d74e02139253b38aeb9df8b4b50a"),
}
register(*(Model(k, f"{_BASE}/{f}", mb, lic, file=f"ace-step/{f}", sha256=sha) for k, (f, mb, lic, sha) in FILES.items()))
