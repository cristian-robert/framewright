# Local models on Apple Silicon: facts

Checked 2026-12-23 on the target Mac (M4 Pro, macOS 26.6.2, Xcode 27.3 SDK). No models were downloaded. Sizes are MB = 10^6 bytes, from the Hugging Face API or an HTTP HEAD. `HF:x` means `https://huggingface.co/x/resolve/main/`. "Picks" are the best fit on the facts (local, direct URL, ungated, licence); they are not design decisions.

**Disk: the data volume had 35 GB free (92 % used).** Stems, depth, matting and STT are small; ACE-Step (10 GB), VOID (22 GB), DiffuEraser (9 GB+) and SAM 3.x (3.5 GB) are not.

## Measured on this Mac (read-only API queries)

| API | Result |
|---|---|
| `SpeechTranscriber.supportedLocales` | en, de, es, fr, it, ja, ko, pt, yue, zh variants. **No ro_RO** |
| `DictationTranscriber.supportedLocales` | includes ro_RO |
| Translation `LanguageAvailability` | **Romanian absent**; en↔ro = `unsupported` |
| Vision `RecognizeTextRequest` languages | 30, includes ro |
| `AUSoundIsolation` audio unit | present |
| VTFrameProcessor `isSupported` | FRC, SR, low-latency SR, low-latency interpolation, temporal denoise: all true |
| skia-python 144.1 (project venv) | `skia.textlayout` present; **no skottie symbols** |
| moderngl 5.13.0 standalone context | works: GL 4.1 "Metal - 90.5", `require=410` ok |
| PyAV 19.1.0 `hwdevices_available()` | `['videotoolbox']` |

## Speech-to-text with word timestamps

| Option | URL | Size | Licence | Runtime | Notes |
|---|---|---|---|---|---|
| **parakeet-tdt-0.6b-v3 (pick)** | HF:mlx-community/parakeet-tdt-0.6b-v3/model.safetensors | 2508 | CC-BY-4.0 | MLX (`parakeet-mlx` 0.8.2) | 25 languages incl. Romanian. Word-highlight SRT/VTT; 120 s chunking default |
| same, Core ML | HF:FluidInference/parakeet-tdt-0.6b-v3-coreml/ (mlmodelc folders) | ~600 encoder (repo 3586) | CC-BY-4.0 | Core ML, Swift FluidAudio | vendor: ~110× real time on M4 Pro |
| whisper large-v3-turbo | HF:ggerganov/whisper.cpp/ggml-large-v3-turbo-q5_0.bin | 574 (f16 1625) | MIT | whisper.cpp 1.9.6 (Metal) | |
| same, MLX | HF:mlx-community/whisper-large-v3-turbo/weights.safetensors | 1614 | MIT (upstream Whisper; card states none) | `mlx-whisper` 0.4.3 (last release 2025-08) | open bugs: decreasing timestamps (mlx-examples #1463), spurious "you" (#1402), text on music (#1101), frozen sampling RNG (#1460) |
| Apple SpeechAnalyzer | built in; assets via `AssetInventory` | 0 bundled | OS | Swift only | `audioTimeRange` attribute gives timing; no Romanian in SpeechTranscriber. https://developer.apple.com/documentation/speech/speechtranscriber |
| forced alignment: Qwen3-ForcedAligner-0.6B | HF:mlx-community/Qwen3-ForcedAligner-0.6B-8bit/model.safetensors | 1272 | Apache-2.0 | MLX | Romanian support not verified |

## Diarization

| Option | URL | Size | Licence | Runtime | Notes |
|---|---|---|---|---|---|
| **sherpa-onnx segmentation 3.0 + embedding (pick, Python)** | https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-segmentation-models/sherpa-onnx-pyannote-segmentation-3-0.tar.bz2 and https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models/wespeaker_en_voxceleb_resnet34_LM.onnx | 7 + 26.5 | MIT segmentation; check embedding's own terms (VoxCeleb) | ONNX, `sherpa-onnx` 2.0.4 arm64 wheels | ("recongition" spelling is in the real URL) |
| pyannote community-1 Core ML | HF:FluidInference/speaker-diarization-coreml/ | repo 129 | CC-BY-4.0 (scoped, see NOTICE.md) | Core ML / FluidAudio | ungated |
| pyannote community-1 original | pyannote/speaker-diarization-community-1 | 34 | CC-BY-4.0 | PyTorch, `pyannote.audio` 4.2.0 | **gated** |
| Sortformer 4spk v2.1 | nvidia/diar_streaming_sortformer_4spk-v2.1 | 492 | NVIDIA Open Model Licence | NeMo | max 4 speakers |

## Video matting

| Option | URL | Size | Licence | Runtime | Notes |
|---|---|---|---|---|---|
| **Apple Vision person segmentation (pick, no download)** | https://developer.apple.com/documentation/vision/vngeneratepersonsegmentationrequest | 0 | OS | Vision (pyobjc-framework-Vision) | people only; instance variant `VNGeneratePersonInstanceMaskRequest` |
| Robust Video Matting mobilenetv3 | https://github.com/PeterL1n/RobustVideoMatting/releases/download/v1.0.0/rvm_mobilenetv3_fp32.onnx (also `.torchscript` 15.5, `_1280x720_s0.375_fp16.mlmodel` 7.5) | 15 (resnet50 107.5) | **GPL-3.0** | ONNX / Core ML / PyTorch | recurrent; Core ML has fixed resolution; repo unchanged since 2024-04 |
| MatAnyone / MatAnyone2 | https://github.com/pq-yang/MatAnyone/releases/download/v1.0.0/matanyone.pth ; HF:PeiqingYang/MatAnyone2/model.safetensors | 141 | **S-Lab 1.0, non-commercial** | PyTorch; Core ML port HF:mlboydaisuke/MatAnyone-CoreML (v1 only) | needs a first-frame mask; open "mac compatibility" issue #20 |

## Image background removal

| Option | URL | Size | Licence | Runtime | Notes |
|---|---|---|---|---|---|
| **BiRefNet (pick)** | HF:ZhengPeng7/BiRefNet/model.safetensors | 445 (lite 178; matting 885) | MIT | PyTorch MPS; ONNX HF:onnx-community/BiRefNet_lite-ONNX/onnx/model_fp16.onnx (115) | 1024×1024 input |
| Apple subject lifting | https://developer.apple.com/documentation/vision/vngenerateforegroundinstancemaskrequest | 0 | OS | Vision | zero-download alternative |
| RMBG-1.4 / 2.0 | HF:briaai/RMBG-1.4/model.safetensors ; RMBG-2.0 is **gated** | 176 / 885 | Bria: **non-commercial** without agreement | PyTorch/ONNX | |

## Promptable / tracked masks

| Option | URL | Size | Licence | Runtime | Notes |
|---|---|---|---|---|---|
| **SAM 2.1 small (pick, click/box + tracking)** | HF:facebook/sam2.1-hiera-small/sam2.1_hiera_small.pt | 184 (tiny 156, base+ 324, large 898) | Apache-2.0 | PyTorch MPS | open MPS issues: "how to use on Mac" (#687), dtype error (#577) |
| SAM 2.1 Core ML | HF:apple/coreml-sam2.1-small/ (3 mlpackages) | 94 (large 457) | Apache-2.0 | Core ML | image encoder/prompt/mask only; no video memory |
| EdgeTAM | HF:yonigozlan/EdgeTAM-hf/model.safetensors ; HF:facebook/EdgeTAM/edgetam.pt | 56 | Apache-2.0 | PyTorch; community Core ML video port (AhmadYarAI/EdgeTAM-CoreML-Video) | no Mac speed found |
| SAM 3.1 (text prompts + tracking) | HF:mlx-community/sam3.1-bf16/model.safetensors | 3493 | SAM License (card states none); Meta original **gated** | MLX (`mlx-vlm` ≥0.4.3) | a third-party write-up: 720p ~0.5 fps detecting every frame, ~7.8 fps every 15th (chip not stated). Meta's repo needs `triton` on Mac (#179, #597) |

## Text-to-box detection

| Option | URL | Size | Licence | Runtime |
|---|---|---|---|---|
| **Grounding DINO tiny (pick)** | HF:IDEA-Research/grounding-dino-tiny/model.safetensors | 689 | Apache-2.0 | PyTorch MPS; ONNX HF:onnx-community/grounding-dino-tiny-ONNX/onnx/model_fp16.onnx (360) |
| OWLv2 base ensemble | HF:google/owlv2-base-patch16-ensemble/model.safetensors | 620 | Apache-2.0 | PyTorch |
| OmDet-Turbo tiny | HF:omlab/omdet-turbo-swin-tiny-hf/model.safetensors | 462 | Apache-2.0 | PyTorch |
| Florence-2 base-ft | HF:florence-community/Florence-2-base-ft/model.safetensors | 463 | MIT | PyTorch / MLX conversions |
| LocateAnything-3B | nvidia/LocateAnything-3B | 7660 | NVIDIA, non-commercial | — |

## Monocular depth

| Option | URL | Size | Licence | Runtime | Speed / notes |
|---|---|---|---|---|---|
| **Depth Anything V2 Small Core ML (pick, stills)** | HF:apple/coreml-depth-anything-v2-small/DepthAnythingV2SmallF16.mlpackage | 49 | Apache-2.0 (Base/Large are CC-BY-NC) | Core ML | 24.6 ms M3 Max, 32.8 ms M1 Max (ANE) |
| **Video Depth Anything Small (pick, video)** | HF:depth-anything/Video-Depth-Anything-Small/video_depth_anything_vits.pth | 116 | Apache-2.0 (Base/Large CC-BY-NC) | PyTorch | published latency is A100 only; MPS not verified |
| DA3 Small / Base / Mono-L / Metric-L | HF:depth-anything/DA3-SMALL/model.safetensors etc. | 137 / 542 / 1337 / 1337 | Small, Base, Mono, Metric Apache-2.0; Large/Giant CC-BY-NC | PyTorch | MPS request open (#49) |
| Apple Depth Pro | https://ml-site.cdn-apple.com/models/depth-pro/depth_pro.pt | 1904 | weights apple-amlr: **research only** | PyTorch | metric; "<1 s" claim is not a Mac figure |

## Frame interpolation

| Option | Where | Size | Licence | Notes |
|---|---|---|---|---|
| **VTFrameRateConversion (pick)** | built in (below) | 0 | OS | up to 8192×4320; configs up to that size succeeded here |
| VTLowLatencyFrameInterpolation | built in, macOS 26 | 0 | OS | created OK at 720p, 1080p, 2160p here |
| RIFE (Practical-RIFE) | HF:TensorForger/RIFE-safetensors/flownet.safetensors (third-party conversion) | 12 | MIT | official weights are Google Drive links; no M4 benchmark. SVP wiki *estimate*: M4 ≈ 720p→48 fps |

## Super resolution

| Option | Where | Size | Licence | Notes |
|---|---|---|---|---|
| **VTSuperResolutionScaler (pick)** | built in | OS download (size unknown) | OS | **4× only** here. Video input ≤1920×1080; image input ≤1920×1920. Model status `downloadRequired` on this Mac |
| VTLowLatencySuperResolutionScaler | built in | 0 | OS | max 960×960; 2× at 640×360 and 960×540, **nothing at 1280×720** |
| Real-ESRGAN general x4v3 | https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesr-general-x4v3.pth | 4.9 (x4plus 67) | BSD-3 | PyTorch MPS; community Core ML ports exist; repo unchanged since 2024-08 |

Measured on 28 December 2026 (M5 Max, one AI-made face, 720x1280 to 1080x1920, same frames):

| Option | Result | Time |
|---|---|---|
| Real-ESRGAN (what `upscale` uses for 720x1280 here) | crisp hair and lashes, false lines in teeth | 0.45 s a frame |
| SeedVR2 3B (numz/ComfyUI-SeedVR2_VideoUpscaler, Apache-2.0, PyTorch MPS) | very sharp, ages the face | not measured alone |
| **SeedVR2 7B** | natural skin, right teeth, same face | 6 to 7 s a frame |

SeedVR2 is not part of Framewright: it needs torch, which this environment leaves out on purpose. It stands in `~/Framewright/trials/seedvr2`; script, set-up and memory limits are in the global knowledge base, `tools/ai-video/clip-quality.md`. Its result has the length, sound and colours of the clip, so `media_import` and op `replace` are enough.

VTFrameRateConversion tears fast camera movement at 1440x2560 (an enlarged clip); the same movement at 720x1280 was clean. In-between frames first, enlarging second.

## Image inpainting

| Option | URL | Size | Licence | Runtime |
|---|---|---|---|---|
| **LaMa (pick)** | https://github.com/Sanster/models/releases/download/add_big_lama/big-lama.pt ; ONNX HF:Carve/LaMa-ONNX/lama_fp32.onnx | 206 / 208 | Apache-2.0 | TorchScript / ONNX (ONNX is 512×512 fixed: not verified) |
| MI-GAN | https://github.com/Sanster/models/releases/download/migan/migan_traced.pt ; ONNX HF:anyisalin/migan-onnx/onnx/migan_pipeline.onnx | 27 / 28 | MIT (upstream) | TorchScript / ONNX |

## Video inpainting

No option found that is at once permissive, small and confirmed on Mac.

| Option | URL | Size | Licence | Notes |
|---|---|---|---|---|
| **ProPainter (pick for non-commercial only)** | https://github.com/sczhou/ProPainter/releases/download/v0.1.0/ProPainter.pth (+ RAFT and flow-completion weights) | 158 + ~41 | **S-Lab, non-commercial** | defaults to CUDA; MPS request open (#70); forum reports CPU very slow |
| MiniMax-Remover | HF:zibojia/minimax-remover/ | 2762 | HF card CC-BY-NC-4.0 | no MLX/MPS report found |
| DiffuEraser | HF:lixiaowen/diffuEraser/ | 8798 + base models | Apache-2.0 | diffusion; Mac not verified |
| VOID | HF:netflix/void-model/ | 22286 | Apache-2.0 | CUDA-class; too large for free disk |

## Voice isolation / denoise

| Option | Where | Size | Licence | Notes |
|---|---|---|---|---|
| **AUSoundIsolation (pick)** | https://developer.apple.com/documentation/audiotoolbox/kaudiounitsubtype_ausoundisolation | 0 | OS | params `WetDryMixPercent`, `SoundToIsolate` (`Voice` macOS 13+, `HighQualityVoice` 15+) |
| DeepFilterNet3 | HF:aufklarer/DeepFilterNet3-CoreML/ (third party); upstream GitHub Rikorose/DeepFilterNet | ~2.3 | MIT or Apache-2.0 | 48 kHz. PyPI 0.5.6 is from 2023; NaN after long digital silence with flush-to-zero (#713, open) |
| ClearerVoice MossFormer2_SE_48K | HF:alibabasglab/MossFormer2_SE_48K/last_best_checkpoint.pt | 222 | Apache-2.0 | PyTorch; open Mac hang report (#33) |
| resemble-enhance | HF:ResembleAI/resemble-enhance/ | 810 | MIT | unmaintained since 2024-12 |

## Stem separation

| Option | URL | Size | Licence | Notes |
|---|---|---|---|---|
| **htdemucs (pick)** | HF:mlx-community/demucs-mlx-fp16/htdemucs.safetensors ; original https://dl.fbaipublicfiles.com/demucs/hybrid_transformer/955717e8-8726e21a.th | 84 (ft 336) | MIT | MLX (`demucs-mlx` 1.6.1) or PyTorch (`demucs` 4.1.0, repo adefossez/demucs; facebookresearch one is archived) |
| BS-RoFormer / Mel-Band | ZFTurbo/Music-Source-Separation-Training; GGUF chenmozhijin/BSRoformer-GGUF | varies | code MIT; checkpoint licences vary | usually better vocals; not verified per checkpoint |

## Beat tracking

| Option | URL | Size | Licence | Notes |
|---|---|---|---|---|
| **beat_this small0 (pick)** | https://cloud.cp.jku.at/public.php/dav/files/7ik4RrBKTS273gp/small0.ckpt (final0.ckpt 81) | 8.5 | MIT | PyTorch; CLI picks CUDA else CPU. ONNX HF:musetric/beat-this-onnx/beat_this.onnx (191, third party) |
| librosa 1.1.0 | PyPI | 0 | ISC | 1.1.0 **requires Python ≥3.13**; no downbeats model |
| madmom | PyPI 0.16.1 (2018) | — | code BSD, models **CC-BY-NC-SA** | stale packaging |

## TTS

**Decided on 24 December 2026: no local voices.** The owner found them not good enough; voice-over and dubbing use ElevenLabs. The code and the manifest entries are gone. What follows is kept as a record of what was measured.

| Option | URL | Size | Licence | Romanian | Notes |
|---|---|---|---|---|---|
| Kokoro-82M (was the pick for English) | HF:mlx-community/Kokoro-82M-bf16/kokoro-v1_0.safetensors (+ voices) | 327 | Apache-2.0 | no | MLX (`mlx-audio` 0.6.13) or PyTorch (`kokoro` needs Python <3.13) |
| Supertonic 3 (was the pick for Romanian) | HF:Supertone/supertonic-3/onnx/ | 398 ONNX (repo 415) | OpenRAIL (use restrictions) | yes | ONNX, 31 languages |
| Piper ro_RO mihai medium | HF:rhasspy/piper-voices/ro/ro_RO/mihai/medium/ro_RO-mihai-medium.onnx (+ `.onnx.json`) | 63 | voice data CC0; engine `piper-tts` **GPL-3.0** | yes | 22 kHz, one male-named voice |
| Piper liana (community) | HF:eduardem/piper-liana-romanian/voices/liana-medium/ro_RO-liana-medium.onnx | 64 (high 114) | CC-BY-NC-4.0 | yes | |
| OmniVoice | HF:mlx-community/OmniVoice-bf16/ | 1639 | weights **CC-BY-NC** | yes | |
| Chatterbox Multilingual V3 | HF:ResembleAI/chatterbox/ | ~3200 used (repo 13866) | MIT | **no** (23 languages) | Apple Silicon memory leak (#218), MPS channel limit (#147) |
| VoxCPM2 | HF:openbmb/VoxCPM2/ | 4957 | Apache-2.0 | no (30 languages) | |
| Qwen3-TTS 1.7B | HF:Qwen/Qwen3-TTS-12Hz-1.7B-Base/ | 4540 | Apache-2.0 | no (10 languages per third party) | |
| Fish S2 Pro / MMS ron / F5-ro | — | — | research / CC-BY-NC | yes | non-commercial |

### Romanian voices, measured on 2026-12-24

30 sentences typical for ads (prices, dates, hours, a phone number, all diacritics; 312 words in spoken form), said once per voice and seed, written down again by whisper-large-v3 and parakeet-v3. Numbers on both sides are compared as words, accents ignored; with accents counted the figures rise by 0 to 0.5. The recognisers make mistakes of their own, so a perfect voice would not score 0, and differences under about 1.5 points are chance. Nobody listened: this measures intelligibility, not charm.

| Voice (names as their makers use them) | Word errors in %, whisper / parakeet, seed 7 | seed 19 | Mean | Mean over the 14 sentences with digits | Words per minute |
|---|---|---|---|---|---|
| supertonic:F3 | 3.5 / 7.4 | 3.5 / 5.4 | **5.0** | 2.8 | 157 |
| supertonic:M2 (best man) | 2.9 / 7.7 | 1.6 / 9.0 | 5.3 | 3.6 | 179 |
| supertonic:M1 | 3.8 / 6.1 | 6.1 / 5.8 | 5.4 | 4.2 | 170 |
| supertonic:F1 | 3.5 / 6.7 | 4.5 / 7.4 | 5.5 | 3.5 | 173 |
| apple Ioana (compact) | 3.8 / 7.4 | always the same | 5.6 | 3.5 | 169 |
| supertonic:M4 | 4.2 / 9.0 | 3.5 / 7.7 | 6.1 | 4.8 | 177 |
| supertonic:F2 | 5.1 / 9.6 | 4.5 / 9.0 | 7.1 | 5.5 | 182 |
| supertonic:M5 | 3.8 / 12.8 | 3.5 / 9.9 | 7.5 | 6.7 | 166 |
| piper:mihai | 6.1 / 9.9 | - | 8.0 | 4.8 | 164 |
| supertonic:F5 | 5.8 / 11.9 | 5.4 / 9.6 | 8.2 | 8.3 | 171 |
| supertonic:F4 | 7.4 / 11.2 | 5.1 / 11.2 | 8.7 | 6.6 | 196 |
| supertonic:M3 | 9.3 / 10.6 | 5.8 / 9.3 | 8.7 | 8.2 | 204 |

- "Dar cine a testat-o?" comes out wrong in all ten Supertonic voices and in Piper ("Darcina testado"). About 70 tries with other seeds, spellings and speeds on four voices did not cure it; "Dar cine o testează?", "Dar cine a testat aplicația?" and the voice Ioana come out right.
- Until 2026-12-24 our labels were swapped: `voice.bin` holds F1 to F5 first, then M1 to M5. The voice once offered as supertonic:M1 is supertonic:F1 now, and the other way round.
- Listening back and saying doubtful sentences again (up to 4 takes), 42 sentences, 311 words: F3 from 8 to 5 sentences with a doubtful word, M2 from 10 to 5. A third recogniser that took no part in the choice (whisper turbo) agrees: word errors from 11.1 to 7.4 % for F3, from 9.9 to 9.1 % for M2. E-mail addresses and made-up names stay the weak spot.
- English words inside Romanian text: 161 words and abbreviations, two voices, two recognisers. What was heard matched the word to 92 % as written and to 89 % respelt the Romanian way, so only the 36 that gained are respelt (update, release, website, checkout, ID, DJ ...); dashboard, app, manager, weekend, AI, IT are left as they are.
- Supertonic in full precision (398 MB) or with 16 steps instead of 8 is not measurably better than the int8 model with 8 steps (means 4.8 to 7.5 against 5.2 and 5.3 on two voices, seed 7).

Newer models with Romanian, looked at the same day:

| Model | Licence | Result |
|---|---|---|
| ZONOS3-Mini (Zyphra, Nov 2026, 43 languages, MLX runtime) | Apache-2.0, code MIT | **Run here** (backbone 663 MB + decoder 2200 MB). Its own voices speak Romanian with their native accent: 12 of the sentences gave 12 % (Lorenzo, Italian) to 50 % (Savannah, American) word errors and one voice was unusable; with voice prints taken from Supertonic and Piper speech 9.6 to 12.7 %, where Supertonic M2, F1, M1 and F3 had 7.7 to 8.8 % on the same sentences. Not better, so not added |
| FireRedTTS3 (Aug 2026) | tag Apache-2.0, but the README allows its voice cloning "solely for academic research" and there is no other way to get a voice | not used |
| MOSS-TTS-Local v1.5 | Apache-2.0 | 9.1 GB, needs a reference voice; a native listener's blind test (eduardm.codeberg.page/tts-comparison-for-romanian) put it at 7 of 10, Supertonic 3 at 9 |
| dots.tts-soar | Apache-2.0 | 8 of 10 in the same test, needs a reference voice |
| NeuTTS Romanian fine-tune | "apache-2.0" tag without any statement on data, gated codec | 9 of 10 with a cloned voice; origin unclear, not used |
| Higgs TTS 3, Fish S2 / Drama 3, OmniVoice, F5-TTS Romanian, Piper Liana, MMS | non-commercial | not used |

Supertonic 3 is archived by its makers since then (weights now under `supertone-oss-archive`): it keeps working, but there will be no new version.

## Music and SFX generation

| Option | URL | Size | Licence | Notes |
|---|---|---|---|---|
| **ACE-Step 1.5 turbo (pick, music)** | HF:ACE-Step/Ace-Step1.5/ | 10092 | MIT | official macOS MLX path. #1405 (open): DiT loaded twice (MPS + MLX), OOM on 16 GB. XL turbo is 19953 |
| **Stable Audio 3 small-sfx MLX (pick, SFX)** | HF:stabilityai/stable-audio-3-optimized/MLX/dit_sm-sfx_f16.npz + same_s_decoder_f32.npz + t5gemma_f16.npz | 919 + 218 + 567 | Stability AI Community Licence (revenue cap; T5Gemma under Gemma terms) | **ungated** (original repos gated). Card: "less than a few seconds on a MacBook Pro M4" |
| Stable Audio 3 small-music MLX | same repo, MLX/dit_sm-music_f16.npz | 919 + shared | same | much smaller than ACE-Step |
| Stable Audio Open 1.0 | stabilityai/stable-audio-open-1.0 | 4854 | Community, **gated** | superseded by SA3 |
| MOSS-SoundEffect v2.0 | HF:OpenMOSS-Team/MOSS-SoundEffect-v2.0/ | 11230 | Apache-2.0 | permissive SFX alternative |

## Image/video semantic search embeddings

| Option | URL | Size | Licence | Notes |
|---|---|---|---|---|
| **SigLIP2 base patch16-224 (pick)** | HF:mlx-community/siglip2-base-patch16-224-8bit/model.safetensors ; ONNX HF:onnx-community/siglip2-base-patch16-224-ONNX/onnx/ (vision_model_fp16 186 + text_model_fp16 565) | 400 / 751 | Apache-2.0 | multilingual; so400m-384 is 4544 |
| MobileCLIP (v1) Core ML | HF:apple/coreml-mobileclip/ | S0: 23 image + 85 text | apple-ascl | |
| MobileCLIP2 S2 | HF:apple/MobileCLIP2-S2/mobileclip2_s2.pt | 398 | apple-amlr: **research only** | PyTorch |

## OCR

**Apple Vision** (`RecognizeTextRequest` / `VNRecognizeTextRequest`): 0 MB, includes Romanian. https://developer.apple.com/documentation/vision/recognizetextrequest

## Offline translation

| Option | URL | Size | Licence | Notes |
|---|---|---|---|---|
| Apple Translation | `TranslationSession(installedSource:target:)`, macOS 26, usable without SwiftUI for installed languages. https://developer.apple.com/documentation/translation/translationsession/init(installedsource:target:) | 0 | OS | **no Romanian**. Language download needs a UI flow (not verified from a CLI) |
| **MADLAD-400 3B q4k (pick, any pair)** | HF:google/madlad400-3b-mt/model-q4k.gguf | 1655 | Apache-2.0 | GGUF for candle; 400+ languages |
| Opus-MT en→ro / Romance→en | HF:Helsinki-NLP/opus-mt-tc-big-en-ro/model.safetensors ; HF:Helsinki-NLP/opus-mt-roa-en/pytorch_model.bin | 464 / 312 | CC-BY-4.0 / Apache-2.0 | fast, small; CTranslate2 conversion needed for speed |
| NLLB-200 600M | HF:facebook/nllb-200-distilled-600M/pytorch_model.bin | 2461 | **CC-BY-NC-4.0** | |

## Face restoration

| Option | URL | Size | Licence |
|---|---|---|---|
| **GFPGAN 1.4 (pick, with caveat)** | https://github.com/TencentARC/GFPGAN/releases/download/v1.3.0/GFPGANv1.4.pth | 349 | Apache-2.0 repo, but bundles parts under NVIDIA non-commercial and CC-BY-NC-SA terms: not clean for commercial use |
| CodeFormer | https://github.com/sczhou/CodeFormer/releases/download/v0.1.0/codeformer.pth | 377 | **S-Lab, non-commercial** |

## macOS 26 VTFrameProcessor API

Use: `VTFrameProcessor()` → `startSession(configuration:)` → `process(parameters:)` (async / completion handler in Swift) → `endSession()`. Frames are `VTFrameProcessorFrame` (IOSurface-backed CVPixelBuffer + PTS); use each configuration's `frameSupportedPixelFormats`, `sourcePixelBufferAttributes`, `destinationPixelBufferAttributes`. Docs root: https://developer.apple.com/documentation/videotoolbox/vtframeprocessor

| Feature | Classes | Init parameters | Limits (header + probe) | Min macOS |
|---|---|---|---|---|
| Frame-rate conversion | `VTFrameRateConversionConfiguration` / `…Parameters` | frameWidth, frameHeight, usePrecomputedFlow, qualityPrioritization (`.normal`/`.quality`), revision (`.revision1`). Params: sourceFrame, nextFrame, opticalFlow?, interpolationPhase[], submissionMode (`random`/`sequential`/`sequentialReferencesUnchanged`), destinationFrames[] | ≤8192×4320 | 15.4 |
| Super resolution (quality) | `VTSuperResolutionScalerConfiguration` / `…Parameters` | frameWidth, frameHeight, scaleFactor, inputType (`.video`/`.image`), usePrecomputedFlow, qualityPrioritization (`.normal`), revision. Params: sourceFrame, previousFrame?, previousOutputFrame?, opticalFlow?, submissionMode, destinationFrame | video ≤1920×1080; image ≤1920×1920; factors = [4] | 26.0 |
| Model download | same config class | `configurationModelStatus` (`downloadRequired`/`downloading`/`ready`), `configurationModelPercentageAvailable`, `downloadConfigurationModel(completionHandler:)` | | 26.0 |
| Low-latency SR | `VTLowLatencySuperResolutionScalerConfiguration` | frameWidth, frameHeight, scaleFactor; `supportedScaleFactors(frameWidth:frameHeight:)` | 96×96 to 960×960 reported | 26.0 |
| Low-latency interpolation | `VTLowLatencyFrameInterpolationConfiguration` | frameWidth, frameHeight, numberOfInterpolatedFrames (or spatialScaleFactor) | with spatial scaling only phase 0.5; max-size queries are macOS 27 only | 26.0 |
| Motion blur | `VTMotionBlurConfiguration` | like FRC; param motionBlurStrength | ≤8192×4320 | 15.4 |
| Optical flow | `VTOpticalFlowConfiguration` | width, height, quality, revision | ≤8192×4320 | 15.4 |
| Temporal denoise | `VTTemporalNoiseFilterConfiguration` | width, height, sourcePixelFormat; filterStrength, hasDiscontinuity | max 16384×8192 reported here | 26.0 |

Doc URLs (all answered 200): `https://developer.apple.com/documentation/videotoolbox/` + `vtframerateconversionconfiguration`, `vtframerateconversionparameters`, `vtsuperresolutionscalerconfiguration`, `vtsuperresolutionscalerconfiguration/downloadconfigurationmodel(completionhandler:)`, `vtlowlatencysuperresolutionscalerconfiguration`, `vtlowlatencyframeinterpolationconfiguration`, `vtmotionblurconfiguration`, `vtopticalflowconfiguration`, `vttemporalnoisefilterconfiguration`.

## PyAV VideoToolbox decode (19.1.0, needs Python ≥3.12, macOS 14+ arm64 wheels)

```python
import av
from av.codec.hwaccel import HWAccel
hw = HWAccel(device_type="videotoolbox", allow_software_fallback=False)  # default True
with av.open("in.mp4", hwaccel=hw) as c:
    for frame in c.decode(video=0):
        ...
```
- Signature: `HWAccel(device_type, device=None, allow_software_fallback=True, options=None, flags=None, is_hw_owned=False)`.
- Default `is_hw_owned=False` downloads frames to system memory. `True` keeps them on the device (DLPack path is documented for CUDA).
- Leaving fallback on can silently decode in software.
- Encode: `add_stream("h264_videotoolbox", rate=30, hwaccel=HWAccel(device_type="videotoolbox"))`; also `hevc_videotoolbox`, `prores_videotoolbox`.
- Example: `examples/basics/hw_decode.py` in PyAV-Org/PyAV.

## skia-python

- Latest 144.1 (2026-10-20), BSD-3, macOS arm64 wheels cp310–cp315.
- textlayout: yes, `skia.textlayout.{FontCollection, ParagraphBuilder, ParagraphStyle, TextStyle, StrutStyle, TypefaceFontProvider, …}`.
- skottie: **no** (no symbol in the installed 144.1; zero matches for "skottie" in the repo source at main). `SVGDOM` is present. Lottie needs another route (e.g. rlottie / lottie-web; not researched).

## moderngl on macOS 26

- 5.13.0 (2026-10-07), glcontext 3.3.0. `moderngl.create_standalone_context()` works on this Mac (CGL, GL 4.1 over Metal).
- OpenGL is deprecated by Apple and capped at 4.1: no compute shaders.
- No macOS 26 breakage found in either repo's issues.

## sources
- https://huggingface.co/api/models/… (size, gating, licence) for every HF repo named above; model READMEs/LICENSE files of apple/coreml-depth-anything-v2-small, FluidInference (parakeet, diarization), mlx-community/sam3.1-bf16, ResembleAI/chatterbox, Supertone/supertonic-3, openbmb/VoxCPM2, k2-fsa/OmniVoice, piper ro_RO mihai MODEL_CARD, briaai/RMBG-1.4, apple DepthPro/MobileCLIP2, stable-audio-3-optimized, nvidia/LocateAnything-3B
- GitHub repos/READMEs/licences/issues: RobustVideoMatting, MatAnyone(2), BiRefNet, sam2, sam3, EdgeTAM, Depth-Anything-3, Video-Depth-Anything, ml-depth-pro, ProPainter, CodeFormer, GFPGAN, DeepFilterNet, demucs, beat_this, madmom, piper1-gpl, ACE-Step-1.5, chatterbox, ClearerVoice-Studio, mlx-examples, parakeet-mlx, skia-python, PyAV, moderngl, glcontext
- https://pypi.org/pypi/<package>/json for versions
- Local SDK headers: `VideoToolbox.framework/Headers/VTFrameProcessor*.h`, `AudioToolbox.framework/Headers/AudioUnitParameters.h`; a Swift probe and a Python probe run on this Mac
- Apple documentation JSON for the URLs listed (existence checked)
- Search-result summaries only: third-party TTS/STT roundups, SVP RIFE wiki, Doom9 ProPainter thread, SAM 3.1 MLX write-up (bluequbits.vercel.app/writing/sam-31-mlx)

## not verified
- No model was downloaded or run, so there is no quality or speed measurement of ours. Speeds above are vendor or third-party. No Mac speed found for matting, SAM, detection, VDA, RIFE, inpainting, SR, Demucs, beat_this or TTS.
- VTFrameProcessor: only support flags and configuration creation were tested, no frame was processed. Size of the SR model download unknown.
- MPS operator coverage for most PyTorch models.
- Licences were read from cards and licence headings; this is not legal review. Training-data restrictions on embedding, TTS and segmentation weights not checked.
- VOID's GPU requirement; LaMa ONNX input size; Apple Translation language download from a CLI; Romanian system TTS voices.
