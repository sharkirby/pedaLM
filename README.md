# pedaLM

**Neural Electric Guitar & Bass Tone Generation and Surgical Multi-Turn Editing over Real LV2 DSP Chains**

[![Live Demo on HF Spaces](https://img.shields.io/badge/Live%20Demo-Hugging%20Face%20Space-2563eb)](https://huggingface.co/spaces/nitze/pedaLM)
[![Dataset on Hugging Face](https://img.shields.io/badge/Dataset-Hugging%20Face%20Hub-fbbf24)](https://huggingface.co/datasets/nitze/pedaLM-dataset)
[![Model](https://img.shields.io/badge/Weights-pedaLM--0.6B--v6-10b981)](https://huggingface.co/nitze/pedaLM-0.6B-v6)
[![License](https://img.shields.io/badge/License-Apache%202.0-64748b)](#license)

**pedaLM** turns natural-language tone descriptions and iterative studio feedback into executable, real-time **MOD Desktop LV2** guitar & bass pedalboard chains across **124 real DSP plugins**. It pairs a compact **SP-Tree Line DSL** with **Pedal Isolated Chain-of-Thought (CoT)** reasoning, Active-RMS calibrated acoustic evaluation, and a browser-playable **NAM-Nano WaveNet + Joint FIR-512 + Reverb IR** real-time tone baker.

---

## Highlights

- **SP-Tree Line DSL (`lv2_env/sp_dsl.py`)**: Human-readable, default-omitting serial/parallel pedalboard notation (`~45–50%` fewer tokens than Python DAG / JSON with **100% lossless LV2 audio parity**):
  ```dsl
  GxHotBox(BASS=0.65, GAIN=0.34, TREBLE=0.55, VOLUME=0.45)
  GxUltraCab(MIDS=0.55, SIZE=0.55, TOP=0.45)
  Roomy(dry_wet=0.106, time=0.48)
  ```
  Supports optional parallel `split:` routing for wet/dry blends, dual-amp chains, and bass crossovers.
- **Pedal Isolated CoT**: First-person tone-engineer reasoning inside `<think>...</think>` that isolates each pedal's acoustic contribution, knob trade-offs, and untouched-block preservation — yielding major gains on single-turn acoustic fidelity (`-5.4%` Composite $\Phi$, `+0.018` CLAP) and multi-turn editing (`+15.4%` Closer-to-GT, `+35.3%` on pedal slot-swaps) over `w/o CoT`.
- **Fine-Grained & Compound Multi-Turn Editing (V6)**: Trained on **16,127** zero-leakage examples including **4,383** multi-turn pairs spanning surgical single-knob tweaks, 2-way/3-way compound edits (e.g., *"把前级 gain 调小点，混响减弱点"*), and canonical structure+parameter compound edits — achieving **99.2% untouched-block preservation** and **70–80% Closer-to-GT** on stratified V6 validation.
- **Active-RMS Calibrated & Cross-Excitation Evaluation**: Replaces naive peak-normalized DI (which systematically overdrives clean tube amps) with **-26.0 dBFS Active-RMS DI calibration**, **-18.0 dBFS body loudness matching**, and **Style-Matched OOD Real Performance Probes** spanning Crest `11.2–23.4 dB` to ablate playing-style dynamic & transient confounding.
- **Acoustic-Aware Gear Card Pipeline (`card_pipeline/`)**: Automated multi-probe acoustic profiling and psychoacoustic behavioral compression (`124` real + `306` synthetic virtual hardware cards) paving the way for zero-shot cross-platform tone transfer.
- **Interactive Web Studio + Real-Time Browser Rig (`docs/` & `web_demo/`)**: Chat-driven single-turn design & multi-turn editing, interactive LV2 knob sliders, 10 built-in musical DI tracks + custom audio upload, and GPU-accelerated **NAM-Nano** real-time Web Audio `AudioWorklet` sound-card playing.

---

## Repository Structure

```text
pedaLM/
├── docs/                           # Interactive Web Studio frontend + offline LV2 showcase demos
│   ├── index.html                  # Chat studio, pedalboard rack, live knob sliders, A/B dock
│   ├── live_engine.js              # Browser Web Audio AudioWorklet + ConvolverNode live engine
│   ├── demo_presets.js             # Offline showcase presets
│   └── demos/                      # Pre-rendered real LV2 showcase MP3 clips
├── hf_space/                       # Hugging Face Docker Space deployment kit (CPU/GPU)
│   ├── Dockerfile                  # Ubuntu 22.04 + LV2 C host build + CPU/GPU auto-switching studio (port 7860)
│   ├── README.md                   # HF Space YAML frontmatter & configuration guide
│   ├── requirements.txt            # Minimal runtime dependencies
│   └── deploy_to_hf.py             # Package 124 LV2 bundles (~22 MB) + weights & push to HF Hub / Space
├── modelscope_space/               # ModelScope Docker Studio deployment kit (China-fast Aliyun mirrors, CPU/GPU)
│   ├── Dockerfile                  # Ubuntu 22.04 + Aliyun mirrors + LV2 C host + ModelScope Hub auto-loader (port 7860)
│   ├── README.md                   # ModelScope Studio YAML frontmatter (`sdk: docker`, `app_port: 7860`)
│   ├── requirements.txt            # Runtime deps incl. `modelscope`
│   └── deploy_to_modelscope.py     # Upload weights & 124 LV2 assets + push Docker Studio
├── modal_app/                      # Modal Serverless GPU deployment (L4/T4, scale-to-zero, max_containers=1)
│   ├── serve.py                    # Self-contained Modal ASGI app baking weights + 124 LV2 plugins at build time
│   └── README.md                   # 2-command Modal deployment guide
├── lv2_env/                        # Core DSP runtime & DSL
│   ├── sp_dsl.py                   # SP-Tree Line DSL parser, serializer, default omission & roundtrip check
│   ├── lv2_offline_host.c          # Portable headless C LV2 host & isolated runner (builds via build_host.sh)
│   ├── lv2_engine_linux.py         # Deterministic headless MOD Desktop LV2 host engine (48 kHz stereo)
│   ├── lv2_rl_env.py               # Composite acoustic distance Phi, edit direction, preservation, RL env
│   └── test_lv2_determinism.py     # Plugin-level determinism & reset-state regression test
├── annotation_pipeline/            # Dataset cleaning, synthesis, CoT sync & Hugging Face export
│   ├── README.md                   # Detailed V5 -> V6 -> V7 pipeline walkthrough
│   ├── build_v6_clean_priors.py    # Wetness recalibration & canonical signal-chain prior repair
│   ├── synth_v6_fine_compound_mt.py# LV2-verified fine-grained & 2/3-way/struct+param compound edit synth
│   ├── sync_v6_cot_with_qwen27.py  # Local Qwen3.8-27B CoT synchronization (99.9% audit pass)
│   ├── assemble_and_pack_v6.py     # Zero-leakage assembly, audit & Qwen3 chat packing
│   ├── build_v6_nocot_pack.py      # Apples-to-apples w/o Pedal Isolated CoT ablation packer
│   ├── pack_sft_dataset.py         # SP-DSL chat formatter & strict roundtrip verifier
│   ├── export_to_huggingface.py    # Export sanitized JSONL splits + Dataset Card to Hugging Face Hub
│   └── ...                         # V5/V7 expansion & blind high-gain annotation scripts
├── card_pipeline/                  # Acoustic-Aware Gear Card & psychoacoustic compression pipeline
│   ├── PIPELINE.md                 # Architecture & device-holdout benchmark documentation
│   ├── probes.py / lexicon.py      # Deterministic multi-dynamic DSP probes & acoustic lexicon
│   ├── card_gen.py / psycho_card.py# Isolated LV2 card extraction & psychoacoustic behavioral compression
│   └── virtual_devices.py / ...    # Procedural virtual gear augmentation & Stage-1 builder
├── training/                       # SFT, ablation & multi-turn RL training
│   ├── train_sft_qwen06b.py        # Multi-GPU BF16 full-parameter SFT (per-epoch checkpointing)
│   ├── train_grpo_multiturn.py     # Verifiable multi-turn LV2 GRPO training scaffold
│   ├── train_guitar_afx_rep.py     # Audio-effect representation encoder training
│   ├── train_guitar_delta_rm.py    # Delta acoustic reward model training
│   ├── launch_sft_v6.sh            # Parameterized V6 SFT launcher
│   └── launch_sft_v6_nocot.sh      # Parameterized w/o CoT ablation launcher
├── evaluation/                     # Calibrated LV2, CLAP, Cross-Excitation & Astra benchmarks
│   ├── audio_level_calib.py        # Active-RMS (-26 dBFS) DI calibration & -18 dBFS loudness matching
│   ├── select_best_v6_ckpt.py      # Zero-leakage per-epoch val selection (CLAP + LV2 Phi + Text/Struct)
│   ├── eval_v6_calibrated_suite.py # Full calibrated LV2 + CLAP + Text/Struct benchmark
│   ├── eval_v6_cross_excitation.py # Style-matched OOD probe & multi-excitation dynamics ablation
│   ├── eval_astra_v6_20.py         # Multimodal Astra baseline (w/o vs w/ closed-loop audio feedback)
│   └── eval_clap_input_level_ablation.py # Input-level confounding diagnostic benchmark
└── web_demo/                       # Live FastAPI backend
    ├── server.py                   # Real-time /api/generate, /api/edit, /api/render_dsl, /api/bake
    ├── tone_baker.py               # ~2.5s GPU NAM-Nano WaveNet + Joint 512-tap FIR + Reverb IR baker
    └── start_server.sh             # Parameterized server launcher
```

---

## Dataset & Hugging Face Hosting

Large datasets and model checkpoints are intentionally excluded from Git and designed to be hosted on **Hugging Face Hub**.

### V6 Clean + Fine-Grained/Compound Dataset Summary
- **Zero-leakage splits** (`train ∩ val = 0`, `train ∩ test = 0`, `val ∩ test = 0`), **100% SP-DSL roundtrip verified** (`22,325` boards):
  - **Train**: `16,127` (`11,744` single-turn + `4,383` multi-turn, incl. `3,376` Qwen3.8-27B LV2-verified fine-grained & compound edits)
  - **Validation**: `793` (`558` single-turn + `235` multi-turn)
  - **Test**: `573` (`359` single-turn + `214` multi-turn)
- **Prior & Wetness Hygiene (`v6_audit_report.json`)**:
  - Signal-chain topological & bucket defects across 2,991 unique training boards: **0** (down from 787 defect occurrences in V5: duplicate blocks `234 → 0`, multi-amp `86 → 0`, no-op compressors `67 → 0`, cab-after-reverb `62 → 0`, drive-in-clean `57 → 0`, etc.).
  - Smooth monotonic wetness recalibration: `Roomy.dry_wet` median `0.650 → 0.222`, `Modulay.mix` `75.0% → 26.0%`, `MVerb.mix` `50.0% → 17.2%`, `dm-Reverb.mix` `39.4% → 13.9%`, `TAP Stereo Echo` dry/echo balance `-12.4/-4.0 dB → -0.8/-9.8 dB`.

### Pushing the Dataset to Hugging Face
```bash
huggingface-cli login
python annotation_pipeline/export_to_huggingface.py \
  --v6-dir /path/to/dataset/v6_sp_dsl \
  --out-dir ./hf_export_pedalm_v6 \
  --repo-id nitze/pedaLM-dataset \
  --push
```

---

## Benchmarks

### 1. V5 Full Zero-Leakage Test Set Ablation (`n = 412`: 359 Single-Turn + 53 Multi-Turn)

| Model | Single-Turn LV2 QC ↑ | Single-Turn $\Phi$ ↓ | Single-Turn CLAP ↑ | Multi-Turn Closer-to-GT ↑ | Multi-Turn Phys Dir ↑ | Multi-Turn CLAP Closer ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Base `Qwen3-0.6B` | 0.56% (2/359) | 0.2611* | N/A | 17.39% | −0.1707 | N/A |
| `w/o Pedal Isolated CoT` | **100.0%** | 0.2799 | 0.8014 | 27.45% | +0.0824 | 31.37% |
| **pedaLM (SP-Tree + Pedal Isolated CoT)** | 99.72% | **0.2649** | **0.8198** | **42.86%** | **+0.2265** | **44.90%** |

<sub>*Base `Qwen3-0.6B` single-turn $\Phi$ is computed over only the 2/359 samples that parsed. On `tier2_slot_swap`, Pedal Isolated CoT boosts Closer-to-GT from `29.41% → 64.71%` and direction score from `-0.197 → +0.359`.</sub>

### 2. V6 Per-Epoch Calibrated Validation (`-26.0 dBFS` Active-RMS, Stratified `10 ST + 10 MT` Zero-Leakage Val)

| Epoch | `eval_loss` | LV2 QC ↑ | ST $\Phi$ ↓ | ST CLAP ↑ | Plugin F1 ↑ | MT Closer-to-GT ↑ | MT CLAP Closer ↑ | Untouched Pres ↑ | Selection Score ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Ep 1 (`ckpt-252`) | 1.0227 | 95.0% | 0.2426 | 0.8610 | 0.146 | 44.4% | 44.4% | 95.8% | 0.7133 |
| **Ep 2 (`ckpt-504`, Deployed)** | 0.9601 | **100.0%** | 0.2148 | 0.8664 | **0.215** | **70.0%** | **80.0%** | **99.2%** | **0.8067** |
| Ep 3 (`ckpt-756`) | 0.9402 | **100.0%** | 0.2038 | 0.8809 | 0.186 | **70.0%** | 70.0% | 95.8% | 0.7961 |
| Ep 4 (`ckpt-1008`) | **0.9364** | 95.0% | 0.1924 | **0.8822** | 0.192 | 66.7% | 66.7% | 96.3% | 0.7885 |
| Ep 5 (`ckpt-1260`) | 0.9368 | 95.0% | 0.2103 | 0.8773 | 0.176 | 66.7% | 66.7% | 97.2% | 0.7844 |
| Ep 6 (`ckpt-1512`) | 0.9372 | 95.0% | **0.1771** | 0.8791 | 0.187 | 66.7% | 55.6% | 94.4% | 0.7758 |

---

## Quickstart

### 1. Environment Setup
```bash
git clone https://github.com/sharkirby/pedaLM.git
cd pedaLM
pip install -r requirements.txt
```
*(Real LV2 rendering requires a Linux MOD Desktop LV2 plugin bundle and `lv2_port_index_linux.json` configured in `lv2_env/lv2_engine_linux.py`.)*

### 2. Training (`Qwen3-0.6B` Multi-GPU BF16 SFT)
```bash
# Train pedaLM (SP-Tree + Pedal Isolated CoT, 6 epochs, per-epoch checkpoints)
BASE_MODEL=Qwen/Qwen3-0.6B \
DATA_DIR=./dataset/packed_qwen06b_v6_sp \
OUTPUT_DIR=./checkpoints/pedalm_qwen3_0.6b_v6_sp \
bash training/launch_sft_v6.sh

# Select best epoch checkpoint on zero-leakage stratified validation (Active-RMS -26 dBFS)
python evaluation/select_best_v6_ckpt.py \
  --ckpt-root ./checkpoints/pedalm_qwen3_0.6b_v6_sp \
  --raw-dir ./dataset/v6_sp_dsl \
  --out-json ./checkpoints/v6_ours_ckpt_selection.json
```

### 3. Calibrated & Cross-Excitation Evaluation
```bash
# Full calibrated test benchmark (LV2 Composite Phi + LAION CLAP + Text/Struct)
python evaluation/eval_v6_calibrated_suite.py \
  --model ./checkpoints/pedalm_qwen3_0.6b_v6_sp/checkpoint-504 \
  --raw-dir ./dataset/v6_sp_dsl \
  --out-json ./checkpoints/eval_v6_ours_cal26.json

# Style-matched unseen performance DI & cross-excitation ablation
python evaluation/eval_v6_cross_excitation.py \
  --raw-dir ./dataset/v6_sp_dsl \
  --models pedalm_v6=./checkpoints/eval_v6_ours_cal26.preds.jsonl \
  --out-json ./checkpoints/eval_v6_cross_excitation.json
```

### 4. Launch Locally or Deploy Live Demo (ModelScope Docker Studio / Modal / HF Space)

**Deploy public live demo on ModelScope Docker Studio (Recommended for China / Free CPU & GPU Studios):**
```bash
pip install -U modelscope
export MODELSCOPE_API_TOKEN="<your_token_from_modelscope.cn/my/myaccesstoken>"
python modelscope_space/deploy_to_modelscope.py \
  --push-model --stage-space --push-space \
  --model-stage ./hf_stage/model_repo \
  --model-repo <your_ms_user>/pedaLM-0.6B-v6 \
  --studio-repo <your_ms_user>/pedaLM
```
*(Create a blank Docker Studio at `https://modelscope.cn/studios/create` first; uses Aliyun mirrors + ModelScope Hub domestic CDN for fast builds and downloads.)*

**Alternative: Deploy public live GPU demo on Modal ($30/mo free credit, scales to 0 when idle, full NAM-Nano baking):**
```bash
pip install -U modal
modal setup
modal deploy modal_app/serve.py
```
This bakes `nitze/pedaLM-0.6B-v6` (`1.2 GB`), all 124 real LV2 plugins (`22 MB`), and 10 DIs (`6.1 MB`) directly into the Modal image with `max_containers=1` hard cost cap and `PEDALM_RATE_LIMIT_RPM=15` per-IP protection.

**Local self-hosted studio (strictly same-origin, zero external endpoint exposure):**
```bash
bash lv2_env/build_host.sh
GUITAR_MODEL_DIR=./checkpoints/pedalm_qwen3_0.6b_v6_sp/checkpoint-504 \
bash web_demo/start_server.sh
```
Open `http://127.0.0.1:8765` locally (set `PEDALM_API_TOKEN` if deploying behind your own private reverse proxy).

**Alternative: Deploy to Hugging Face Docker Space (requires HF PRO for Docker Spaces):**
```bash
# 1. Package inference-only weights (~1.2 GB) + compact 124 headless LV2 plugins (~22 MB) + 10 DIs (~8 MB)
python hf_space/deploy_to_hf.py --package-assets \
  --model-dir /path/to/checkpoints/qwen3_0.6b_sft_v6_sp_best \
  --lv2-env-dir /path/to/lv2_env \
  --di-dir /path/to/di_bank \
  --stage-dir ./hf_stage

# 2. Authenticate and push Model Hub + Docker Space (builds automatically on HF Spaces)
huggingface-cli login
python hf_space/deploy_to_hf.py --push-model --push-space \
  --stage-dir ./hf_stage \
  --model-repo nitze/pedaLM-0.6B-v6 \
  --space-repo nitze/pedaLM
```
The Docker Space includes built-in per-IP rate limiting (`PEDALM_RATE_LIMIT_RPM=20`), bounded generation queueing (`PEDALM_MAX_QUEUE=4`), automatic CPU/GPU detection (disables GPU-only tone baking cleanly on free CPU Spaces), and zero connection to any private server.

---

## License

Apache 2.0 (code and dataset cards). Individual LV2 plugins remain under their respective open-source licenses.
