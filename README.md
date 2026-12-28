# pedaLM

**Neural Electric Guitar & Bass Tone Generation, Surgical Multi-Turn Editing, and Zero-Shot Unseen-Gear Control over Real LV2 DSP Chains**

[![Live Demo on ModelScope Studio](https://img.shields.io/badge/Live%20Demo-ModelScope%20Studio%20(V13)-6366f1)](https://www.modelscope.cn/studios/sharkirby/pedaLM)
[![Weights on ModelScope](https://img.shields.io/badge/Weights-pedaLM--0.6B--v13-10b981)](https://www.modelscope.cn/models/sharkirby/pedaLM-0.6B-v13)
[![Live Demo on HF Spaces](https://img.shields.io/badge/Mirror-Hugging%20Face%20Space-2563eb)](https://huggingface.co/spaces/nitze/pedaLM)
[![License](https://img.shields.io/badge/License-Academic%20Non--Commercial%20Only-b91c1c)](#license)

**pedaLM** turns natural-language tone descriptions and iterative studio feedback into executable, real-time **MOD Desktop LV2** guitar & bass pedalboard chains across **121 curated real DSP plugins** (zero retrieval / zero RAG). Built on a compact `0.6B` backbone (`Qwen3-0.6B`), it combines **Full-121 Static Shared-Prefix `Card-Psycho v2.5`** acoustic hardware cards, **Pure Blind-Ear Acoustic Natural Selection (SFT + DPO + OOD GRPO)**, **Hammer Unseen-Gear & Counterfactual Polarity Symmetry (`↑` vs `↓反`)**, **BPE-Safe Dynamic Catalog-Conditioned Trie Decoding**, and a browser-playable **NAM-Nano** real-time tone baker.

---

## Key Capabilities & Innovations

- **SP-Tree Line DSL + BPE-Safe Dynamic Trie (`lv2_env/sp_dsl.py`, `lv2_env/sp_dsl_trie.py`)**:
  - Compact default-omitting serial & parallel (`split:`) pedalboard notation (`~45–50%` fewer tokens than JSON/Python DAG with **100% lossless LV2 parity**):
    ```dsl
    CollisionDrive(DRIVE=0.72, LEVEL=2.8, BRIGHT=0.62, GATE=-70)
    GxMetalAmp(DRIVE=11.8, PREGAIN=7.7, GAIN1=-2, TONE=0.39)
    GxCabMesa(CTreble=1.5)
    ```
  - **Dynamic Catalog-Conditioned Trie** (`SPDSLTrieIndex.from_catalog` / `from_card_text`) compiles in **~130–160 ms** from any hot-plugged card bank (real LV2, Hammer unseen aliases, or cross-format VST3 cards) with built-in duplicate-key and duplicate-block loop guards (`0.0%` illegal plugins/parameters).
- **Zero-RAG Full-121 Shared-Prefix `Card-Psycho v2.5` (`card_pipeline/dense_catalog_v13.py`, `training/shared_prefix_qwen3.py`)**:
  - Decouples every DSP device into **L0** (optional hardware/style/artist prior), **L1** (brand-scrubbed blind-ear timbre prose), **L2** (2-pass measured 11-axis knob behavior, `↑`/`↓反` polarity & enable conditions), plus a compact **~900-token Measured-LV2 Acoustic Top Routing Index** (`19,175` tokens total, zero truncation across all 121 devices).
  - Exact `SharedPrefixQwen3ForCausalLM` autograd (`loss_diff = 0.00`) accelerates training **~9×**, while precomputed static KV-cache (`pedalm-v13-prefix-fa0.kvstate`) delivers **`51 ms` cached TTFT** on RTX 5090 (`~1.0–1.5 s` TTFT on free 2-vCPU ModelScope Studio).
- **Pure Blind-Ear Acoustic Natural Selection (`V13`)**:
  - Replaces noisy community single-turn presets with a 2,186-prompt **4-Arm Same-Prompt Blind-Ear Tournament** (`SFT + Same-Prompt Acoustic DPO + OOD Random-Query GRPO`), collapsing community `GxUltraCab` over-bias from `95% → 19%` organically from audio alone while beating frontier 4-round multimodal `Astra 6.3` (**`62.5%` ST / `65.0%` MT**) and matching `DeepSeek-V4.1-Flash` (**`11×` faster**).
- **Hammer Unseen-Gear Generalization & Counterfactual Polarity Symmetry (`V14 P2-A`)**:
  - Strictly initial-letter disjoint train/test Hammer alias namespaces + paired `↑`/`↓反` mirror micro-curriculum + smooth alias-fraction `$0` GRPO push causal polarity symmetry (`dir_neg`) from **`0.0% → 100.0%`**, knob-swap accuracy from **`83.3% → 100.0%`**, 14.6k-token Full-121 counterfactual polarity to **`95.0%`**, and unseen-device editing (`H_anon_dev` Dynamic-Trie) to **`98.4%` BugFix / `100.0%` ST LV2 QC**.
- **Calibrated Acoustic Evaluation (`evaluation/audio_level_calib.py`, `evaluation/auraloss_full.py`)**:
  - Active-RMS (`-26.0 dBFS` nominal, `-30.5 dBFS` jazz) DI calibration + ITU-R BS.1770-4 `-18.0 LUFS` loudness alignment + full PyTorch `auraloss` (MR-STFT, IEC A-Weighted 128-bin Mel MR-STFT, Mid/Side SD-STFT) + LAION `larger_clap_music_and_speech` + bidirectional order-swapped Blind-Ear Audio Judge.

---

## Benchmarks

### 1. Bidirectional Debiased Blind-Ear Audio Showdown (`V13` vs Baselines & Frontier Models)

Audio-only, loudness-matched (`-18.0 dBFS`), order-swapped (`LR + RL`) blind-ear evaluation (`evaluation/eval_v13_blind_ear_showdown.py`):

| Matchup | Benchmark | Win Rate (Ours) ↑ | Record (W / L / T) | Mean Blind-Ear Score (Ours vs Opp) |
| :--- | :---: | :---: | :---: | :---: |
| **`pedaLM-0.6B-V13`** vs `V12 Full-121` | `ST-16` | **71.9%** | `9W / 2L / 5T` | **8.45** vs 7.78 |
| **`pedaLM-0.6B-V13`** vs `V10 GearRAG` | `ST-16` | **59.4%** | `7W / 4L / 5T` | **8.19** vs 7.98 |
| **`pedaLM-0.6B-V13`** vs `Astra 6.3` (4-Round Audio Loop) | `ST-16` | **62.5%** | `8W / 4L / 4T` | **8.28** vs 7.89 |
| **`pedaLM-0.6B-V13`** vs `DeepSeek-V4.1-Flash` (Full-121) | `ST-16` | 43.8% | `5W / 7L / 4T` | 8.12 vs 8.19 *(tone quality **8.16** > 8.06)* |
| **`pedaLM-0.6B-V13`** vs `V12 Full-121` | `MT-20` | **62.5%** | `10W / 5L / 5T` | **8.41** vs 8.40 |
| **`pedaLM-0.6B-V13`** vs `Astra 6.3` (Fair Audio Loop) | `MT-20` | **65.0%** | `9W / 3L / 8T` | **8.45** vs 8.36 |

### 2. Unseen-Gear Generalization, Causal Polarity Symmetry & Manual-Edit Retention (`V13` → `V14 P2-A`)

Evaluated under `DenseCatalogV13` (`evaluation/eval_v12_full121_suite.py`, `evaluation/eval_manual_param_edit_probe.py`) with **0% test-alias leakage**:

| Benchmark | `V13` (OOD GRPO) | `V14 P2-A` (Free Decode) | `V14 P2-A` (Dynamic-Trie) |
| :--- | :---: | :---: | :---: |
| **`H_counterfactual` Polarity-Flip `dir_neg` (`↓反`)** | 0.0% | **100.0%** (30/30) | — |
| **`H_counterfactual` Paired Polarity (`↑` & `↓反`)** | 0.0% | **100.0%** (30/30) | — |
| **`H_counterfactual` Paired Knob-Swap** | 83.3% | **100.0%** (30/30) | — |
| **`H_counterfactual_full121` (14.6k-tok Full Anon)** | — | **95.0%** (`pos 100% / neg 95%`) | — |
| **`H_anon_dev` BugFix-129** *(unseen device names, no L0)* | 70.5% | **93.0%** | **98.4%** (`127/129`) |
| **`H_anon_dev` ST-50** *(LV2 QC / BadP)* | 16.0% / 11.25% | 14.0% / **0.93%** | **100.0% / 0.00%** |
| **`H_anon_full` BugFix-129** *(unseen dev + knob names)* | 79.8% | **85.3%** | **86.8%** |
| **`H_anon_full` ST-50** *(LV2 QC / BadP / CLAP)* | 12.0% / 33.7% / 0.612 | 18.0% / 38.7% / 0.704 | **52.0% / 0.00% / 0.740** |
| **`R_canonical` BugFix-129 / ST-100 QC / BadP / `g_bass`** | 100% / 100% / 0.19% / 2 | **99.2% / 100% / 0.10% / 0** | — |
| **Mid-Conversation Manual Param Edit Probe (`n=36`)** | 77.8% *(pres 100%)* | **86.1%** *(pres **100%**, rev **0%**)* | — |

### 3. `Card-Psycho v2.5` Layer-by-Layer Causal Ablation (`V14 P2-A`, `evaluation/eval_p2b_card_layer_ablation.py`)

| Card Representation | Prefix Tokens | Real BF-129 ↑ | Real ST-50 QC ↑ | BadP ↓ | `m_amp` / `g_bass` ↓ | Uniq ↑ | CLAP ↑ | MR-STFT ↓ | Mel-AW ↓ | AnonDev BF-129 ↑ | CFR Paired ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Full Card-Psycho v2.5` (`L0+L1+L2+TopIdx`)** | 19,175 | **99.2%** | **100.0%** | 0.19% | **0 / 0** | **39** | **0.8173** | **3.189** | **2.348** | **93.0%** | **100.0%** |
| `w/o L0 Prior` (`L1+L2+TopIdx`) | 14,145 | 98.4% | 100.0% | **0.00%** | 0 / 0 | 38 | 0.7927 | 3.478 | 2.642 | **93.0%** | — |
| `w/o L1 Blind-Ear Prose` (`L0+L2+TopIdx`) | 10,583 | 98.4% | 100.0% | 0.14% | 0 / 0 | 37 | 0.7851 | 4.014 | 2.998 | 92.2% | — |
| `w/o TopIndex` (`DenseCatalogV12` fmt) | 18,303 | 97.7% | 96.0% | 0.68% | 3 / 6 | 32 | 0.8168 | 3.230 | 2.357 | 82.9% | — |
| `Card-Raw` *(Names + Ranges ONLY)* | 7,597 | 94.6% | 98.0% | 1.27% | 1 / 13 | 31 | 0.7779 | 3.786 | 3.014 | 82.2% | **0.0%** |

---

## Repository Structure

```text
pedaLM/
├── lv2_env/                        # Headless C LV2 host, SP-Tree DSL, canonical registry & BPE-safe Dynamic Trie
│   ├── sp_dsl.py                   # SP-Tree Line DSL parser, serializer & roundtrip validator
│   ├── sp_dsl_trie.py              # BPE-safe static & Dynamic Catalog-Conditioned Trie (`from_catalog`/`from_card_text`)
│   ├── canonical_aliases.json      # Clean-121 canonical short-name registry
│   ├── lv2_offline_host.c          # Portable headless C LV2 host (builds via build_host.sh)
│   └── lv2_engine_linux.py         # Deterministic 48 kHz stereo LV2 runtime
├── card_pipeline/                  # Card-Psycho v2.5 profiling, DenseCatalogV12/V13 & Hammer anonymization
│   ├── probes.py / card_gen.py     # Multi-dynamic DSP probes & isolated LV2 card extraction
│   ├── psycho_card.py / l0_hardware_kb.py / build_v25_psycho_cards.py
│   ├── dense_catalog_v12.py / dense_catalog_v13.py  # Full-121 static catalog + measured-LV2 top routing index
│   └── hammer_alias.py             # Strictly disjoint train/test Hammer alias namespaces
├── training/                       # Shared-Prefix SFT, Same-Prompt DPO, and Online LV2/Acoustic/Hammer GRPO
│   ├── shared_prefix_qwen3.py      # Bit-exact Shared-Prefix autograd + StaticPrefixGenerator KV reuse
│   ├── synth_v13_acoustic_tournament.py / build_v13_acoustic_dataset.py / train_dpo_v13_shared_prefix.py
│   ├── train_grpo_v13_acoustic.py  # V13 OOD Random-Query Blind-Ear + Procedural-MT GRPO
│   ├── build_v14_p2a_dataset.py / build_v14_p2a_stage15.py / train_grpo_v14_p2a.py  # V14 Hammer + Polarity Symmetry
│   └── train_sft_v12_full121.py    # Dual-GPU DDP Shared-Prefix Full-121 SFT trainer
├── evaluation/                     # Calibrated LV2, Auraloss, CLAP, Blind-Ear Showdown & Causal Ablations
│   ├── audio_level_calib.py / auraloss_full.py
│   ├── eval_v12_full121_suite.py   # Full-121 + Hammer (Free & Dynamic-Trie) + Counterfactual suite
│   ├── eval_v13_blind_ear_showdown.py / eval_v14_vs_v13_showdown.py
│   ├── eval_p2b_card_layer_ablation.py  # 5-way Card-Psycho v2.5 causal layer ablation
│   ├── eval_manual_param_edit_probe.py  # 36-case mid-conversation manual parameter edit benchmark
│   └── eval_llm_user_multiturn.py / llm_user_sim.py
├── annotation_pipeline/            # V5 -> V8 corpus cleaning, multi-turn synthesis & HF export
├── docs/                           # Interactive Web Studio frontend (knob & raw-DSL sync + AudioWorklet live rig)
├── web_demo/                       # FastAPI studio backend + NAM-Nano real-time tone baker
├── modelscope_space/               # ModelScope Docker Studio deployment kit (Q5_K_M + precomputed .kvstate)
├── hf_space/                       # Hugging Face Docker Space deployment kit
└── modal_app/                      # Modal Serverless GPU deployment
```

---

## Quickstart

### 1. Environment Setup
```bash
git clone https://github.com/sharkirby/pedaLM.git
cd pedaLM
pip install -r requirements.txt
bash lv2_env/build_host.sh
```

### 2. Run Full-121 + Hammer (Free & Dynamic-Trie) + Counterfactual Suite
```bash
python evaluation/eval_v12_full121_suite.py \
  --model /path/to/pedaLM-0.6B-v14-p2a \
  --catalog-v13 \
  --eval-dynamic-trie \
  --out ./eval_v14_full121.json
```

### 3. Run 5-Way `Card-Psycho v2.5` Layer Ablation
```bash
python evaluation/eval_p2b_card_layer_ablation.py \
  --model /path/to/pedaLM-0.6B-v14-p2a \
  --st-n 50 \
  --out ./eval_p2b_card_ablation.json
```

### 4. Live Public Studio
Try the live V13 Studio directly at **[ModelScope Studio (`sharkirby/pedaLM`)](https://www.modelscope.cn/studios/sharkirby/pedaLM)** (runs `Q5_K_M` + precomputed `19,175`-token `.kvstate` prefix + BPE-safe SP-DSL Trie + real 48 kHz LV2 rendering on free CPU).

---

## License

**Academic Research & Non-Commercial Use Only** — see [`LICENSE`](./LICENSE) (*pedaLM Academic Research Only Non-Commercial License v1.0*).

- **Strictly prohibited**: any commercial use, SaaS/API/product monetization, commercial fine-tuning/distillation, or commercial redistribution.
- **Permitted**: non-commercial academic research, teaching, and personal evaluation with attribution and notice retention.
- **Third-party components**: `Qwen3-0.6B` (Apache-2.0) and bundled open-source MOD Desktop LV2 DSP plugins (GPL/LGPL/MIT/ISC) remain under their respective upstream licenses. Any third-party commercial hardware or plugin names referenced in academic evaluations are trademarks of their respective owners, used strictly for non-commercial evaluation with no affiliation or endorsement.
