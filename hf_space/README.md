---
title: pedaLM
emoji: 🎸
colorFrom: blue
colorTo: purple
sdk: docker
app_port: 7860
short_description: Neural guitar & bass tone generation over 124 real LV2 DSP plugins
pinned: false
license: other
license_name: pedalm-academic-noncommercial-1.0
---

# pedaLM · Neural Guitar & Bass LV2 Tone Studio

**pedaLM** turns natural-language tone requests and iterative studio feedback into executable **MOD Desktop LV2** guitar & bass pedalboard chains across **124 real DSP plugins**, paired with **Pedal Isolated Chain-of-Thought** reasoning and interactive real-time LV2 knob auditioning.

- **Code & Research**: https://github.com/sharkirby/pedaLM
- **Model Weights**: https://huggingface.co/nitze/pedaLM-0.6B-v6
- **Runtime**: Runs on both **Free CPU Basic** (LLM + 124 real C/C++ LV2 plugins) and **GPU Spaces** (additionally enables real-time NAM-Nano Web Audio sound-card tone baking).

## Space Environment Variables (Optional)

| Variable | Default | Description |
| :--- | :--- | :--- |
| `PEDALM_MODEL_ID` | `nitze/pedaLM-0.6B-v6` | Hugging Face model repo ID or local path |
| `PEDALM_ASSETS_REPO` | *(same as `PEDALM_MODEL_ID`)* | HF repo hosting `lv2_plugins_124.tar.gz` & `di_bank_10.tar.gz` |
| `PEDALM_RATE_LIMIT_RPM` | `20` | Per-IP sliding-window requests/min on generation endpoints |
| `PEDALM_MAX_QUEUE` | `4` | Max concurrent queued generation requests |
| `PEDALM_CPU_BF16` | `1` | Use BF16 weights on CPU (halves RAM usage to ~1.2 GB) |
| `PEDALM_MAX_NEW_TOKENS` | `768` (CPU) / `1280` (GPU) | Max generated tokens per turn |
