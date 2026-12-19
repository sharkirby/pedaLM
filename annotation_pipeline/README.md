# pedaLM Annotation & Data Synthesis Pipeline

This directory contains the end-to-end data curation, wetness/prior calibration, LV2-grounded fine-grained & compound edit synthesis, and Hugging Face export scripts for **pedaLM**.

## Pipeline Stages (V5 → V6 Clean + Fine-Grained/Compound)

```text
Raw/V5 SP-DSL Boards (train/val/test, zero board-id overlap)
   │
   ├─► 1. build_v6_clean_priors.py
   │      • Enforces canonical guitar/bass signal-chain order
   │        (gate → pitch → wah → comp → pre-EQ → drive → amp → cab → post-EQ → mod → delay → reverb)
   │      • Removes duplicate blocks, multi-amp/multi-cab stacks, drive in clean buckets,
   │        guitar amps & wet space in bass_clean, no-op compressors (thr=0), non-ambient reverse reverb
   │      • Smooth monotonic wetness recalibration across 15+ reverb/delay plugins
   │      • Verifies 100% LV2 audio execution QC
   │
   ├─► 2. synth_v6_fine_compound_mt.py
   │      • Phase A (--phase candidates): Programmatically generates & LV2-verifies
   │        3,730 surgical multi-turn edit pairs across 19 acoustic/knob axes:
   │          - tier1_fine_param            (single surgical knob edit)
   │          - tier4_compound_2way         (2 orthogonal edits across blocks, e.g. "前级gain调小+混响减弱")
   │          - tier4_compound_3way         (3 orthogonal edits)
   │          - tier5_compound_struct_param (1 canonical structure change + 1 fine knob edit)
   │      • Phase B (--phase qwen): Local Qwen3.8-27B-FP8 synthesizes diverse Chinese
   │        musician follow-ups (45% direct knob/component, 35% mixed, 20% perceptual)
   │        + strictly grounded first-person Pedal Isolated Delta-CoT (99.3% strict-audit pass)
   │
   ├─► 3. sync_v6_cot_with_qwen27.py
   │      • Rewrites CoTs for all wetness/prior-repaired boards via local Qwen3.8-27B-FP8
   │        (99.9% strict-audit pass) to eliminate CoT-to-DSL numeric/semantic contradictions
   │
   ├─► 4. assemble_and_pack_v6.py  &  build_v6_nocot_pack.py
   │      • Merges all splits with strict zero-leakage assertion (train ∩ val ∩ test = ∅)
   │      • Audits topology defects (0/2,991) & wetness distributions
   │      • Packs Qwen3 chat JSONLs with 100% SP-DSL roundtrip verification
   │      • Optionally strips <think> blocks for `w/o Pedal Isolated CoT` ablation
   │
   └─► 5. export_to_huggingface.py
          • Exports sanitized `single_turn` + `multi_turn` splits + Dataset Card
            ready for `huggingface_hub` upload
```

## Quick Commands

```bash
# 1. Clean wetness & signal-chain priors (CPU + LV2)
python annotation_pipeline/build_v6_clean_priors.py

# 2. Generate LV2-verified fine-grained & compound edit candidates (CPU + LV2)
python annotation_pipeline/synth_v6_fine_compound_mt.py --phase candidates

# 3. Run local Qwen3.8-27B teacher (vLLM on 127.0.0.1:8008) for synthesis & CoT sync
python annotation_pipeline/synth_v6_fine_compound_mt.py --phase qwen --workers 64
python annotation_pipeline/sync_v6_cot_with_qwen27.py --workers 64

# 4. Assemble, audit, and pack Qwen3-0.6B chat training splits
python annotation_pipeline/assemble_and_pack_v6.py
python annotation_pipeline/build_v6_nocot_pack.py

# 5. Export to Hugging Face Hub
python annotation_pipeline/export_to_huggingface.py \
  --v6-dir /path/to/dataset/v6_sp_dsl \
  --out-dir ./hf_export_pedalm_v6 \
  --repo-id sharkirby/pedaLM-dataset \
  --push
```

## Acoustic-Aware Gear Card & V7 Expansion Scripts
- `../card_pipeline/`: Automated LV2 probing (`probes.py`, `card_gen.py`), psychoacoustic compression (`psycho_card.py`), and synthetic virtual hardware cards (`virtual_devices.py`) for zero-shot cross-platform hardware generalization (see `card_pipeline/PIPELINE.md`).
- `annotate_expansion_v7_linux.py`, `annotate_highgain_blind_v7.py`, `expand_v7_with_qwen27.py`, `fit_ndsp_and_repair_community_linux.py`: Next-generation expansion scripts for high-gain blind annotation, community preset repair, and commercial amp/pedal acoustic matching.
