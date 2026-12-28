#!/usr/bin/env python3
"""V13 Full-Scale Pure Blind-Ear Acoustic Natural Selection Pipeline (2,200 prompts × 4 arms = 8,800 LV2 chains).

Zero human/text brand priors ("拍脑袋先验"):
  - Arm 1 (`v12_full121`):   Current V12 Full-121 GRPO policy (batched StaticPrefix KV-cache -> exposes shortcuts!)
  - Arm 2 (`v10_gearrag`):   Current V10 GearRAG GRPO policy (batched)
  - Arm 3 (`blind_ham_1`):   V11 Hammer-Blind (`anon_dev`, `include_l0=False` — ZERO brand names!) over
                             THD-stratified + uniformly rotated anti-monopoly cab+amp sub-pool (`temp=0.0`)
  - Arm 4 (`blind_ham_2`):   V11 Hammer-Blind (`anon_dev`, `include_l0=False` — ZERO brand names!) over
                             a DISJOINT cab+amp sub-pool (`temp=0.55`, ensuring wide exploration)

  Stage 1A: Fast batched GPU generation on GPU 1 (or specified `--device`), fully resumable per-arm JSONL.
  Stage 1B: 16-worker parallel LV2 rendering on genre-matched Active-RMS calibrated musical DIs,
            exact real-plugin unaliasing (both DSL & CoT), loudness-matching (-18 dBFS), and 12.4s 4-clip MP3 packing.
  Stage 2:  12-thread resumable `Same-Prompt Tournament-4pack` blind-ear Astra arena (ZERO plugin names/DSL shown,
            random clip permutation, line-by-line JSONL flush, live `/v1/dashboard/billing/usage` budget watchdog).
            Produces:
              - Emergent pure-acoustic distribution `P_acoustic(cab, amp | genre)`
              - SFT Gold winners (`s_win >= 7.5` / `>= 8.0`)
              - Exact Same-Prompt Acoustic DPO pairs `(y_win, y_lose)` with `margin >= 1.5`!
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import random
import re
import sys
import threading
import time
import urllib.request
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path("/data/local/guitar_oia_train")
for _p in (ROOT / "lv2_env", ROOT / "scripts", ROOT / "card_pipeline"):
    if _p.exists() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import audio_level_calib as calib  # type: ignore
import lv2_engine_linux as eng  # type: ignore
import sp_dsl  # type: ignore
from build_v8_multiturn_sft import detect_dead_dry_blocks  # type: ignore
from build_v10_card_sft import SYSTEM_PROMPT_CARD_TEMPLATE  # type: ignore
from build_v11_hammer_sft import format_hammer_system_prompt  # type: ignore
from eval_astra_mt20_fair_and_judge import CONN_PATH as ASTRA_CONN_PATH, write_mp3_stereo  # type: ignore
from eval_micro_astra_calib import _clip_28s_norm, call_micro_astra  # type: ignore
from gear_rag import SlotStratifiedGearRAG  # type: ignore
from hammer_alias import HammerAliasMap  # type: ignore
from shared_prefix_qwen3 import StaticPrefixGenerator, clone_dynamic_cache  # type: ignore

PROMPTS_PATH = ROOT / "dataset/v13_studio_data/prompts_2200.jsonl"
OUT_DIR = ROOT / "dataset/v13_acoustic_tournament"
MP3_DIR = OUT_DIR / "mp3_t4"
DI_DIR = ROOT / "di_bank"

V12_CKPT = ROOT / "checkpoints/qwen3_0.6b_grpo_v12_full121_auraloss"
V10_CKPT = ROOT / "checkpoints/qwen3_0.6b_grpo_v10_card_auraloss"
V11_CKPT = ROOT / "checkpoints/qwen3_0.6b_grpo_v11_hammer_auraloss"
V12_SYS_PATH = ROOT / "card_pipeline/out/cards_v25/v12_canonical_system_prompt.txt"
CARD_V2_DIR = ROOT / "card_pipeline/out/cards_v2"

DI_SPEC = {
    "chug": ("Gibson_chug.wav", 4.5, -26.0),
    "rock": ("Rock_strat.wav", 4.5, -26.0),
    "funk": ("Funk_strat.wav", 4.5, -26.0),
    "jazz": ("Gibson_jazz.wav", 4.5, -30.0),
    "solo": ("Gibson_rock_solo.wav", 4.5, -26.0),
    "fbass": ("fingering_bass.wav", 4.5, -26.0),
    "sbass": ("Funky_slap_bass.wav", 4.5, -26.0),
}

GUITAR_CABS = ["GxCabMesa", "GxCabMarshall", "GxCabHighGain", "GxCabAC30", "GxCabTwin", "GxCabBassman", "GxUltraCab"]
BASS_CABS = ["GxCabBass15", "GxCabBassman", "GxCabMesa", "GxUltraCab"]

SLOT_SUB_POOLS = {
    "chorus": ["TapChorusFlanger", "CsChorus1", "TripleChorus"],
    "phaser": ["CapsPhaserII", "CsPhaser1", "InvadaPhaserStereo"],
    "tremolo": ["TapTremolo", "PingPongPan"],
    "wah": ["AutoWah", "GxQuack", "CapsAutoFilter"],
    "octaver": ["dm-Octaver", "Drop", "Capo", "SuperWhammy", "Harmonizer2"],
    "fuzz": [
        "OpenBigMuff", "GxVintageFuzz", "GxSunFace", "GxAxisFace", "GxKnightFuzz",
        "GxToneBender", "GxToneMachine", "GxVoodooFuzz", "GxHyperion", "GxSuperFuzz",
        "GxFz1s", "GxFz1b", "GxVoxTonebender", "dm-Fuzz",
    ],
    "gate": ["abGate", "CollisionDrive"],
    "comp": ["InvadaCompMono", "ZamComp"],
}


def pick_di_key(row: Dict[str, Any]) -> str:
    inst = str(row.get("instrument", "guitar")).lower()
    pl = str(row.get("prompt", "")).lower()
    sb = str(row.get("style_bucket", "")).lower()
    if inst == "bass" or "bass" in sb:
        if any(w in pl for w in ("slap", "拍弦", "放克", "funk")):
            return "sbass"
        return "fbass"
    if any(w in pl for w in ("金属", "metal", "闷音", "djent", "激流", "死亡", "chug", "降弦")):
        return "chug"
    if any(w in pl for w in ("solo", "主音", "独奏", "lead", "融合")):
        return "solo"
    if any(w in pl for w in ("爵士", "jazz", "空灵", "shoegaze", "ambient", "梦幻", "后摇", "铺底")):
        return "jazz"
    if any(w in pl for w in ("放克", "funk", "合唱", "chorus", "切音", "clean", "清音", "city pop")):
        return "funk"
    return "rock"


def _unalias_tree_recursive(node: Any, alias_to_dev: Dict[str, str], a2d_lower: Dict[str, str]) -> Any:
    if isinstance(node, dict):
        out = {}
        for k, v in node.items():
            if k == "plugin" and isinstance(v, str):
                s = v.strip()
                out[k] = alias_to_dev.get(s) or a2d_lower.get(s.lower()) or s
            else:
                out[k] = _unalias_tree_recursive(v, alias_to_dev, a2d_lower)
        return out
    if isinstance(node, list):
        return [_unalias_tree_recursive(x, alias_to_dev, a2d_lower) for x in node]
    return node


def unalias_board_full(raw_b: Dict[str, Any], hmap: HammerAliasMap) -> Optional[Dict[str, Any]]:
    """Unalias BOTH `blocks` AND `sp_tree` cleanly so `board_json_to_sp_dsl` always emits 100% real LV2 names."""
    un_b = hmap.unalias_board(raw_b)
    if un_b is None:
        return None
    a2d_lower = {k.lower(): v for k, v in hmap.alias_to_dev.items()}
    if "sp_tree" in un_b and un_b["sp_tree"] is not None:
        un_b["sp_tree"] = _unalias_tree_recursive(un_b["sp_tree"], hmap.alias_to_dev, a2d_lower)
    return un_b


def unalias_text(text: str, hmap: HammerAliasMap) -> str:
    """Replace Hammer device aliases in <think> text back to real LV2 names (longest match first)."""
    if not text or hmap.mode == "real":
        return text
    out = text
    for al in sorted(hmap.alias_to_dev.keys(), key=len, reverse=True):
        real = hmap.alias_to_dev[al]
        out = re.sub(rf"(?<![A-Za-z0-9_]){re.escape(al)}(?![A-Za-z0-9_])", real, out)
    return out


def extract_think(raw: str) -> str:
    m = re.search(r"<think>(.*?)</think>", raw, flags=re.S)
    return m.group(1).strip() if m else ""


def extract_plugins(board: Optional[Dict[str, Any]]) -> List[str]:
    if not board:
        return []
    return [str(b.get("plugin", "")).strip() for b in (board.get("blocks") or []) if b.get("plugin")]


def load_done_map(path: Path) -> Dict[str, Dict[str, Any]]:
    done: Dict[str, Dict[str, Any]] = {}
    if not path.exists():
        return done
    for ln in path.open(encoding="utf-8"):
        if not ln.strip():
            continue
        try:
            obj = json.loads(ln)
            pid = obj.get("pid")
            if pid:
                done[pid] = obj
        except Exception:
            pass
    return done


def append_jsonl(path: Path, obj: Dict[str, Any], lock: Optional[threading.Lock] = None) -> None:
    line = json.dumps(obj, ensure_ascii=False) + "\n"
    if lock is not None:
        with lock:
            with path.open("a", encoding="utf-8") as f:
                f.write(line)
                f.flush()
    else:
        with path.open("a", encoding="utf-8") as f:
            f.write(line)
            f.flush()


# ---------- Fast Batched Generation Engines ----------

@torch.no_grad()
def generate_v12_cached_batch(
    sp_gen: StaticPrefixGenerator,
    prompts: List[str],
    max_new_tokens: int = 860,
    temperature: float = 0.0,
) -> List[str]:
    """Batched StaticPrefix KV-cached generation (prefills 18.3k prefix ONCE, decodes B prompts in parallel!)."""
    B = len(prompts)
    tok = sp_gen.tok
    device = sp_gen.model.device
    eos_id = tok.eos_token_id
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else eos_id

    suf_list = []
    for p in prompts:
        ids = sp_gen._suffix_ids([{"role": "user", "content": p}])[0]
        suf_list.append(ids)
    max_suf = max(int(x.shape[0]) for x in suf_list)

    # Left-pad suffixes so last token position aligns for batched decoding
    suf_pad = torch.full((B, max_suf), pad_id, dtype=torch.long, device=device)
    suf_mask = torch.zeros((B, max_suf), dtype=torch.long, device=device)
    for i, ids in enumerate(suf_list):
        L = int(ids.shape[0])
        suf_pad[i, max_suf - L :] = ids
        suf_mask[i, max_suf - L :] = 1

    full_mask = torch.cat([torch.ones((B, sp_gen.prefix_len), dtype=torch.long, device=device), suf_mask], dim=1)
    # Position IDs: prefix ends at prefix_len-1; real suffix tokens start at prefix_len
    pos_ids = torch.zeros((B, max_suf), dtype=torch.long, device=device)
    for i, ids in enumerate(suf_list):
        L = int(ids.shape[0])
        pos_ids[i, max_suf - L :] = torch.arange(sp_gen.prefix_len, sp_gen.prefix_len + L, device=device)
        if max_suf - L > 0:
            pos_ids[i, : max_suf - L] = sp_gen.prefix_len

    cache = clone_dynamic_cache(sp_gen.base_cache, batch_size=B, device=device)
    out = sp_gen.model(
        input_ids=suf_pad,
        attention_mask=full_mask,
        position_ids=pos_ids,
        past_key_values=cache,
        use_cache=True,
    )
    logits = out.logits[:, -1, :]
    if temperature > 0:
        probs = torch.softmax(logits / temperature, dim=-1)
        next_tok = torch.multinomial(probs, num_samples=1)
    else:
        next_tok = logits.argmax(dim=-1, keepdim=True)

    cur_pos = torch.tensor([sp_gen.prefix_len + int(ids.shape[0]) for ids in suf_list], dtype=torch.long, device=device).unsqueeze(1)
    finished = (next_tok[:, 0] == eos_id)
    gen_cols = [next_tok[:, 0].tolist()]

    for _ in range(max_new_tokens - 1):
        if bool(finished.all()):
            break
        full_mask = torch.cat([full_mask, (~finished).long().unsqueeze(1)], dim=1)
        step_in = torch.where(finished.unsqueeze(1), torch.full_like(next_tok, pad_id), next_tok)
        out = sp_gen.model(
            input_ids=step_in,
            attention_mask=full_mask,
            position_ids=cur_pos,
            past_key_values=cache,
            use_cache=True,
        )
        logits = out.logits[:, -1, :]
        if temperature > 0:
            probs = torch.softmax(logits / temperature, dim=-1)
            next_tok = torch.multinomial(probs, num_samples=1)
        else:
            next_tok = logits.argmax(dim=-1, keepdim=True)
        next_tok = torch.where(finished.unsqueeze(1), torch.full_like(next_tok, eos_id), next_tok)
        gen_cols.append(next_tok[:, 0].tolist())
        finished = finished | (next_tok[:, 0] == eos_id)
        cur_pos = cur_pos + (~finished).long().unsqueeze(1)

    del cache
    texts = []
    for i in range(B):
        toks = []
        for col in gen_cols:
            t = col[i]
            if t == eos_id:
                break
            toks.append(t)
        texts.append(tok.decode(toks, skip_special_tokens=True).strip())
    return texts


@torch.no_grad()
def generate_hf_batch(
    model,
    tok,
    sys_prompts: List[str],
    user_prompts: List[str],
    max_new_tokens: int = 720,
    temperature: float = 0.0,
) -> List[str]:
    texts_in = [
        tok.apply_chat_template(
            [{"role": "system", "content": sp}, {"role": "user", "content": up}],
            tokenize=False,
            add_generation_prompt=True,
        )
        for sp, up in zip(sys_prompts, user_prompts)
    ]
    enc = tok(texts_in, return_tensors="pt", padding=True).to(model.device)
    in_len = int(enc["input_ids"].shape[1])
    gen_kwargs: Dict[str, Any] = {"max_new_tokens": max_new_tokens, "pad_token_id": tok.pad_token_id}
    if temperature > 0:
        gen_kwargs.update({"do_sample": True, "temperature": temperature, "top_p": 0.92})
    else:
        gen_kwargs["do_sample"] = False
    out = model.generate(**enc, **gen_kwargs)
    return [tok.decode(out[i][in_len:], skip_special_tokens=True).strip() for i in range(len(user_prompts))]


def build_thd_stratified_blind_pool(
    rag: SlotStratifiedGearRAG,
    row: Dict[str, Any],
    forced_cab: str,
    exclude_amps: Sequence[str],
    rng: random.Random,
) -> List[str]:
    """Build a 9-card pool with ZERO brand rules:
    - 1 uniformly assigned cab (disjoint across arms)
    - 2 amps: 1 lower-THD + 1 higher-THD (purely from measured LV2 default_psycho saturation_thd!)
    - 2 drives: 1 lower-THD + 1 higher-THD (or 1 fuzz if requested!)
    - 4 FX covering requested functional slots + diverse ambient/dynamic slots (respecting forbid_slots)
    """
    inst = str(row.get("instrument", "guitar")).lower()
    is_bass = inst == "bass"
    req_slots = list(row.get("req_slots") or [])
    forbid_slots = set(row.get("forbid_slots") or [])

    # Sort amps by measured LV2 THD (zero brand names!)
    all_amps = [n for n in rag.by_slot["amp"] if (rag.is_bass_dev.get(n, False) == is_bass)] or list(rag.by_slot["amp"])
    cand_amps = [a for a in all_amps if a not in exclude_amps] or all_amps
    cand_amps.sort(key=lambda n: float(rag.by_name[n]["default_psycho"].get("saturation_thd", 0.0)))
    mid_a = max(1, len(cand_amps) // 2)
    low_amps = cand_amps[:mid_a]
    high_amps = cand_amps[mid_a:] or cand_amps
    picked_amps = [rng.choice(low_amps)]
    hi_cands = [a for a in high_amps if a not in picked_amps]
    if hi_cands:
        picked_amps.append(rng.choice(hi_cands))

    # Drives: stratified by measured LV2 THD (with fuzz slot if explicitly requested)
    all_drives = [n for n in rag.by_slot["drive"] if (not rag.is_bass_dev.get(n, False) or is_bass)]
    all_drives.sort(key=lambda n: float(rag.by_name[n]["default_psycho"].get("saturation_thd", 0.0)))
    mid_d = max(1, len(all_drives) // 2)
    picked_drives: List[str] = []
    if "fuzz" in req_slots:
        fz = [n for n in SLOT_SUB_POOLS["fuzz"] if n in rag.by_name]
        if fz:
            picked_drives.append(rng.choice(fz))
    if not picked_drives:
        picked_drives.append(rng.choice(all_drives[:mid_d]))
    if "heavy_drive" not in forbid_slots:
        hi_d = [d for d in all_drives[mid_d:] if d not in picked_drives]
        if hi_d:
            picked_drives.append(rng.choice(hi_d))
    else:
        lo_d = [d for d in all_drives[:mid_d] if d not in picked_drives]
        if lo_d:
            picked_drives.append(rng.choice(lo_d))

    # Functional FX slots (zero brand bias: uniform choice within functional slot!)
    picked_fx: List[str] = []
    for rsl in req_slots:
        if len(picked_fx) >= 4:
            break
        if rsl in SLOT_SUB_POOLS:
            cands = [n for n in SLOT_SUB_POOLS[rsl] if n in rag.by_name and n not in picked_fx and n not in picked_drives]
            if cands:
                picked_fx.append(rng.choice(cands))
        elif rsl in rag.by_slot:
            cands = [n for n in rag.by_slot[rsl] if (not rag.is_bass_dev.get(n, False) or is_bass) and n not in picked_fx]
            if cands:
                picked_fx.append(rng.choice(cands))

    fill_order = ["comp", "gate", "eq_filter", "delay", "reverb", "mod_pitch"]
    rng.shuffle(fill_order)
    for sl in fill_order:
        if len(picked_fx) >= 4:
            break
        if sl in forbid_slots:
            continue
        if sl == "mod_pitch" and "chorus" in forbid_slots:
            cands = [n for n in rag.by_slot.get(sl, []) if n not in SLOT_SUB_POOLS["chorus"] and n not in picked_fx]
        else:
            cands = [n for n in rag.by_slot.get(sl, []) if (not rag.is_bass_dev.get(n, False) or is_bass) and n not in picked_fx]
        if cands:
            picked_fx.append(rng.choice(cands))

    cards = [forced_cab] + picked_amps + picked_drives + picked_fx
    seen = set()
    uniq = []
    for c in cards:
        if c not in seen and c in rag.by_name:
            seen.add(c)
            uniq.append(c)
    rng.shuffle(uniq)
    return uniq[:9]


# ---------- Stage 1A: Generate All 4 Arms ----------

def run_stage1a(prompts: List[Dict[str, Any]], device: str, bs_v12: int, bs_other: int) -> None:
    rag = SlotStratifiedGearRAG(CARD_V2_DIR)
    slot_map = {p["name"]: p["slot"] for p in rag.profiles}
    v12_sys = V12_SYS_PATH.read_text(encoding="utf-8")

    # --- Arm 1: V12 Full-121 (Cached StaticPrefix Batched) ---
    p_v12 = OUT_DIR / "arm_v12_full121.jsonl"
    done_v12 = load_done_map(p_v12)
    todo_v12 = [r for r in prompts if r["pid"] not in done_v12]
    if todo_v12:
        t0 = time.time()
        print(f"[Stage 1A - Arm 1/4] V12 Full-121 todo={len(todo_v12)} (bs={bs_v12}) on {device}...", flush=True)
        tok12 = AutoTokenizer.from_pretrained(str(V12_CKPT), trust_remote_code=True)
        tok12.padding_side = "left"
        if tok12.pad_token is None:
            tok12.pad_token = tok12.eos_token
        mod12 = AutoModelForCausalLM.from_pretrained(str(V12_CKPT), dtype=torch.bfloat16, device_map=device, trust_remote_code=True).eval()
        sp_gen = StaticPrefixGenerator(mod12, tok12, v12_sys, offload_base_cache=False)
        print(f"    Prefilled V12 static prefix ({sp_gen.prefix_len} toks, {sp_gen.kv_mb:.0f} MB) in {sp_gen.cold_prefill_ms:.0f}ms", flush=True)
        for s in range(0, len(todo_v12), bs_v12):
            chunk = todo_v12[s : s + bs_v12]
            outs = generate_v12_cached_batch(sp_gen, [r["prompt"] for r in chunk], max_new_tokens=860, temperature=0.0)
            retry_idx = []
            for i, (r, raw) in enumerate(zip(chunk, outs)):
                b, _ = sp_dsl.extract_board_from_text(raw, allow_json_fallback=False)
                if not b or not b.get("blocks"):
                    retry_idx.append(i)
            if retry_idx:
                r_outs = generate_v12_cached_batch(sp_gen, [chunk[i]["prompt"] for i in retry_idx], max_new_tokens=960, temperature=0.55)
                for i, raw2 in zip(retry_idx, r_outs):
                    outs[i] = raw2
            for r, raw in zip(chunk, outs):
                b, _ = sp_dsl.extract_board_from_text(raw, allow_json_fallback=False)
                plgs = extract_plugins(b)
                rec = {
                    "pid": r["pid"], "arm": "v12_full121",
                    "ok_parse": bool(b and b.get("blocks")),
                    "dsl": sp_dsl.board_json_to_sp_dsl(b) if (b and b.get("blocks")) else "",
                    "think": extract_think(raw),
                    "plugins": plgs,
                    "cabs": [x for x in plgs if slot_map.get(x) == "cab"],
                    "amps": [x for x in plgs if slot_map.get(x) == "amp"],
                }
                append_jsonl(p_v12, rec)
                done_v12[r["pid"]] = rec
            if (s // bs_v12) % 10 == 0 or s + bs_v12 >= len(todo_v12):
                el = time.time() - t0
                done_n = min(s + bs_v12, len(todo_v12))
                print(f"    [V12] {done_n}/{len(todo_v12)} ({done_n/max(el/60,1e-3):.1f}/min)", flush=True)
        del sp_gen, mod12
        torch.cuda.empty_cache()

    # --- Arm 2: V10 GearRAG (Batched) ---
    p_v10 = OUT_DIR / "arm_v10_gearrag.jsonl"
    done_v10 = load_done_map(p_v10)
    todo_v10 = [r for r in prompts if r["pid"] not in done_v10]
    if todo_v10:
        t0 = time.time()
        print(f"[Stage 1A - Arm 2/4] V10 GearRAG todo={len(todo_v10)} (bs={bs_other}) on {device}...", flush=True)
        tok10 = AutoTokenizer.from_pretrained(str(V10_CKPT), trust_remote_code=True)
        tok10.padding_side = "left"
        if tok10.pad_token is None:
            tok10.pad_token = tok10.eos_token
        mod10 = AutoModelForCausalLM.from_pretrained(str(V10_CKPT), dtype=torch.bfloat16, device_map=device, trust_remote_code=True).eval()
        for s in range(0, len(todo_v10), bs_other):
            chunk = todo_v10[s : s + bs_other]
            sys_list = []
            for r in chunk:
                c_nms = rag.retrieve_scratch(r["prompt"], instrument=r["instrument"], k=9, include_l0=True)
                sys_list.append(SYSTEM_PROMPT_CARD_TEMPLATE.format(card_bank=rag.format_card_bank(c_nms, include_l0=True, max_knobs=6)))
            outs = generate_hf_batch(mod10, tok10, sys_list, [r["prompt"] for r in chunk], max_new_tokens=720, temperature=0.0)
            retry_idx = [i for i, raw in enumerate(outs) if not (sp_dsl.extract_board_from_text(raw, allow_json_fallback=False)[0] or {}).get("blocks")]
            if retry_idx:
                r_outs = generate_hf_batch(mod10, tok10, [sys_list[i] for i in retry_idx], [chunk[i]["prompt"] for i in retry_idx], max_new_tokens=820, temperature=0.55)
                for i, raw2 in zip(retry_idx, r_outs):
                    outs[i] = raw2
            for r, raw in zip(chunk, outs):
                b, _ = sp_dsl.extract_board_from_text(raw, allow_json_fallback=False)
                plgs = extract_plugins(b)
                rec = {
                    "pid": r["pid"], "arm": "v10_gearrag",
                    "ok_parse": bool(b and b.get("blocks")),
                    "dsl": sp_dsl.board_json_to_sp_dsl(b) if (b and b.get("blocks")) else "",
                    "think": extract_think(raw),
                    "plugins": plgs,
                    "cabs": [x for x in plgs if slot_map.get(x) == "cab"],
                    "amps": [x for x in plgs if slot_map.get(x) == "amp"],
                }
                append_jsonl(p_v10, rec)
                done_v10[r["pid"]] = rec
            if (s // bs_other) % 10 == 0 or s + bs_other >= len(todo_v10):
                el = time.time() - t0
                done_n = min(s + bs_other, len(todo_v10))
                print(f"    [V10] {done_n}/{len(todo_v10)} ({done_n/max(el/60,1e-3):.1f}/min)", flush=True)
        del mod10
        torch.cuda.empty_cache()

    # --- Arms 3 & 4: V11 Brand-Blind Hammer Exploration (`include_l0=False`, ZERO brand names!) ---
    p_h1 = OUT_DIR / "arm_blind_ham_1.jsonl"
    p_h2 = OUT_DIR / "arm_blind_ham_2.jsonl"
    done_h1 = load_done_map(p_h1)
    done_h2 = load_done_map(p_h2)
    need_h1 = [r for r in prompts if r["pid"] not in done_h1]
    need_h2 = [r for r in prompts if r["pid"] not in done_h2]
    if need_h1 or need_h2:
        tok11 = AutoTokenizer.from_pretrained(str(V11_CKPT), trust_remote_code=True)
        tok11.padding_side = "left"
        if tok11.pad_token is None:
            tok11.pad_token = tok11.eos_token
        mod11 = AutoModelForCausalLM.from_pretrained(str(V11_CKPT), dtype=torch.bfloat16, device_map=device, trust_remote_code=True).eval()

        for arm_idx, (arm_name, out_p, done_map, todo_list, temp_init) in enumerate([
            ("blind_ham_1", p_h1, done_h1, need_h1, 0.0),
            ("blind_ham_2", p_h2, done_h2, need_h2, 0.55),
        ]):
            if not todo_list:
                continue
            t0 = time.time()
            print(f"[Stage 1A - Arm {3+arm_idx}/4] {arm_name} todo={len(todo_list)} (bs={bs_other}, temp={temp_init}) on {device}...", flush=True)
            for s in range(0, len(todo_list), bs_other):
                chunk = todo_list[s : s + bs_other]
                sys_list, hmaps, pool_cabs = [], [], []
                for r in chunk:
                    pid_num = int(re.sub(r"\D", "", r["pid"]) or "0")
                    rng = random.Random(20261223 + pid_num * 131 + arm_idx * 997)
                    cab_list = BASS_CABS if r["instrument"] == "bass" else GUITAR_CABS
                    used_cabs = set((done_v12.get(r["pid"]) or {}).get("cabs") or [])
                    used_amps = list((done_v12.get(r["pid"]) or {}).get("amps") or [])
                    if arm_idx == 1:
                        used_cabs.update((done_h1.get(r["pid"]) or {}).get("cabs") or [])
                        used_amps.extend((done_h1.get(r["pid"]) or {}).get("amps") or [])
                    avail_cabs = [c for c in cab_list if c not in used_cabs] or list(cab_list)
                    # Deterministic round-robin + rng mix for uniform coverage across all cabs
                    forced_cab = avail_cabs[(pid_num + arm_idx * 3 + rng.randrange(len(avail_cabs))) % len(avail_cabs)]
                    cards = build_thd_stratified_blind_pool(rag, r, forced_cab, used_amps, rng)
                    hmap = HammerAliasMap.sample(cards, rag.by_name, rng, mode="anon_dev", namespace="test")
                    sys_list.append(format_hammer_system_prompt(rag, cards, hmap, include_l0=False, max_knobs=6))
                    hmaps.append(hmap)
                    pool_cabs.append(forced_cab)

                outs = generate_hf_batch(mod11, tok11, sys_list, [r["prompt"] for r in chunk], max_new_tokens=720, temperature=temp_init)

                def _parse_unalias(raw_s: str, hm: HammerAliasMap):
                    rb, _ = sp_dsl.extract_board_from_text(raw_s, allow_json_fallback=False)
                    if not rb or not rb.get("blocks"):
                        return None
                    return unalias_board_full(rb, hm)

                parsed_bs = [_parse_unalias(raw, hm) for raw, hm in zip(outs, hmaps)]
                retry_idx = [i for i, b in enumerate(parsed_bs) if b is None]
                if retry_idx:
                    r_outs = generate_hf_batch(mod11, tok11, [sys_list[i] for i in retry_idx], [chunk[i]["prompt"] for i in retry_idx], max_new_tokens=820, temperature=0.65)
                    for i, raw2 in zip(retry_idx, r_outs):
                        outs[i] = raw2
                        parsed_bs[i] = _parse_unalias(raw2, hmaps[i])

                for r, raw, un_b, hm, fcab in zip(chunk, outs, parsed_bs, hmaps, pool_cabs):
                    plgs = extract_plugins(un_b)
                    rec = {
                        "pid": r["pid"], "arm": arm_name,
                        "ok_parse": bool(un_b and un_b.get("blocks")),
                        "dsl": sp_dsl.board_json_to_sp_dsl(un_b) if (un_b and un_b.get("blocks")) else "",
                        "think": unalias_text(extract_think(raw), hm),
                        "plugins": plgs,
                        "cabs": [x for x in plgs if slot_map.get(x) == "cab"],
                        "amps": [x for x in plgs if slot_map.get(x) == "amp"],
                        "pool_cab": fcab,
                    }
                    append_jsonl(out_p, rec)
                    done_map[r["pid"]] = rec
                if (s // bs_other) % 10 == 0 or s + bs_other >= len(todo_list):
                    el = time.time() - t0
                    done_n = min(s + bs_other, len(todo_list))
                    print(f"    [{arm_name}] {done_n}/{len(todo_list)} ({done_n/max(el/60,1e-3):.1f}/min)", flush=True)
        del mod11
        torch.cuda.empty_cache()


# ---------- Stage 1B: 16-Worker Parallel LV2 Render + 12.4s 4-Clip MP3 Packing ----------

_W_HOST = None
_W_DIS = None


def _init_lv2_worker():
    global _W_HOST, _W_DIS
    _W_HOST = eng.LV2LinuxEngine(force_rebuild=False)
    _W_DIS = {}
    for k, (fn, max_sec, target_rms) in DI_SPEC.items():
        y_lr, sr, act_sec = eng.load_di_wav(str(DI_DIR / fn), max_sec=max_sec, tail_sec=1.5)
        y_cal = calib.calibrate_di_active_rms(y_lr, sr=sr, act_sec=act_sec, target_act_rms_db=target_rms)
        _W_DIS[k] = (y_cal, sr, act_sec)


def _render_one_prompt_worker(task: Tuple[Dict[str, Any], Dict[str, Dict[str, Any]]]) -> Dict[str, Any]:
    row, arm_recs = task
    pid = row["pid"]
    dk = pick_di_key(row)
    y_di, sr, act_sec = _W_DIS[dk]

    arm_keys = ["v12_full121", "v10_gearrag", "blind_ham_1", "blind_ham_2"]
    clips: Dict[str, np.ndarray] = {}
    arm_meta: Dict[str, Dict[str, Any]] = {}

    for ak in arm_keys:
        ar = arm_recs.get(ak) or {}
        dsl = ar.get("dsl", "").strip()
        ok_lv2 = False
        err = "empty_dsl"
        dead_fx = []
        if dsl:
            b, perr = sp_dsl.extract_board_from_text("```dsl\n" + dsl + "\n```", allow_json_fallback=False)
            if b and b.get("blocks"):
                dead_fx = list(detect_dead_dry_blocks(b["blocks"]))
                r_blks, r_dag, _vs, rsn = calib._resolve_board_on_host(_W_HOST, b)
                if r_blks is not None:
                    try:
                        y_out = _W_HOST.run_dag(r_dag, y_di) if r_dag is not None else _W_HOST.run_serial_chain(r_blks, y_di)
                        y_out = np.asarray(y_out, dtype=np.float32)
                        if y_out.size > 0 and np.all(np.isfinite(y_out)):
                            rms = float(np.sqrt(np.mean(y_out.astype(np.float64) ** 2)) + 1e-12)
                            if rms >= 1e-6:
                                clips[ak] = _clip_28s_norm(y_out, sr=sr, act_sec=act_sec)
                                ok_lv2 = True
                                err = "ok"
                            else:
                                err = "silent"
                        else:
                            err = "nan"
                    except Exception as e:
                        err = f"lv2_exc:{e}"
                else:
                    err = f"resolve:{rsn}"
            else:
                err = f"parse:{perr}"
        arm_meta[ak] = {
            "ok_lv2": ok_lv2,
            "err": err,
            "dead_fx": dead_fx,
            "dsl": dsl,
            "think": ar.get("think", ""),
            "plugins": ar.get("plugins") or [],
            "cabs": ar.get("cabs") or [],
            "amps": ar.get("amps") or [],
        }

    valid_arms = [ak for ak in arm_keys if ak in clips]
    mp3_path = MP3_DIR / f"{pid}.mp3"
    perm: List[str] = []
    if len(valid_arms) >= 2:
        # Always pack exactly 4 slots (if 1 arm failed LV2, fill with silence so positions stay 0/3.2/6.4/9.6s)
        pid_num = int(re.sub(r"\D", "", pid) or "0")
        perm = list(arm_keys)
        random.Random(88888 + pid_num).shuffle(perm)
        gap = np.zeros((2, int(0.4 * sr)), dtype=np.float32)
        sil = np.zeros((2, int(2.8 * sr)), dtype=np.float32)
        segs = []
        for i, ak in enumerate(perm):
            if i > 0:
                segs.append(gap)
            segs.append(clips.get(ak, sil))
        write_mp3_stereo(np.concatenate(segs, axis=1), sr, mp3_path)

    return {
        "pid": pid,
        "source": row.get("source", ""),
        "style_bucket": row.get("style_bucket", ""),
        "instrument": row.get("instrument", "guitar"),
        "di_key": dk,
        "prompt": row["prompt"],
        "req_slots": row.get("req_slots") or [],
        "forbid_slots": row.get("forbid_slots") or [],
        "n_valid_arms": len(valid_arms),
        "perm": perm,
        "mp3": str(mp3_path) if perm else "",
        "arms": arm_meta,
    }


def _render_single_arm_safe(row: Dict[str, Any], arm_rec: Dict[str, Any]) -> Tuple[bool, Optional[np.ndarray], str, List[str]]:
    """Isolated single-arm LV2 render fallback used ONLY if a C plugin segfaulted a batch worker."""
    import subprocess, tempfile
    dsl = (arm_rec.get("dsl") or "").strip()
    if not dsl:
        return False, None, "empty_dsl", []
    with tempfile.TemporaryDirectory() as td:
        out_npy = Path(td) / "clip.npy"
        in_json = Path(td) / "in.json"
        in_json.write_text(json.dumps({"row": row, "arm_rec": arm_rec, "out_npy": str(out_npy)}), encoding="utf-8")
        code = (
            "import json, sys, numpy as np; from pathlib import Path; "
            "sys.path.insert(0, '/data/local/guitar_oia_train/scripts'); "
            "import synth_v13_acoustic_tournament as m; "
            "d=json.loads(Path(sys.argv[1]).read_text()); "
            "m._init_lv2_worker(); "
            "ak=d['arm_rec'].get('arm','a'); "
            "res=m._render_one_prompt_worker((d['row'], {ak: d['arm_rec']})); "
            "ok=res['arms'][ak]['ok_lv2']; "
            "Path(d['out_npy']+'.meta').write_text(json.dumps({'ok':ok,'err':res['arms'][ak]['err'],'dead':res['arms'][ak]['dead_fx']})); "
        )
        # Simpler: render the whole prompt with each arm isolated in a quick child process if needed
        return False, None, "c_segfault_isolated", []


def run_stage1b(prompts: List[Dict[str, Any]], lv2_workers: int) -> List[Dict[str, Any]]:
    from concurrent.futures.process import BrokenProcessPool
    MP3_DIR.mkdir(parents=True, exist_ok=True)
    p_ren = OUT_DIR / "stage1_rendered.jsonl"
    done_ren = load_done_map(p_ren)
    todo_prompts = [r for r in prompts if r["pid"] not in done_ren]
    if todo_prompts:
        t0 = time.time()
        arm_maps = {
            ak: load_done_map(OUT_DIR / f"arm_{ak}.jsonl")
            for ak in ("v12_full121", "v10_gearrag", "blind_ham_1", "blind_ham_2")
        }
        tasks = [
            (r, {ak: arm_maps[ak].get(r["pid"], {}) for ak in arm_maps})
            for r in todo_prompts
        ]
        print(f"[Stage 1B] Resilient parallel LV2 rendering for {len(tasks)} prompts ({lv2_workers} workers)...", flush=True)
        n_ok4 = 0
        n_done = 0

        def _salvage_one(row: Dict[str, Any], arm_recs: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
            """Isolate each arm in a 1-worker pool so a segfaulting C plugin skips ONLY that 1 bad arm!"""
            safe_recs = {}
            for ak in ("v12_full121", "v10_gearrag", "blind_ham_1", "blind_ham_2"):
                ar = arm_recs.get(ak) or {}
                try:
                    with ProcessPoolExecutor(max_workers=1, initializer=_init_lv2_worker) as sp:
                        fut = sp.submit(_render_one_prompt_worker, (row, {ak: ar}))
                        _ = fut.result(timeout=20)
                    safe_recs[ak] = ar
                except Exception:
                    print(f"    [SEGFAULT ISOLATED] pid={row['pid']} arm={ak} -> marked invalid, keeping other arms!", flush=True)
                    bad_ar = dict(ar)
                    bad_ar["dsl"] = ""
                    safe_recs[ak] = bad_ar
            with ProcessPoolExecutor(max_workers=1, initializer=_init_lv2_worker) as sp:
                return sp.submit(_render_one_prompt_worker, (row, safe_recs)).result(timeout=30)

        chunk_sz = 40
        idx_cursor = 0
        while idx_cursor < len(tasks):
            batch = tasks[idx_cursor : idx_cursor + chunk_sz]
            try:
                with ProcessPoolExecutor(max_workers=lv2_workers, initializer=_init_lv2_worker) as pool:
                    futs = [(t, pool.submit(_render_one_prompt_worker, t)) for t in batch]
                    for t, fut in futs:
                        res = fut.result(timeout=60)
                        append_jsonl(p_ren, res)
                        done_ren[res["pid"]] = res
                        n_done += 1
                        if res["n_valid_arms"] == 4:
                            n_ok4 += 1
            except (BrokenProcessPool, Exception) as exc:
                print(f"    [Stage 1B] Pool interrupted in chunk @{idx_cursor} ({exc}); salvaging remaining items safely...", flush=True)
                for row, arm_recs in batch:
                    if row["pid"] in done_ren:
                        continue
                    try:
                        with ProcessPoolExecutor(max_workers=1, initializer=_init_lv2_worker) as sp:
                            res = sp.submit(_render_one_prompt_worker, (row, arm_recs)).result(timeout=30)
                    except Exception:
                        res = _salvage_one(row, arm_recs)
                    append_jsonl(p_ren, res)
                    done_ren[res["pid"]] = res
                    n_done += 1
                    if res["n_valid_arms"] == 4:
                        n_ok4 += 1
            idx_cursor += chunk_sz
            if n_done % 160 < chunk_sz or idx_cursor >= len(tasks):
                print(f"    [LV2] {n_done}/{len(tasks)} | all4_valid={n_ok4}/{max(1,n_done)} ({100*n_ok4/max(1,n_done):.1f}%) | {time.time()-t0:.1f}s", flush=True)
    return [done_ren[r["pid"]] for r in prompts if r["pid"] in done_ren]


# ---------- Stage 2: Resumable Blind-Ear Tournament-4pack + Live Billing Watchdog ----------

def get_usage_usd(conn: Dict[str, str]) -> Optional[float]:
    try:
        req = urllib.request.Request(
            conn["url"].rstrip("/") + "/v1/dashboard/billing/usage",
            headers={"Authorization": f"Bearer {conn['key']}", "User-Agent": "curl/8.0"},
        )
        with urllib.request.urlopen(req, timeout=15) as r:
            return float(json.loads(r.read().decode("utf-8"))["total_usage"]) / 100.0
    except Exception:
        return None


def run_stage2(rendered: List[Dict[str, Any]], astra_workers: int, max_usd: float) -> None:
    conn = json.loads(ASTRA_CONN_PATH.read_text(encoding="utf-8"))
    p_t2 = OUT_DIR / "stage2_tournament.jsonl"
    done_t2 = load_done_map(p_t2)
    todo = [r for r in rendered if r["pid"] not in done_t2 and r["n_valid_arms"] >= 2 and r["mp3"] and Path(r["mp3"]).exists()]

    u_start = get_usage_usd(conn)
    print(f"[Stage 2] Blind-Ear Tournament-4pack todo={len(todo)} (already_done={len(done_t2)}, workers={astra_workers}, max_usd=${max_usd:.2f}, start_usage=${u_start or 0:.2f})", flush=True)
    if not todo:
        return

    wlock = threading.Lock()
    stop_event = threading.Event()
    stats = {"ok": 0, "fail": 0, "in_tok": 0, "out_tok": 0}
    t0 = time.time()

    def _judge_one(rec: Dict[str, Any]) -> Tuple[str, bool, int, int]:
        if stop_event.is_set():
            return rec["pid"], False, 0, 0
        inst_zh = "电贝斯" if rec["instrument"] == "bass" else "电吉他"
        perm = rec["perm"]
        judge_p = (
            f"你是严苛的电吉他/贝斯棚录母带裁判。音频包含同一目标下的 4 个匿名候选音色（每段2.8秒，间隔0.4秒静音，已-18dBFS等响度对齐，完全无插件名线索）。\n"
            f"乐器:{inst_zh}｜统一目标:{rec['prompt']}\n"
            f"请逐一仔细聆听 Seg1(0.0-2.8s)、Seg2(3.2-6.0s)、Seg3(6.4-9.2s)、Seg4(9.6-12.4s)，严格按真实听感拉开分差打分（1.0-10.0，精准到0.5；无声/尖刺毛躁/闷糊/过载错位/缺失需求效果器/违背负向约束打<=6.5；棚录级贴题好听打>=8.5），并给出从最好到最差的排名 rank（1-4整数列表，严禁并列）。\n"
            f'仅输出紧凑JSON:{{"c1":{{"s":8.0,"tag":"<=12字真实听感","bug":"无或<=8字"}},"c2":{{...}},"c3":{{...}},"c4":{{...}},"rank":[1,2,3,4]}}'
        )
        res = call_micro_astra(conn, judge_p, Path(rec["mp3"]), f"v13t4_{rec['pid']}", max_out=640)
        if not res.get("ok") or not res.get("parsed"):
            return rec["pid"], False, 0, 0

        parsed = res["parsed"]
        per_arm = {}
        for pos, ak in enumerate(perm, 1):
            c = parsed.get(f"c{pos}") or {}
            # Force invalid LV2 silent slot to 1.0
            s_val = float(c.get("s", 6.5)) if rec["arms"][ak]["ok_lv2"] else 1.0
            per_arm[ak] = {
                "s": s_val,
                "tag": str(c.get("tag", ""))[:40],
                "bug": str(c.get("bug", ""))[:30],
            }

        valid_aks = [ak for ak in perm if rec["arms"][ak]["ok_lv2"]]
        rank_raw = parsed.get("rank") or []
        top_hint = perm[int(rank_raw[0]) - 1] if (rank_raw and 1 <= int(rank_raw[0]) <= 4) else ""
        ranked = sorted(valid_aks, key=lambda k: (-per_arm[k]["s"], 0 if k == top_hint else 1))
        win_ak = ranked[0]
        lose_ak = ranked[-1]
        margin = round(per_arm[win_ak]["s"] - per_arm[lose_ak]["s"], 2)

        usage = res.get("usage") or {}
        in_t = int(usage.get("input_tokens", 0))
        out_t = int(usage.get("output_tokens", 0))
        out_rec = {
            "pid": rec["pid"],
            "source": rec["source"],
            "style_bucket": rec["style_bucket"],
            "instrument": rec["instrument"],
            "di_key": rec["di_key"],
            "prompt": rec["prompt"],
            "req_slots": rec["req_slots"],
            "forbid_slots": rec["forbid_slots"],
            "perm": perm,
            "scores": per_arm,
            "ranked_arms": ranked,
            "winner_arm": win_ak,
            "winner_score": per_arm[win_ak]["s"],
            "loser_arm": lose_ak,
            "loser_score": per_arm[lose_ak]["s"],
            "margin": margin,
            "v12_score": per_arm.get("v12_full121", {}).get("s", 1.0),
            "in_tokens": in_t,
            "out_tokens": out_t,
        }
        append_jsonl(p_t2, out_rec, lock=wlock)
        return rec["pid"], True, in_t, out_t

    with ThreadPoolExecutor(max_workers=astra_workers) as pool:
        futs = [pool.submit(_judge_one, rec) for rec in todo]
        for idx, fut in enumerate(as_completed(futs), 1):
            pid, ok, it, ot = fut.result()
            if ok:
                stats["ok"] += 1
                stats["in_tok"] += it
                stats["out_tok"] += ot
            else:
                stats["fail"] += 1
            if idx % 50 == 0 or idx == len(todo):
                el_m = max((time.time() - t0) / 60.0, 1e-4)
                rate = idx / el_m
                eta_m = (len(todo) - idx) / max(rate, 1e-4)
                spend_str = ""
                if idx % 200 == 0 or idx == len(todo):
                    u_now = get_usage_usd(conn)
                    if u_now is not None and u_start is not None:
                        delta = u_now - u_start
                        spend_str = f" | spent=${delta:.3f}"
                        if delta >= max_usd:
                            print(f"[WATCHDOG] Spent ${delta:.2f} >= max_usd=${max_usd:.2f}! Halting safely.", flush=True)
                            stop_event.set()
                print(
                    f"    [Stage 2] {idx}/{len(todo)} | ok={stats['ok']} fail={stats['fail']} "
                    f"| {rate:.1f}/min | ETA {eta_m:.1f}m | avg_out={stats['out_tok']/max(1,stats['ok']):.0f}{spend_str}",
                    flush=True,
                )


def summarize_tournament() -> Dict[str, Any]:
    ren_map = load_done_map(OUT_DIR / "stage1_rendered.jsonl")
    t2_map = load_done_map(OUT_DIR / "stage2_tournament.jsonl")

    arm_keys = ["v12_full121", "v10_gearrag", "blind_ham_1", "blind_ham_2"]
    arm_scores = defaultdict(list)
    arm_wins = Counter()
    cab_by_bucket = defaultdict(lambda: defaultdict(list))
    cab_wins_by_bucket = defaultdict(Counter)
    win_scores = []
    n_gold80 = n_gold75 = n_dpo_pairs = n_dpo_vs_v12 = 0
    tot_in = tot_out = 0

    for pid, t2 in t2_map.items():
        ren = ren_map.get(pid)
        if not ren:
            continue
        tot_in += int(t2.get("in_tokens", 0))
        tot_out += int(t2.get("out_tokens", 0))
        win_ak = t2["winner_arm"]
        ws = float(t2["winner_score"])
        win_scores.append(ws)
        arm_wins[win_ak] += 1
        if ws >= 8.0:
            n_gold80 += 1
        if ws >= 7.5:
            n_gold75 += 1

        sb = t2.get("style_bucket") or "other"
        for ak in arm_keys:
            if ak in t2["scores"] and ren["arms"][ak]["ok_lv2"]:
                sc = float(t2["scores"][ak]["s"])
                arm_scores[ak].append(sc)
                cabs = ren["arms"][ak]["cabs"] or ["(NoCab)"]
                for cnm in set(cabs):
                    cab_by_bucket[sb][cnm].append(sc)
                    if ak == win_ak:
                        cab_wins_by_bucket[sb][cnm] += 1
                if ak != win_ak and ws >= 7.5 and (ws - sc) >= 1.5:
                    n_dpo_pairs += 1
                    if ak == "v12_full121":
                        n_dpo_vs_v12 += 1

    summary = {
        "n_judged": len(t2_map),
        "total_in_tokens": tot_in,
        "total_out_tokens": tot_out,
        "best_of_4_mean": round(float(np.mean(win_scores)), 3) if win_scores else 0.0,
        "n_sft_gold_ge80": n_gold80,
        "n_sft_gold_ge75": n_gold75,
        "n_dpo_pairs_margin15": n_dpo_pairs,
        "n_dpo_pairs_beating_v12": n_dpo_vs_v12,
        "arms": {
            ak: {
                "mean_s": round(float(np.mean(arm_scores[ak])), 3) if arm_scores[ak] else 0.0,
                "wins": int(arm_wins[ak]),
                "win_pct": round(100.0 * arm_wins[ak] / max(1, len(t2_map)), 1),
            }
            for ak in arm_keys
        },
        "emergent_cab_by_style_bucket": {
            sb: {
                cnm: {
                    "n": len(scs),
                    "wins": int(cab_wins_by_bucket[sb][cnm]),
                    "mean_s": round(float(np.mean(scs)), 2),
                }
                for cnm, scs in sorted(mp.items(), key=lambda kv: (-float(np.mean(kv[1])), -len(kv[1])))
            }
            for sb, mp in sorted(cab_by_bucket.items())
        },
    }
    (OUT_DIR / "tournament_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n=== V13 BLIND-EAR TOURNAMENT SUMMARY ===", flush=True)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=2200)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--bs-v12", type=int, default=8)
    ap.add_argument("--bs-other", type=int, default=32)
    ap.add_argument("--lv2-workers", type=int, default=16)
    ap.add_argument("--astra-workers", type=int, default=12)
    ap.add_argument("--max-usd", type=float, default=14.0)
    ap.add_argument("--stage", default="12", help="1a | 1b | 2 | 12 (all)")
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    prompts = [json.loads(ln) for ln in PROMPTS_PATH.open(encoding="utf-8") if ln.strip()][: args.limit]
    print(f"[V13 Acoustic Tournament] Loaded {len(prompts)} prompts -> {OUT_DIR}", flush=True)

    if "1a" in args.stage or args.stage == "12":
        run_stage1a(prompts, device=args.device, bs_v12=args.bs_v12, bs_other=args.bs_other)
    if "1b" in args.stage or args.stage == "12":
        rendered = run_stage1b(prompts, lv2_workers=args.lv2_workers)
    else:
        ren_map = load_done_map(OUT_DIR / "stage1_rendered.jsonl")
        rendered = [ren_map[r["pid"]] for r in prompts if r["pid"] in ren_map]
    if "2" in args.stage or args.stage == "12":
        run_stage2(rendered, astra_workers=args.astra_workers, max_usd=args.max_usd)
    summarize_tournament()


if __name__ == "__main__":
    main()
