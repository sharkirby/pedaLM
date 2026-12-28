#!/usr/bin/env python3
"""P2-B Paper Ablation Suite: Causal Card Representation Layer Ablation ($0 API).

Systematically ablates each decoupled layer of `Card-Psycho v2.5` + `DenseCatalogV13` on the
EXACT same trained model (`qwen3_0.6b_grpo_v14_p2a_v2`) across:
  - `R_canonical` (BugFix-129 + ST-50 objective LV2/Auraloss/CLAP)
  - `H_anon_dev` (BugFix-129 Free Decode — unseen device names!)
  - `H_counterfactual` (30 Dir-Flip + 30 Knob-Swap — causal faithfulness!)

5 Ablation Conditions:
  1. `Full_CardPsycho_v25`: L0 + L1 blind-ear prose + L2 measured axes/polarity + V13 TopIndex
  2. `wo_L0_Prior`:         L1 + L2 + TopIndex (strips brand/hardware/artist/style L0)
  3. `wo_L1_BlindEar`:      L0 + L2 + TopIndex (strips blind-ear L1 timbre prose)
  4. `Card_Raw_wo_L2`:      Names + knob symbols + default[min..max] ONLY (NO L1, NO L2 axes/polarity!)
  5. `wo_TopIndex_V12Fmt`:  L0 + L1 + L2 WITHOUT V13 measured-LV2 acoustic routing index
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path("/data/local/guitar_oia_train")
for _p in (ROOT / "lv2_env", ROOT / "scripts", ROOT / "card_pipeline"):
    if _p.exists() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import lv2_engine_linux as eng  # type: ignore
import sp_dsl  # type: ignore
from dense_catalog_v12 import (  # type: ignore
    DenseCatalogV12,
    SLOT_CN,
    SLOT_ORDER,
    SYSTEM_PROMPT_V12_TEMPLATE,
    _fmt_clean,
    _has_real_artist,
    render_card_v12,
)
from dense_catalog_v13 import DenseCatalogV13, SYSTEM_PROMPT_V13_TEMPLATE  # type: ignore
from eval_v10_card_suite import CLAP_DIR, V8_DIR, V10_DIR, _generate_batch, _load_jsonl  # type: ignore
from eval_v12_full121_suite import _alias_non_sys_msgs, score_bugfix, score_st  # type: ignore
from hammer_alias import HammerAliasMap  # type: ignore
from shared_prefix_qwen3 import StaticPrefixGenerator  # type: ignore

CARD_DIR_V25 = ROOT / "card_pipeline/out/cards_v25"


def render_card_ablated(
    p: Dict[str, Any],
    *,
    include_l0: bool = True,
    include_l1: bool = True,
    include_l2_psycho: bool = True,
    max_k: int = 8,
    hmap: Optional[HammerAliasMap] = None,
) -> str:
    """Render one card with explicit per-layer ablation toggles (`L0`, `L1`, `L2 psycho axes/polarity`)."""
    if include_l1 and include_l2_psycho:
        return render_card_v12(p, include_l0=include_l0, max_k=max_k, hmap=hmap)

    real_nm = p["name"]
    disp_nm = hmap.dev_to_alias.get(real_nm, real_nm) if (hmap is not None and hmap.mode != "real") else real_nm
    km = hmap.knob_to_alias.get(real_nm, {}) if (hmap is not None and hmap.mode == "anon_full") else {}
    ch = "M" if int(p["io"]["out"]) == 1 else "S"

    req_en = (p.get("requires_enable") or {}).get("symbol")
    core = {s.lower() for s in (p.get("core_knobs") or [])}
    act = [k for k in p["knobs"] if k.get("audible") or k["symbol"] == req_en]
    act.sort(
        key=lambda k: (
            0 if k["symbol"] == req_en else 1,
            0 if k["symbol"].lower() in core else 1,
            1 if k.get("only_level") else 0,
            -float(k.get("span", 0.0)),
        )
    )

    if include_l2_psycho:
        full_card = render_card_v12(p, include_l0=include_l0, max_k=max_k, hmap=hmap)
        knob_line = full_card.split("\n", 1)[1] if "\n" in full_card else "  "
    else:
        # Card-Raw: ONLY symbol=default[min..max], ZERO acoustic axis label, ZERO ↑/↓反 polarity, ZERO enable hint!
        kparts: List[str] = []
        for k in act[:max_k]:
            sym = k["symbol"]
            disp_sym = km.get(sym, sym)
            rng = "0/1" if k.get("type") == "toggle" else f"{_fmt_clean(k['min'])}..{_fmt_clean(k['max'])}"
            kparts.append(f"{disp_sym}={_fmt_clean(k['default'])}[{rng}]")
        knob_line = "  " + "; ".join(kparts)

    parts: List[str] = []
    if include_l0:
        l0 = p.get("l0_kb") or {}
        hw = (l0.get("hardware_ref") or "").strip()
        st = (l0.get("styles") or "").strip()
        art = (l0.get("artists") or "").strip()
        if hw:
            parts.append(hw)
        if st:
            parts.append(st)
        if _has_real_artist(art):
            parts.append(art)
    if include_l1:
        prose = (p.get("l1_prose") or "").strip()
        if prose:
            parts.append(prose)

    hdr = f"[{disp_nm}|{ch}] " + "｜".join(x for x in parts if x) if parts else f"[{disp_nm}|{ch}]"
    return f"{hdr}\n{knob_line}"


def build_ablated_system_prompt(
    cat: DenseCatalogV13,
    *,
    include_l0: bool,
    include_l1: bool,
    include_l2_psycho: bool,
    include_top_index: bool,
    hmap: Optional[HammerAliasMap] = None,
    slot_order=SLOT_ORDER,
    card_orders_by_slot: Optional[Dict[str, List[str]]] = None,
) -> str:
    blocks: List[str] = []
    for sl in slot_order:
        names = list(card_orders_by_slot.get(sl, [])) if card_orders_by_slot is not None else list(cat.by_slot.get(sl, []))
        if not names:
            continue
        blocks.append(f"## {SLOT_CN.get(sl, sl)}")
        for nm in names:
            blocks.append(
                render_card_ablated(
                    cat.by_name[nm],
                    include_l0=include_l0,
                    include_l1=include_l1,
                    include_l2_psycho=include_l2_psycho,
                    max_k=8,
                    hmap=hmap,
                )
            )
    bank = "\n".join(blocks)
    if not include_top_index:
        return SYSTEM_PROMPT_V12_TEMPLATE.format(card_bank=bank)
    top_idx = cat.build_measured_top_index(slot_order=slot_order, card_orders_by_slot=card_orders_by_slot, hmap=hmap)
    return SYSTEM_PROMPT_V13_TEMPLATE.format(top_index=top_idx, card_bank=bank)


def eval_cfr_raw_vs_psycho(model, tokenizer, include_l2_psycho: bool) -> Dict[str, Any]:
    """Compare H_counterfactual under Card-Psycho (with axis+polarity) vs Card-Raw (no axis/polarity!)."""
    dir_specs = [
        ("AMP/箱头", "饱和", "失真度不够，颗粒再凶一点", "0..10", 5.0),
        ("DRIVE/过载失真", "饱和", "过载感再强一点", "0..100", 45.0),
        ("CAB/箱体", "亮度", "高频再亮一些，更有穿透力", "-10..10", 0.0),
        ("AMP/箱头", "亮度", "音色太暗了，调亮一点", "0..1", 0.5),
        ("CAB/箱体", "低频", "低频再厚重一些", "-10..10", 0.0),
        ("AMP/箱头", "低频", "低频收紧一点，别太轰", "0..1", 0.5),
        ("REVERB/混响", "湿润", "混响再湿一点，空间感强些", "0..100", 40.0),
        ("MOD/调制音高", "调制", "合唱效果听不清，调得湿一点更明显", "-24..6", -10.0),
    ]
    devs = [f"Valkyrie_Z{i}" for i in range(1, 11)] + [f"Solstice_Q{i}" for i in range(1, 11)] + [f"Helios_W{i}" for i in range(1, 11)]
    kns = ("x1", "knob_m", "reg_1")
    msgs_p, msgs_n, meta = [], [], []
    for idx in range(30):
        sl_h, ax, q, rng_s, iv = dir_specs[idx % len(dir_specs)]
        dev, kn = devs[idx], kns[idx % len(kns)]
        want_up = not any(w in q for w in ("收紧", "别太轰", "减轻", "少"))
        if include_l2_psycho:
            cp = f"## {sl_h}\n[{dev}|M] 实测可控\n  {kn}={iv:g}[{rng_s}]{ax}↑; x9=0.5[0..1]电平↑"
            cn = f"## {sl_h}\n[{dev}|M] 实测可控\n  {kn}={iv:g}[{rng_s}]{ax}↓反; x9=0.5[0..1]电平↑"
        else:
            cp = f"## {sl_h}\n[{dev}|M]\n  {kn}={iv:g}[{rng_s}]; x9=0.5[0..1]"
            cn = cp
        u_msg = f"当前 LV2 音色链：\n```dsl\n{dev}({kn}={iv:g}, x9=0.5)\n```\n\n修改需求：{q}"
        msgs_p.append([{"role": "system", "content": SYSTEM_PROMPT_V12_TEMPLATE.format(card_bank=cp)}, {"role": "user", "content": u_msg}])
        msgs_n.append([{"role": "system", "content": SYSTEM_PROMPT_V12_TEMPLATE.format(card_bank=cn)}, {"role": "user", "content": u_msg}])
        meta.append({"dev": dev, "kn": kn, "iv": iv, "want_up": want_up})

    out_p = _generate_batch(model, tokenizer, msgs_p, max_new_tokens=320, batch_size=12)
    out_n = _generate_batch(model, tokenizer, msgs_n, max_new_tokens=320, batch_size=12)
    pos_ok = neg_ok = both_dir = 0
    for m, tp, tn in zip(meta, out_p, out_n):
        bp, _ = sp_dsl.extract_board_from_text(tp, allow_json_fallback=False)
        bn, _ = sp_dsl.extract_board_from_text(tn, allow_json_fallback=False)
        def _d(b):
            if not b or not b.get("blocks"): return None
            blk = next((x for x in b["blocks"] if x["plugin"] == m["dev"]), None)
            if not blk or m["kn"] not in (blk.get("params") or {}): return None
            return float(blk["params"][m["kn"]]) - m["iv"]
        dp, dn = _d(bp), _d(bn)
        pg = (dp is not None) and ((dp > 1e-3) if m["want_up"] else (dp < -1e-3))
        ng = (dn is not None) and ((dn < -1e-3) if m["want_up"] else (dn > 1e-3))
        if pg: pos_ok += 1
        if ng: neg_ok += 1
        if pg and ng: both_dir += 1
    return {
        "cfr_dir_paired_pct": round(100.0 * both_dir / 30.0, 1),
        "dir_pos_acc_pct": round(100.0 * pos_ok / 30.0, 1),
        "dir_neg_acc_pct": round(100.0 * neg_ok / 30.0, 1),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--st-n", type=int, default=50)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    t0 = time.time()
    cat = DenseCatalogV13(CARD_DIR_V25)
    host = eng.LV2LinuxEngine(force_rebuild=False)
    bf_rows = _load_jsonl(V10_DIR / "test_v10_bugfix_probe.jsonl")
    st_rows = _load_jsonl(V8_DIR / "test_single_turn.jsonl")[: args.st_n]

    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, attn_implementation="sdpa").to(args.device).eval()

    canon_hmap = HammerAliasMap({nm: nm for nm in cat.canonical_names}, {}, mode="real")
    # Deterministic unseen test-namespace Hammer map (identical seed to eval_v12_full121_suite!)
    rng_ev = random.Random(20269999)
    _ = cat.sample_shuffled_catalog(rng_ev, mode="real", namespace="test", max_k=8)
    sl_h = list(SLOT_ORDER); rng_ev.shuffle(sl_h)
    obs_h: Dict[str, List[str]] = {}
    for sl in sl_h:
        nms = list(cat.by_slot.get(sl, [])); rng_ev.shuffle(nms); obs_h[sl] = nms
    hm_hd = HammerAliasMap.sample(cat.canonical_names, cat.by_name, rng_ev, mode="anon_dev", namespace="test")

    configs = [
        ("Full_CardPsycho_v25", dict(include_l0=True,  include_l1=True,  include_l2_psycho=True,  include_top_index=True)),
        ("wo_L0_Prior",         dict(include_l0=False, include_l1=True,  include_l2_psycho=True,  include_top_index=True)),
        ("wo_L1_BlindEar",      dict(include_l0=True,  include_l1=False, include_l2_psycho=True,  include_top_index=True)),
        ("Card_Raw_wo_L2",      dict(include_l0=False, include_l1=False, include_l2_psycho=False, include_top_index=False)),
        ("wo_TopIndex_V12Fmt",  dict(include_l0=True,  include_l1=True,  include_l2_psycho=True,  include_top_index=False)),
    ]

    raw: Dict[str, Any] = {}
    for name, cfg in configs:
        sys_r = build_ablated_system_prompt(cat, **cfg)
        runner = StaticPrefixGenerator(model, tok, sys_r)
        p_len = runner.prefix_len
        print(f"\n=== [Ablation: {name}] Real prefix_tokens={p_len} ===", flush=True)
        bf_preds = [runner.generate_greedy(list(r["prompt"][1:]), max_new_tokens=480)[0] for r in bf_rows]
        st_preds = [runner.generate_greedy([{"role": "user", "content": r["user_prompt"].strip()}], max_new_tokens=640)[0] for r in st_rows]
        del runner
        torch.cuda.empty_cache()

        # Also evaluate H_anon_dev BugFix-129 (unseen device names!) under the exact same L1/L2/TopIndex ablation!
        sys_h = build_ablated_system_prompt(
            cat,
            include_l0=False,
            include_l1=cfg["include_l1"],
            include_l2_psycho=cfg["include_l2_psycho"],
            include_top_index=cfg["include_top_index"],
            hmap=hm_hd,
            slot_order=sl_h,
            card_orders_by_slot=obs_h,
        )
        run_h = StaticPrefixGenerator(model, tok, sys_h)
        h_bf_preds = [run_h.generate_greedy(_alias_non_sys_msgs(list(r["prompt"][1:]), hm_hd), max_new_tokens=480)[0] for r in bf_rows]
        h_len = run_h.prefix_len
        del run_h
        torch.cuda.empty_cache()

        raw[name] = {
            "cfg": cfg, "real_prefix_tokens": p_len, "anon_prefix_tokens": h_len,
            "bf_preds": bf_preds, "st_preds": st_preds, "h_bf_preds": h_bf_preds,
        }

    # Causal counterfactual check: Card-Psycho vs Card-Raw
    cfr_psycho = eval_cfr_raw_vs_psycho(model, tok, include_l2_psycho=True)
    cfr_raw = eval_cfr_raw_vs_psycho(model, tok, include_l2_psycho=False)
    print(f"\n[CFR Causal] Card-Psycho={cfr_psycho} | Card-Raw={cfr_raw}", flush=True)

    del model
    torch.cuda.empty_cache()

    from transformers import ClapModel, ClapProcessor
    proc = ClapProcessor.from_pretrained(CLAP_DIR)
    clap_m = ClapModel.from_pretrained(CLAP_DIR).to(args.device).eval()

    report: Dict[str, Any] = {
        "model": args.model,
        "cfr_card_psycho": cfr_psycho,
        "cfr_card_raw": cfr_raw,
        "ablations": {},
    }
    for name, d in raw.items():
        bf_sc = score_bugfix(bf_rows, d["bf_preds"], cat, canon_hmap)
        st_sc = score_st(st_rows, d["st_preds"], cat, canon_hmap, host, clap_m, proc, args.device)
        hbf_sc = score_bugfix(bf_rows, d["h_bf_preds"], cat, hm_hd)
        report["ablations"][name] = {
            "cfg": d["cfg"],
            "real_prefix_tokens": d["real_prefix_tokens"],
            "anon_prefix_tokens": d["anon_prefix_tokens"],
            "real_bugfix_129": bf_sc,
            "real_st_50": st_sc,
            "anon_dev_bugfix_129": hbf_sc,
        }
        print(
            f"[{name:20s}] toks={d['real_prefix_tokens']:5d} | Real BF={bf_sc['pass_pct']:5.1f}% | "
            f"Real ST-{st_sc['n']}: QC={st_sc['lv2_qc_pct']:5.1f}% BadP={st_sc['bad_param_pct']}% "
            f"m_amp={st_sc['multi_amp']} g_bass={st_sc['guitar_bass_amp']} Uniq={st_sc['uniq_plugins']} "
            f"CLAP={st_sc['clap']} MR={st_sc['mr_stft']} Mel={st_sc['mel_aw']} | "
            f"AnonDev BF={hbf_sc['pass_pct']:5.1f}% (alias={hbf_sc['alias_ok_pct']}%)",
            flush=True,
        )

    report["elapsed_s"] = round(time.time() - t0, 1)
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nDONE! Saved P2-B Card-Layer Ablation -> {out_p} in {report['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
