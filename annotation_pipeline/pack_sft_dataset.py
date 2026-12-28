"""
Packs V5 Guitar/Bass LV2 SFT dataset into Qwen3-0.6B native chat format.
Supports:
  - sp_dsl     (default, Line DSL + SP-Tree, omits unmentioned default params)
  - json       (legacy URI-free compact JSON)
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, Optional, Set

_LV2_DIR = Path(__file__).resolve().parent.parent / "lv2_env"
if _LV2_DIR.exists() and str(_LV2_DIR) not in sys.path:
    sys.path.insert(0, str(_LV2_DIR))
from sp_dsl import board_json_to_sp_dsl, format_sp_dsl_fenced, parse_sp_dsl, plugin_defaults

DATA_DIR = Path("/data/local/guitar_oia_train/dataset")
RAW_DIR = DATA_DIR / "raw_v5"
PACKED_DIR = DATA_DIR / "packed_qwen06b_sp"

SYSTEM_PROMPT_SP = """你是专业电吉他与电贝斯 LV2 音色工程师。根据乐手需求设计或迭代修改 MOD Desktop LV2 效果器信号流（支持串联与串并联分叉 SP-Tree）。
先在 <think>...</think> 内用自然简洁的第一人称音色师思路分析听感目标、信号流分工与关键旋钮权衡，随后输出严格合法的 Line DSL 代码块（```dsl ... ```，不含 LV2 URI）。

Line DSL 规范：
- 串联按信号顺序每行一个效果器：<插件规范名>(参数名=数值, ...)，未列出的参数自动取插件默认值（仅需写出改动或核心关键参数，全默认写 <插件规范名>()）。
- 需要并联分叉（如湿干并行、双箱头、贝斯分频）时使用 split 块：
  split:
    A(w=0.7): <分支A效果链>
    B(w=0.3): <分支B效果链>

常用箱头/前级与专属箱体定位参考：
- 美式清音/边缘过载箱头：GxSupersonic、GxBlueAmp、GxRedeyeChump、GxBoobTube、GxStudioPre、GxMicroAmp
- 英式动态/摇滚箱头：GxPlexi（高动态中频利落）、GxUVox720k（钟鸣颗粒）、GxHotBox、GxAmpX
- 现代高增益/金属箱头：GxEpic、GxJcm800Pre（经典高增益前级）、GxMetalAmp、GxShakaTube、GxCreamMachine、GxBottleRocket、GxVMK2（前置推子可用 CollisionDrive/dm-TubeScreamer/GxBooster/GxValveCaster）
- 电贝斯箱头/前级：GxSVT（暖厚经典）、GxVBassPreAmp（明亮现代）、GxAlembic（精品清音前级）
- 专属箱体模拟：GxUltraCab（可调参数箱体）、GxCabMesa（现代金属凹中频 4x12）、GxCabMarshall（英伦中频 4x12）、GxCabHighGain（暗黑紧致重型）、GxCabTwin（美式清音亮箱）、GxCabAC30（英伦钟鸣箱体）、GxCabBassman（复古温暖）、GxCabBass15（1x15 贝斯箱体）"""

SYSTEM_PROMPT = SYSTEM_PROMPT_SP


def get_system_prompt(fmt: str = "sp_dsl") -> str:
    return SYSTEM_PROMPT_SP


def compact_board(board_json: dict) -> dict:
    blocks = []
    for b in board_json.get("blocks", []):
        blocks.append({
            "slot": b["slot"],
            "role": b.get("role", ""),
            "plugin": b["plugin"],
            "params": b.get("params", {}),
        })
    return {"topology": board_json.get("topology", "serial"), "blocks": blocks}


def _diff_modified_symbols(json_diff: Optional[Dict[str, Any]]) -> Set[str]:
    syms: Set[str] = set()
    for pmap in ((json_diff or {}).get("param_modified_plugins") or {}).values():
        if isinstance(pmap, dict):
            syms.update(pmap.keys())
    return syms


def _verify_sp_roundtrip(board_json: dict, dsl_code: str, sample_ref: str) -> None:
    dag, reason = parse_sp_dsl(dsl_code)
    if dag is None:
        raise ValueError(f"SP-DSL round-trip parse failed on {sample_ref}: {reason}\n{dsl_code}")
    orig_blocks = board_json.get("blocks", [])
    got_blocks = dag.get("blocks", [])
    if len(orig_blocks) != len(got_blocks):
        raise ValueError(f"Block count mismatch on {sample_ref}: {len(orig_blocks)} vs {len(got_blocks)}")
    for ob, gb in zip(orig_blocks, got_blocks):
        if ob["plugin"] != gb["plugin"]:
            raise ValueError(f"Plugin mismatch on {sample_ref}: {ob['plugin']} vs {gb['plugin']}")
        df = plugin_defaults(ob["plugin"], ob.get("uri"))
        op = ob.get("params") or {}
        gp = gb.get("params") or {}
        # Every emitted param must match original; every omitted param must equal plugin default!
        for k, gv in gp.items():
            if k not in op:
                raise ValueError(f"Extra param {k} on {sample_ref} ({ob['plugin']})")
            if abs(float(op[k]) - float(gv)) > 1e-3:
                raise ValueError(f"Param value mismatch on {sample_ref} ({ob['plugin']}.{k}): {op[k]} vs {gv}")
        for k, ov in op.items():
            if k not in gp:
                if k not in df or abs(float(ov) - float(df[k])) > 1e-3:
                    raise ValueError(f"Non-default param {k}={ov} dropped on {sample_ref} ({ob['plugin']}, default={df.get(k)})")


def format_multi_turn_user_msg(
    prev_board_json: dict,
    followup: str,
    fmt: str = "sp_dsl",
    keep_symbols: Optional[Set[str]] = None,
    keep_in_text: Optional[str] = None,
) -> str:
    if fmt == "sp_dsl":
        prev_dsl = format_sp_dsl_fenced(
            board_json_to_sp_dsl(prev_board_json, omit_defaults=True, keep_symbols=keep_symbols, keep_in_text=keep_in_text)
        )
        return f"当前 LV2 音色链：\n{prev_dsl}\n\n修改需求：{followup.strip()}"
    prev_cb = compact_board(prev_board_json)
    return f"当前 LV2 音色链：\n{json.dumps(prev_cb, ensure_ascii=False)}\n\n修改需求：{followup.strip()}"


def pack_split(
    split: str,
    raw_dir: Path = RAW_DIR,
    packed_dir: Path = PACKED_DIR,
    fmt: str = "sp_dsl",
    include_alt_followups: bool = False,
):
    packed_dir.mkdir(parents=True, exist_ok=True)
    out_rows = []
    s_path = raw_dir / f"{split}_single_turn.jsonl"
    m_path = raw_dir / f"{split}_multi_turn.jsonl"
    sys_prompt = get_system_prompt(fmt)
    verified = 0

    if s_path.exists():
        for line in s_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            cot = r["target_cot"].strip()
            if fmt == "sp_dsl":
                dsl = board_json_to_sp_dsl(r["target_pedalboard_json"], omit_defaults=True, keep_in_text=cot)
                _verify_sp_roundtrip(r["target_pedalboard_json"], dsl, r["sample_id"])
                verified += 1
                target_out = format_sp_dsl_fenced(dsl)
            else:
                target_out = json.dumps(compact_board(r["target_pedalboard_json"]), ensure_ascii=False)
            assistant = f"<think>\n{cot}\n</think>\n{target_out}"
            out_rows.append({
                "id": r["sample_id"],
                "task_type": "single_turn",
                "split": split,
                "format": fmt,
                "granularity": r.get("granularity", ""),
                "edit_tier": "",
                "style_bucket": r.get("style_bucket", ""),
                "instrument_family": r.get("instrument_family", ""),
                "messages": [
                    {"role": "system", "content": sys_prompt},
                    {"role": "user", "content": r["user_prompt"].strip()},
                    {"role": "assistant", "content": assistant},
                ],
            })

    if m_path.exists():
        for line in m_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            cot = r["target_delta_cot"].strip()
            keep_syms = _diff_modified_symbols(r.get("json_diff"))
            if fmt == "sp_dsl":
                prev_dsl = board_json_to_sp_dsl(r["prev_pedalboard_json"], omit_defaults=True, keep_symbols=keep_syms, keep_in_text=cot)
                next_dsl = board_json_to_sp_dsl(r["updated_pedalboard_json"], omit_defaults=True, keep_symbols=keep_syms, keep_in_text=cot)
                _verify_sp_roundtrip(r["prev_pedalboard_json"], prev_dsl, r["pair_id"] + ":prev")
                _verify_sp_roundtrip(r["updated_pedalboard_json"], next_dsl, r["pair_id"] + ":next")
                verified += 2
                target_out = format_sp_dsl_fenced(next_dsl)
            else:
                target_out = json.dumps(compact_board(r["updated_pedalboard_json"]), ensure_ascii=False)
            assistant = f"<think>\n{cot}\n</think>\n{target_out}"

            followups = [(r["pair_id"], r["user_followup"].strip())]
            if include_alt_followups and split == "train":
                seen_fu = {r["user_followup"].strip()}
                for alt_idx, alt in enumerate(r.get("alt_followups") or [], 1):
                    s = str(alt).strip()
                    if s and len(s) >= 3 and s not in seen_fu:
                        seen_fu.add(s)
                        followups.append((f"{r['pair_id']}__alt{alt_idx}", s))

            for sample_id, fu_text in followups:
                user_msg = format_multi_turn_user_msg(
                    r["prev_pedalboard_json"], fu_text, fmt=fmt,
                    keep_symbols=keep_syms, keep_in_text=cot,
                )
                out_rows.append({
                    "id": sample_id,
                    "task_type": "multi_turn",
                    "split": split,
                    "format": fmt,
                    "granularity": "",
                    "edit_tier": r.get("edit_tier", ""),
                    "style_bucket": r.get("style_bucket", ""),
                    "instrument_family": r.get("instrument_family", ""),
                    "messages": [
                        {"role": "system", "content": sys_prompt},
                        {"role": "user", "content": user_msg},
                        {"role": "assistant", "content": assistant},
                    ],
                })

    out_path = packed_dir / f"{split}.jsonl"
    with open(out_path, "w", encoding="utf-8") as f:
        for row in out_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"Packed {split} ({fmt}): {len(out_rows)} samples ({verified} boards roundtrip-verified) -> {out_path}")
    return len(out_rows), verified


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", default=str(RAW_DIR))
    ap.add_argument("--out-dir", default=str(PACKED_DIR))
    ap.add_argument("--format", choices=["sp_dsl", "json"], default="sp_dsl")
    ap.add_argument("--include-alt-followups", action="store_true", help="Expand train multi-turn alt_followups into packed train.jsonl")
    args = ap.parse_args()
    for sp in ("train", "val", "test"):
        pack_split(
            sp,
            raw_dir=Path(args.raw_dir),
            packed_dir=Path(args.out_dir),
            fmt=args.format,
            include_alt_followups=args.include_alt_followups,
        )


if __name__ == "__main__":
    main()
