"""
Native Linux 5090 Completion & Tail-Rescue Factory for V5 Dataset.
Runs directly on Linux GPU server against local vLLM Qwen3.8-27B-FP8 (http://127.0.0.1:8008/v1)
with ZERO Windows / SSH tunnel dependency and $0 API cost!

Phases:
  1. Complete all remaining boards in astra_single.jsonl that need L1 / L2 / L4 rewrites.
  2. Automatic Tail-Rescue pass: retry any Qwen rewrites that failed strict_audit (e.g. missed 1 plugin
     on 4-6 block chains) by explicitly telling Qwen which plugin name(s) were omitted!
  3. Final zero-leakage verification & atomic export to production_v5/final_dataset/ (== raw_v5/).
"""

import argparse
import json
import os
import random
import re
import threading
import time
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional

PROD_DIR = Path("/data/local/guitar_oia_train/dataset/production_v5")
CKPT_DIR = PROD_DIR / "checkpoints"
FINAL_DIR = PROD_DIR / "final_dataset"
FINAL_DIR.mkdir(parents=True, exist_ok=True)

QWEN_URL = "http://127.0.0.1:8008/v1/chat/completions"
QWEN_MODEL = "Qwen3.8-27B-FP8"
ASTRA_MODEL = "gpt-6.3-astra"
NO_PROXY_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))

LEAK_PAT = re.compile(
    r"(ground truth|audio clip|segment \d|contrast|telemetry|BEFORE/AFTER|探针|遥测|录音片段|对比音频|声学事实|事实表|由系统|系统默认|严禁臆造|tier1_param|tier2_slot_swap|tier3_add_remove|omitted_fx_zh|L1_underspecified|L2_shuffled_colloquial|L3_detailed|L4_negative_exclusion|user_prompt|acoustic_fact_sheet|per_block_heard_facts|param_tradeoffs_zh|\[[1-4]\.|约束提取|根风格锚定|信号流架构选型|声学参数双向权衡|现状诊断与意图拆解|最小充分编辑策略|变更与补偿校准|开放维度|视为开放)",
    re.I,
)
PROBE_NUM_PAT = re.compile(r"(?<![\d.])(0\.12|0\.85)(?![\d])")
BRAND_PAT = re.compile(r"\b(Fender|Stratocaster|Strat|Gibson|Les Paul)\b|芬达|吉布森", re.I)
PICKUP_PAT = re.compile(r"(单线圈|双线圈|拾音器|琴颈|琴桥|中间拾音|humbucker|single[- ]?coil)", re.I)
PRESUP_PAT = re.compile(r"^(既然|你要|用户要|想要那种)")
META_OPEN_PAT = re.compile(r"(需求(比较|较|很|相对)?开放|留白(比较|较)?大|没(有)?限定(太细|具体)|自由度(比较)?高|开放度)")
NEGMAX_PAT = re.compile(r"(别|不要|不能)[^，。]{0,6}(拉满|满|太深|太猛|太湿|太满)")
MAXED_PAT = re.compile(r"(满深度|拉满|顶满|开满|满档|最大值|顶到头)")
NEGATED_MAXED_PAT = re.compile(r"(没|没有|没敢|不|不能|别|避免|绝不)[^，。；,;]{0,6}(满深度|拉满|顶满|开满|满档|最大值|顶到头)")
CAN_EX = {
    "混响": "rev", "延迟": "dly", "回声": "dly", "失真": "drv", "过载": "drv", "破音": "drv",
    "法兹": "fuzz", "合唱": "cho", "镶边": "fla", "移相": "pha", "相位": "pha", "颤音": "trem",
    "压缩": "comp", "哇": "wah", "八度": "oct", "移调": "pitch", "箱体": "cab", "均衡": "eq", "噪声门": "gate",
}
NEG_EX = re.compile(r"(不要|别|不加|不用|去掉|排除|免|拒绝|禁止|不需要|不想要|没有)([^，。；,;]{0,10})")
NAMEKEY_EX = {
    "rev": ("reverb", "verb", "roomy", "hall", "plate"),
    "dly": ("delay", "echo", "modulay", "scape"),
    "cho": ("chorus",), "fla": ("flanger",), "pha": ("phaser",), "trem": ("tremolo", "harmless"),
    "fuzz": ("fuzz", "muff"), "comp": ("comp",), "wah": ("wah",),
    "oct": ("octav", "harmonizer", "drop", "capo", "whammy"),
    "pitch": ("harmonizer", "drop", "capo", "whammy", "pitch"),
    "cab": ("cab",), "gate": ("gate",),
    "drv": ("drive", "overdrive", "distort", "rat", "ds1", "sd1", "shred", "tube", "muff", "fuzz", "prefreak"),
}
CAT_ZH = {
    "rev": "混响", "dly": "延迟/回声", "cho": "合唱", "fla": "镶边", "pha": "移相/相位",
    "trem": "颤音", "fuzz": "法兹", "comp": "压缩", "wah": "哇音", "oct": "八度/移调",
    "pitch": "移调", "cab": "箱体", "gate": "噪声门", "drv": "过载/失真",
}


def _exset(t: str):
    s = set()
    for m in NEG_EX.finditer(t or ""):
        seg = m.group(2)
        if "以外" in seg or "之外" in seg:
            continue
        for w, c in CAN_EX.items():
            if w in seg:
                s.add(c)
    return s


def _board_present_cats(target_json: Dict[str, Any]):
    names_l = " ".join(b["plugin"] for b in target_json.get("blocks", [])).lower()
    roles_l = " ".join(b.get("role", "") for b in target_json.get("blocks", [])).lower()
    present = {cat for cat, kws in NAMEKEY_EX.items() if any(k in names_l for k in kws)}
    if "overdrive" in roles_l or "fuzz" in roles_l: present.add("drv")
    if "reverb" in roles_l: present.add("rev")
    if "delay" in roles_l: present.add("dly")
    if "comp" in roles_l: present.add("comp")
    if "gate" in roles_l: present.add("gate")
    if "cab" in roles_l: present.add("cab")
    return present

LOCK_CKPT = threading.Lock()
LOCK_EXPORT = threading.Lock()
LOCK_STATS = threading.Lock()


def _try_parse_json(text: str) -> Optional[Dict[str, Any]]:
    if not text:
        return None
    s = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip(), flags=re.I | re.S).strip()
    try:
        obj = json.loads(s)
        return obj if isinstance(obj, dict) else None
    except Exception:
        pass
    m = re.search(r"\{.*\}", s, flags=re.S)
    if m:
        try:
            obj = json.loads(m.group(0))
            return obj if isinstance(obj, dict) else None
        except Exception:
            pass
    return None


def _plugin_aliases(name: str) -> List[str]:
    aliases = [name.strip()]
    base = name.split(" - ")[0].strip()
    if len(base) >= 3 and base not in aliases:
        aliases.append(base)
    no_paren = re.sub(r"\s*\([^)]*\)\s*$", "", base).strip()
    if len(no_paren) >= 3 and no_paren not in aliases:
        aliases.append(no_paren)
    return aliases


def _plugin_mentioned(name: str, text: str) -> bool:
    tl = (text or "").lower()
    return any(a.lower() in tl for a in _plugin_aliases(name))


def strict_audit(cot: str, target_json: Dict[str, Any], user_prompt: str, is_multiturn: bool = False, gran: str = "", alt_paraphrases: Optional[List[str]] = None) -> Dict[str, Any]:
    cot_s = (cot or "").strip()
    leaks = LEAK_PAT.findall(cot_s)
    target_num_strs = set()
    for b in target_json.get("blocks", []):
        for v in b.get("params", {}).values():
            if isinstance(v, (int, float)):
                target_num_strs.add(str(v))
                target_num_strs.add(f"{v:.2f}")
                target_num_strs.add(f"{v:.3f}".rstrip("0").rstrip("."))
    for m in PROBE_NUM_PAT.findall(cot_s):
        if m not in target_num_strs:
            leaks.append(m)
    brand_leaks = BRAND_PAT.findall((user_prompt or "") + " " + cot_s)
    generic_words = {"reverb", "delay", "chorus", "flanger", "phaser", "tremolo", "overdrive", "distortion", "fuzz", "drop", "capo", "comp", "eq"}
    prompt_plugin_leaks = []
    up_l = (user_prompt or "").lower()
    for b in target_json["blocks"]:
        for a in _plugin_aliases(b["plugin"]):
            al = a.lower()
            if len(al) >= 4 and al not in generic_words and al in up_l:
                prompt_plugin_leaks.append(b["plugin"])
                break
    min_len = 80 if is_multiturn else 100
    len_ok = len(cot_s) >= min_len
    if is_multiturn:
        mentions_any = any(_plugin_mentioned(b["plugin"], cot_s) for b in target_json.get("blocks", [])) or len(target_json.get("blocks", [])) == 0
        cov = 1.0 if (len_ok and mentions_any) else 0.0
    else:
        cov = sum(1 for b in target_json["blocks"] if _plugin_mentioned(b["plugin"], cot_s)) / max(len(target_json["blocks"]), 1)
    pickup_leaks = PICKUP_PAT.findall((user_prompt or "") + " " + cot_s)
    l1_presup = bool(gran == "L1_underspecified" and (PRESUP_PAT.search(cot_s) or META_OPEN_PAT.search(cot_s[:60])))
    l4_board_violations = []
    if gran == "L4_negative_exclusion":
        present = _board_present_cats(target_json)
        l4_board_violations = sorted(_exset(user_prompt) & present)
    maxed_contradict = False
    if NEGMAX_PAT.search(user_prompt or ""):
        for m in MAXED_PAT.finditer(cot_s):
            ctx = cot_s[max(0, m.start() - 8) : m.end()]
            if not NEGATED_MAXED_PAT.search(ctx):
                maxed_contradict = True
                break
    ok = bool(
        user_prompt and len_ok and cov >= 0.99
        and len(leaks) == 0 and len(brand_leaks) == 0 and len(prompt_plugin_leaks) == 0
        and len(pickup_leaks) == 0 and not l1_presup and len(l4_board_violations) == 0 and not maxed_contradict
    )
    return {
        "pass": ok,
        "len_ok": len_ok,
        "cot_chars": len(cot_s),
        "plugin_coverage": round(cov, 2),
        "leaks": leaks,
        "brand_leaks": brand_leaks,
        "prompt_plugin_leaks": prompt_plugin_leaks,
        "pickup_leaks": pickup_leaks,
        "l1_presup": l1_presup,
        "l4_board_violations": l4_board_violations,
        "maxed_contradict": maxed_contradict,
    }


def call_qwen(system_prompt: str, user_prompt: str, temperature: float = 0.45, max_tokens: int = 1400) -> Dict[str, Any]:
    payload = {
        "model": QWEN_MODEL,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": temperature,
        "max_tokens": max_tokens,
        "response_format": {"type": "json_object"},
        "chat_template_kwargs": {"enable_thinking": False},
    }
    for attempt in range(6):
        req = urllib.request.Request(
            QWEN_URL,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        try:
            with NO_PROXY_OPENER.open(req, timeout=240) as r:
                data = json.loads(r.read().decode("utf-8"))
            content = (data["choices"][0]["message"].get("content") or "").strip()
            parsed = _try_parse_json(content)
            if parsed is not None:
                return {"parsed": parsed, "usage": data.get("usage", {})}
            payload["temperature"] = min(0.75, payload["temperature"] + 0.08)
        except Exception:
            if attempt == 5:
                raise
            time.sleep(min(20.0, 2.0 * (attempt + 1)))
    return {"parsed": None, "usage": {}}


def load_jsonl_dict(path: Path, key_field: str) -> Dict[str, Dict[str, Any]]:
    d = {}
    if path.exists():
        for l in path.read_text(encoding="utf-8").splitlines():
            if l.strip():
                try:
                    obj = json.loads(l)
                    d[obj[key_field]] = obj
                except Exception:
                    pass
    return d


def append_jsonl(path: Path, obj: Dict[str, Any]):
    with LOCK_CKPT:
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(obj, ensure_ascii=False) + "\n")


def generate_one_granularity(anchor_rec: Dict[str, Any], gran: str, extra_reminder: str = "") -> Dict[str, Any]:
    bid = anchor_rec["board_id"]
    facts = anchor_rec.get("acoustic_fact_sheet") or {}
    facts_no_omit = {k: v for k, v in facts.items() if k != "omitted_fx_zh"}
    l3_cot = anchor_rec["l3_canonical_cot"]
    target_json = anchor_rec["target_json"]
    inst_family = str(anchor_rec.get("instrument_family", "")).lower()
    is_bass = "bass" in inst_family
    is_guitar = "guitar" in inst_family
    inst_zh = "电贝斯" if is_bass else "电吉他"
    plugin_list_str = " -> ".join(b["plugin"] for b in target_json["blocks"])

    present_cats = _board_present_cats(target_json)
    present_zh = [CAT_ZH[c] for c in sorted(present_cats) if c in CAT_ZH]
    absent_zh = [CAT_ZH[c] for c in ("rev", "dly", "cho", "fla", "pha", "trem", "fuzz", "comp", "wah", "oct") if c not in present_cats]
    pickup_hint = "（严禁出现单线圈、双线圈、拾音器、琴颈/琴桥等拾音器字眼）"

    sys_prompt = (
        "你是资深吉他/贝斯音色工程师。根据提供的听感笔记与精确 LV2 JSON，按要求写一条真实乐手口语 Prompt 和一段自然、连贯、简洁的第一人称音色设计思考过程（LLM4FM 风格，2~3小段，约 180~360 字）。\n"
        "严格铁律：\n"
        "1. 绝不使用任何编号小标题或八股标签（严禁出现 [1. ...]、[2. ...]、“约束提取”、“根风格锚定”、“信号流架构选型”、“声学参数双向权衡”、“开放维度”、“视为开放”等字眼）；\n"
        "2. 像真音色师边想边调那样自然展开：先顺口敲定整体音色路线，再按信号流顺序逐一提到目标链条里的【每一个】激活插件及其真实听感作用（绝对不能遗漏任何一块插件！），重点解释 2~4 个最关键旋钮的精确数值与双向听感取舍；\n"
        "3. 绝不篡改 JSON 中任何插件名、参数名或数值；用户输入与思考过程严禁出现任何 LV2 插件名（输入中）、乐器品牌名（Fender/Strat/Gibson/芬达/吉布森）或拾音器字眼（单线圈/双线圈/拾音器）；\n"
        "4. 绝对禁止出现“系统”、“声学事实”、“事实表”、“探针”、“遥测”、“录音片段”、“对比音频”、“Ground Truth”或任何英文字段名；\n"
        "5. 只输出合法 JSON。"
    )

    spec_map = {
        "L1_underspecified": (
            "极简模糊口语",
            facts_no_omit,
            "极简模糊口语（4~10个中文字，例如“给我来个清音吉他”“来个微过载”“给我调个贝斯音色”“来个金属失真”）。只说乐器大类与最粗风格，不提具体 EQ/空间/排除项。思考开头绝对不要以“既然要/你要/用户要”或“需求比较开放/留白较大/没限定太细”这类元话术开头！直接自然切入你想打造的音色方向、频段底色或信号流思路（每次换不同起手方式），再按信号流讲清每块插件分工与关键旋钮取舍。",
        ),
        "L2_shuffled_colloquial": (
            "乱序口语描述",
            facts_no_omit,
            f"乱序口语风格描述（12~26个字，刻意打破常规顺序，例如先说空间氛围或动态质感，再说乐器或增益大类{pickup_hint}）。思考过程自然回应用户输入里提到的特点，不要塞入用户没提过的排除要求。同时给 2 条不同语序的同粒度改写。",
        ),
        "L4_negative_exclusion": (
            "带排除与克制约束的口语",
            facts,
            f"带明确反向排除或上限约束的自然口语（18~45个字）。当前链条【实际包含】{present_zh}，严禁排除这些已有类别！只能从【未启用类别】{absent_zh} 中选 1~2 项作为排除要求 + 1 项与实际旋钮一致的克制要求（不要和思考中任何旋钮冲突，思考中也不要写‘拉满/开满/满深度’）。同时给 2 条 alt_paraphrases，且排除的效果类别集合必须与 user_prompt 完全一致！{pickup_hint}",
        ),
    }
    gran_zh, f_use, instr = spec_map[gran]

    best = None
    dynamic_rem = extra_reminder
    for retry in range(3):
        user_msg = (
            f"乐器大类：{inst_zh}\n"
            f"表达风格：{gran_zh}\n"
            f"改写要求：{instr}\n"
            f"必须全部覆盖的串联插件清单（共 {len(target_json['blocks'])} 块，推理中必须逐一提到）：{plugin_list_str}\n"
            + (f"特别纠偏提醒：{dynamic_rem}\n" if dynamic_rem else "")
            + f"\n听感笔记：\n{json.dumps(f_use, ensure_ascii=False, indent=2)}\n\n"
            f"参考技术要点（仅参考真实听感与关键参数数值）：\n{l3_cot}\n\n"
            f"目标 LV2 JSON：\n{json.dumps(target_json, ensure_ascii=False)}\n\n"
            '输出 JSON：{"user_prompt": "...", "alt_paraphrases": ["...", "..."], "canonical_cot": "自然连贯的2~3段第一人称音色设计思考（无任何编号小标题）"}'
        )
        res = call_qwen(sys_prompt, user_msg, temperature=0.42 + 0.08 * retry, max_tokens=1500)
        p = res.get("parsed") or {}
        up = str(p.get("user_prompt", "")).strip()
        cot = str(p.get("canonical_cot", "")).strip()
        raw_alts = [str(a).strip() for a in (p.get("alt_paraphrases") or []) if str(a).strip() and not PICKUP_PAT.search(str(a)) and not BRAND_PAT.search(str(a))]
        if gran == "L4_negative_exclusion":
            ex_main = _exset(up)
            raw_alts = [a for a in raw_alts if _exset(a) == ex_main and not (_exset(a) & present_cats)]
        aud = strict_audit(cot, target_json, up, is_multiturn=False, gran=gran, alt_paraphrases=raw_alts)
        cand = {
            "sample_id": f"{bid}__{gran}",
            "board_id": bid,
            "split": anchor_rec["split"],
            "style_bucket": anchor_rec["style_bucket"],
            "instrument_family": anchor_rec["instrument_family"],
            "granularity": gran,
            "generator": QWEN_MODEL,
            "user_prompt": up,
            "alt_paraphrases": raw_alts,
            "target_cot": cot,
            "target_pedalboard_json": target_json,
            "audit": aud,
            "qwen_usage": res.get("usage", {}),
        }
        best = cand
        if aud["pass"]:
            return cand
        # Targeted self-correction hint for next retry
        missed = [b["plugin"] for b in target_json["blocks"] if not _plugin_mentioned(b["plugin"], cot)]
        hints = []
        if missed:
            hints.append(f"上次遗漏了插件 {missed}，本次必须在思考中自然提到它们的作用")
        if aud["leaks"]:
            hints.append(f"上次出现了禁用词 {aud['leaks'][:3]}，本次必须彻底去掉")
        if aud["brand_leaks"]:
            hints.append("上次出现了乐器品牌名，本次严禁出现")
        if aud["prompt_plugin_leaks"]:
            hints.append(f"上次在 user_prompt 中泄露了插件名 {aud['prompt_plugin_leaks']}，严禁在用户输入中出现插件名")
        if aud.get("pickup_leaks"):
            hints.append("上次出现了拾音器字眼（单线圈/双线圈/拾音器），本次严禁出现")
        if aud.get("l1_presup"):
            hints.append("L1思考绝对不能以‘既然要/你要/用户要’开头，必须写成工程师自己主动选择的路线")
        if aud.get("l4_board_violations"):
            hints.append(f"上次错误排除了目标链条里实际存在的效果 {aud['l4_board_violations']}，只能从未启用类别 {absent_zh} 里排除")
        if aud.get("maxed_contradict"):
            hints.append("上次 Prompt 说别拉满/太满，思考里却写了拉满/开满/满深度，本次彻底避免该矛盾")
        dynamic_rem = "；".join(hints)
    return best


def export_final_splits(ckpt_a: Path, ckpt_q: Path, ckpt_m: Path) -> Dict[str, Any]:
    with LOCK_EXPORT:
        a_single = load_jsonl_dict(ckpt_a, "board_id")
        q_rew = load_jsonl_dict(ckpt_q, "sample_id")
        a_mt = load_jsonl_dict(ckpt_m, "pair_id")

        single_by_split = {"train": [], "val": [], "test": []}
        for bid, rec in a_single.items():
            if rec.get("audit", {}).get("pass"):
                single_by_split[rec["split"]].append({
                    "sample_id": f"{bid}__L3_detailed",
                    "board_id": bid,
                    "split": rec["split"],
                    "style_bucket": rec["style_bucket"],
                    "instrument_family": rec["instrument_family"],
                    "granularity": "L3_detailed",
                    "generator": ASTRA_MODEL,
                    "user_prompt": rec["l3_caption_zh"],
                    "target_cot": rec["l3_canonical_cot"],
                    "target_pedalboard_json": rec["target_json"],
                })
        passed_a_bids = {bid for bid, r in a_single.items() if r.get("audit", {}).get("pass")}
        for sid, rec in q_rew.items():
            if rec.get("audit", {}).get("pass") and rec["board_id"] in passed_a_bids:
                single_by_split[rec["split"]].append({
                    "sample_id": sid,
                    "board_id": rec["board_id"],
                    "split": rec["split"],
                    "style_bucket": rec["style_bucket"],
                    "instrument_family": rec["instrument_family"],
                    "granularity": rec["granularity"],
                    "generator": rec["generator"],
                    "user_prompt": rec["user_prompt"],
                    "alt_paraphrases": rec.get("alt_paraphrases", []),
                    "target_cot": rec["target_cot"],
                    "target_pedalboard_json": rec["target_pedalboard_json"],
                })

        mt_by_split = {"train": [], "val": [], "test": []}
        for pid, rec in a_mt.items():
            if rec.get("audit", {}).get("pass"):
                mt_by_split[rec["split"]].append({
                    "pair_id": pid,
                    "split": rec["split"],
                    "edit_tier": rec["edit_tier"],
                    "style_bucket": rec["style_bucket"],
                    "instrument_family": rec["instrument_family"],
                    "generator": ASTRA_MODEL,
                    "prev_pedalboard_json": rec["target_json_before"],
                    "user_followup": rec["user_followup_zh"],
                    "alt_followups": rec.get("alt_followups_zh", []),
                    "target_delta_cot": rec["delta_cot"],
                    "updated_pedalboard_json": rec["target_json_after"],
                    "json_diff": rec["json_diff"],
                })

        for sp in ("train", "val", "test"):
            p_s = FINAL_DIR / f"{sp}_single_turn.jsonl"
            tmp_s = FINAL_DIR / f"{sp}_single_turn.jsonl.tmp"
            with open(tmp_s, "w", encoding="utf-8") as f:
                for r in single_by_split[sp]:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
            os.replace(tmp_s, p_s)

            p_m = FINAL_DIR / f"{sp}_multi_turn.jsonl"
            tmp_m = FINAL_DIR / f"{sp}_multi_turn.jsonl.tmp"
            with open(tmp_m, "w", encoding="utf-8") as f:
                for r in mt_by_split[sp]:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
            os.replace(tmp_m, p_m)

        # Cross-split zero-leakage verification
        bids_tr = {r["board_id"] for r in single_by_split["train"]}
        bids_va = {r["board_id"] for r in single_by_split["val"]}
        bids_te = {r["board_id"] for r in single_by_split["test"]}
        overlap = len(bids_tr & bids_va) + len(bids_tr & bids_te) + len(bids_va & bids_te)

        card = {
            "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "zero_leakage_board_overlap": overlap,
            "single_turn_counts": {sp: len(single_by_split[sp]) for sp in ("train", "val", "test")},
            "multi_turn_counts": {sp: len(mt_by_split[sp]) for sp in ("train", "val", "test")},
            "total_sft_samples": sum(len(single_by_split[sp]) + len(mt_by_split[sp]) for sp in ("train", "val", "test")),
            "train_single_buckets": dict(Counter(r["style_bucket"] for r in single_by_split["train"])),
            "train_single_granularities": dict(Counter(r["granularity"] for r in single_by_split["train"])),
        }
        tmp_c = FINAL_DIR / "dataset_card.json.tmp"
        tmp_c.write_text(json.dumps(card, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp_c, FINAL_DIR / "dataset_card.json")
        return card


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()

    # Check local vLLM readiness
    with NO_PROXY_OPENER.open("http://127.0.0.1:8008/v1/models", timeout=10) as r:
        models = [m["id"] for m in json.loads(r.read().decode("utf-8")).get("data", [])]
    print(f"5090 Local Qwen READY (localhost:8008): {models}", flush=True)

    ckpt_a = CKPT_DIR / "astra_single.jsonl"
    ckpt_q = CKPT_DIR / "qwen_rewrites.jsonl"
    ckpt_m = CKPT_DIR / "astra_multiturn.jsonl"

    a_single = load_jsonl_dict(ckpt_a, "board_id")
    q_done = load_jsonl_dict(ckpt_q, "sample_id")
    grans = ("L1_underspecified", "L2_shuffled_colloquial", "L4_negative_exclusion")

    # Build unified job list: (1) missing granularities + (2) failed existing granularities for tail rescue!
    pending = []
    rescue_cnt = 0
    missing_cnt = 0
    for bid, rec in a_single.items():
        if not rec.get("audit", {}).get("pass"):
            continue
        for g in grans:
            sid = f"{bid}__{g}"
            if sid not in q_done:
                pending.append((rec, g, ""))
                missing_cnt += 1
            elif not q_done[sid].get("audit", {}).get("pass"):
                prev_cot = q_done[sid].get("target_cot", "")
                missed = [b["plugin"] for b in rec["target_json"]["blocks"] if not _plugin_mentioned(b["plugin"], prev_cot)]
                rem = f"上次遗漏了插件 {missed}，本次必须在自然思考中全部提到" if missed else ""
                pending.append((rec, g, rem))
                rescue_cnt += 1

    # Prioritize electric bass anchors first so bass granularities catch up immediately (P0 #5)
    pending.sort(key=lambda x: (0 if "bass" in str(x[0].get("instrument_family", "")).lower() else 1))
    print(f"Total Astra pass anchors={len(a_single)} | Existing Qwen={len(q_done)} | Pending missing={missing_cnt} + Tail-Rescue={rescue_cnt} => {len(pending)} calls (bass prioritized first)", flush=True)

    t0 = time.time()
    stats = {"done": 0, "pass": 0, "err": 0, "total": len(pending)}

    def _run_one(item):
        rec, gran, rem = item
        try:
            out = generate_one_granularity(rec, gran, extra_reminder=rem)
            append_jsonl(ckpt_q, out)
            with LOCK_STATS:
                stats["done"] += 1
                if out["audit"]["pass"]:
                    stats["pass"] += 1
        except Exception as e:
            with LOCK_STATS:
                stats["done"] += 1
                stats["err"] += 1
            print(f"  [QWEN ERR] {rec['board_id']}__{gran}: {e}", flush=True)

    stop_mon = threading.Event()
    def mon():
        tick = 0
        while not stop_mon.is_set():
            stop_mon.wait(30.0)
            tick += 1
            with LOCK_STATS:
                d, p, er, tot = stats["done"], stats["pass"], stats["err"], stats["total"]
            mins = (time.time() - t0) / 60.0
            rate = d / max(mins, 0.1)
            eta = (tot - d) / max(rate, 0.1)
            status = {
                "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                "phase": "running_qwen_finish_and_rescue",
                "done": d, "total": tot, "pass": p, "err": er,
                "pass_rate_pct": round(100 * p / max(d, 1), 1),
                "calls_per_min": round(rate, 1),
                "eta_min": round(eta, 1),
            }
            if tick % 4 == 0:
                status["exported_card"] = export_final_splits(ckpt_a, ckpt_q, ckpt_m)
            tmp = PROD_DIR / "progress_status_5090.json.tmp"
            tmp.write_text(json.dumps(status, ensure_ascii=False, indent=2), encoding="utf-8")
            os.replace(tmp, PROD_DIR / "progress_status_5090.json")
            print(f"[5090 FINISH {mins:5.1f}m] {d}/{tot} (pass={p} [{100*p/max(d,1):.1f}%], err={er}) | {rate:.1f} calls/min | ETA={eta:.1f}m", flush=True)

    mon_th = threading.Thread(target=mon, daemon=True)
    mon_th.start()

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(_run_one, pending))

    stop_mon.set()
    card = export_final_splits(ckpt_a, ckpt_q, ckpt_m)
    final_status = {
        "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "phase": "COMPLETED",
        "done": stats["done"], "total": stats["total"], "pass": stats["pass"], "err": stats["err"],
        "exported_card": card,
    }
    (PROD_DIR / "progress_status_5090.json").write_text(json.dumps(final_status, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n================ 5090 V5 DATASET 100% COMPLETE ================")
    print(json.dumps(card, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
