"""Build Stage-1 card-reading SFT samples (anonymised devices + measured-fact CoT + distractor cards).

  python build_stage1.py --split train --n 60 --virtual-frac 0.35 --distractors 3 --qwen --workers 8 --out out/stage1/demo_train.jsonl
  python build_stage1.py --split zs_val --n 40 --out out/stage1/demo_zs_val.jsonl          # zero-shot eval prompts (held-out devices)

Each output row: {"messages": [...], "meta": {...}}; meta carries alias -> device mapping for decoding/eval.
"""
import argparse
import json
import random
import string
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List

from common import OUT, RAW_V5, Device, engine, load_jsonl, dump_jsonl
from card_text import render_card
from psycho_card import build_psycho_profile, render_line_dsl_card
from cot_skeleton import build_facts, paraphrase, template_cot, check_cot
from virtual_devices import VirtualDevice, rename

SYSTEM = (
    "你是电吉他/电贝斯音色工程师。用户会给出若干可用设备及其 Line DSL 声学响应卡（参数默认值、范围与心理声学行为）。"
    "设备名和参数名可能是陌生代号，请只依据卡片判断每台设备和每个旋钮的作用，不要依赖名字。\n"
    "先在<think>...</think>里用自然第一人称说明：需求对应哪些声学目标、选哪些设备、按什么顺序串接（或使用 split 并联分叉）、关键旋钮为什么放在这个位置。"
    "随后输出 ```dsl 代码块：串联每行一个 <设备名>(参数名=数值, ...)，未改动参数可省略（全默认写 <设备名>()）；"
    "并联分叉用 split: / A(w=0.7): ... / B(w=0.3): ...。旋钮数值必须落在卡片范围内，不需要的设备不要用。"
)


def alias_gen(rng: random.Random, used: set) -> str:
    while True:
        a = "DEV-" + "".join(rng.choice(string.ascii_uppercase) for _ in range(2)) + str(rng.randint(10, 99))
        if a not in used:
            used.add(a)
            return a


def load_cards():
    real = {c["device_id"]: c for c in load_jsonl(OUT / "cards" / "cards.jsonl")}
    real_psy = {}
    for rp in (OUT / "cards" / "raw").glob("*.json"):
        raw = json.loads(rp.read_text(encoding="utf-8"))
        if raw["device_id"] in real:
            real_psy[raw["device_id"]] = build_psycho_profile(raw, real[raw["device_id"]])
    virt, virt_psy = {}, {}
    vp = OUT / "cards_virtual" / "cards.jsonl"
    if vp.exists():
        vc_map = {c["device_id"]: c for c in load_jsonl(vp)}
        for c in vc_map.values():
            if c["spec"]["spec"].get("representable"):
                virt.setdefault(c["spec"]["spec"]["base_uri"], []).append(c)
        for rp in (OUT / "cards_virtual" / "raw").glob("*.json"):
            raw = json.loads(rp.read_text(encoding="utf-8"))
            if raw["device_id"] in vc_map:
                virt_psy[raw["device_id"]] = build_psycho_profile(raw, vc_map[raw["device_id"]])
    return real, virt, real_psy, virt_psy


def _render_one_card(card, psy_map, alias, param_alias, style: str):
    if style == "psycho" and card["device_id"] in psy_map:
        return render_line_dsl_card(psy_map[card["device_id"]], alias=alias, param_alias=param_alias, include_analog=False)
    return render_card(card, alias=alias, param_alias=param_alias, include_analog=False)


def make_sample(rec, real, virt, real_psy, virt_psy, held, rng, args, lock_q=None):
    blocks = rec["target_pedalboard_json"].get("blocks") or []
    if not blocks:
        return None
    inst = "bass" if "bass" in rec["instrument_family"] else "guitar"
    used: set = set()
    chain, dsl_blocks, meta_dev = [], [], {}
    did_virtual = False
    for b in blocks:
        uri = engine().resolve(b.get("uri") or b["plugin"])["uri"]
        card = real.get(uri)
        if card is None:
            return None
        alias = alias_gen(rng, used)
        dev, vparams, palias = None, None, {}
        cand = virt.get(uri, [])
        if cand and not did_virtual and rng.random() < args.virtual_frac:
            vc = rng.choice(cand)
            vd = VirtualDevice(vc["spec"]["spec"])
            vals, ok = vd.defaults(), True
            for vpd in vd.spec["params"]:
                bsym = vpd["base"] if vpd["kind"] in ("map", "passthrough") else None
                if bsym is None:
                    ok = False; break
                bval = float(b.get("params", {}).get(bsym, vd.base_params[bsym]["default"]))
                v = vd.from_base_value(vpd["symbol"], bval)
                if v is None:
                    ok = False; break
                vals[vpd["symbol"]] = round(v, 4)
            if ok:
                dev, vparams, card, did_virtual = vd, vals, vc, True
                vdef = vd.defaults()
                params_out = {k: round(v, 3) for k, v in vals.items() if abs(v - vdef.get(k, v)) > 1e-4}
                meta_dev[alias] = {"type": "virtual", "vid": vd.device_id, "base_uri": uri}
        if dev is None:
            dev = Device(uri)
            vparams = dev.defaults()
            vparams.update({k: float(v) for k, v in (b.get("params") or {}).items() if k in vparams})
            u2: set = set()
            palias = {p["symbol"]: rename(p["symbol"], rng, opaque_p=args.opaque_p, used=u2) for p in dev.params}
            ddef = dev.defaults()
            params_out = {palias[k]: v for k, v in (b.get("params") or {}).items() if k in palias and abs(float(v) - ddef.get(k, float(v))) > 1e-4}
            meta_dev[alias] = {"type": "real", "uri": uri, "param_alias": palias}
        chain.append({"device": dev, "vparams": vparams, "alias": alias, "palias": palias, "card": card})
        dsl_blocks.append({"plugin": alias, "role": b.get("role", ""), "params": params_out})
    facts, summary = build_facts(chain, inst)
    aliases = [c["alias"] for c in chain]
    pnames = sorted({c["palias"].get(k["symbol"], k["symbol"]) for c in chain for k in c["card"]["knobs"]})
    cot, src, chk = None, "template", None
    if args.qwen:
        for temp in (0.6, 0.4):
            cand_cot = paraphrase(rec["user_prompt"], facts, temperature=temp)
            if cand_cot:
                chk = check_cot(cand_cot, facts, aliases, pnames, rec["user_prompt"])
                if chk["pass"]:
                    cot, src = cand_cot, "qwen_paraphrase"
                    break
    if cot is None:
        cot = template_cot(rec["user_prompt"], facts)
        chk2 = check_cot(cot, facts, aliases, pnames, rec["user_prompt"])
        chk = {"pass": chk2["pass"], "errors": chk2["errors"], "paraphrase_errors": (chk or {}).get("errors")}
    # distractor cards
    pool = [u for u in real if u not in {engine().resolve(b.get("uri") or b["plugin"])["uri"] for b in blocks} and (args.split.startswith("zs") or u not in held)]
    distract = []
    for u in rng.sample(pool, min(args.distractors, len(pool))):
        a = alias_gen(rng, used)
        dv = Device(u)
        u2: set = set()
        pa = {p["symbol"]: rename(p["symbol"], rng, opaque_p=args.opaque_p, used=u2) for p in dv.params}
        distract.append((a, real[u], pa))
        meta_dev[a] = {"type": "real", "uri": u, "param_alias": pa, "distractor": True}
    psy_all = {**real_psy, **virt_psy}
    card_txt = [_render_one_card(c["card"], psy_all, c["alias"], c["palias"], args.style) for c in chain]
    card_txt += [_render_one_card(c, psy_all, a, pa, args.style) for a, c, pa in distract]
    rng.shuffle(card_txt)
    import sys
    sys.path.insert(0, "/data/local/guitar_oia_train/lv2_env")
    from sp_dsl import board_json_to_sp_dsl
    dsl = board_json_to_sp_dsl({"topology": "serial", "blocks": dsl_blocks}, omit_defaults=False)
    user = "可用设备（Line DSL 声学响应卡）：\n```dsl\n" + "\n\n".join(card_txt) + f"\n```\n\n需求：{rec['user_prompt']}"
    return {"messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user},
                         {"role": "assistant", "content": f"<think>\n{cot}\n</think>\n```dsl\n{dsl}\n```"}],
            "meta": {"sample_id": rec["sample_id"], "split": args.split, "style": args.style, "format": "sp_dsl",
                     "granularity": rec["granularity"], "devices": meta_dev,
                     "virtual": did_virtual, "cot_source": src, "check": chk, "facts": facts, "final_measured": summary,
                     "user_chars": len(user)}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="train")
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--style", choices=["psycho", "raw"], default="psycho")
    ap.add_argument("--virtual-frac", type=float, default=0.35)
    ap.add_argument("--distractors", type=int, default=2)
    ap.add_argument("--opaque-p", type=float, default=0.2)
    ap.add_argument("--qwen", action="store_true")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=str(OUT / "stage1" / "demo_train.jsonl"))
    args = ap.parse_args()
    real, virt, real_psy, virt_psy = load_cards()
    split = json.load(open(OUT / "splits" / "device_split.json"))
    held = set(split["heldout_uris"])
    assign = json.load(open(OUT / "splits" / "sample_assignment.json"))
    src_split = args.split.replace("zs_", "")
    recs = [r for r in load_jsonl(RAW_V5 / f"{src_split}_single_turn.jsonl") if assign.get(r["sample_id"]) == args.split]
    rng0 = random.Random(args.seed)
    recs = rng0.sample(recs, min(args.n, len(recs)))
    out, lock = [], threading.Lock()

    def one(i_rec):
        i, rec = i_rec
        try:
            s = make_sample(rec, real, virt, real_psy, virt_psy, held, random.Random(args.seed * 100003 + i), args)
        except Exception as e:
            s = {"error": f"{type(e).__name__}: {e}", "sample_id": rec["sample_id"]}
        with lock:
            out.append(s)

    with ThreadPoolExecutor(args.workers) as ex:
        list(ex.map(one, enumerate(recs)))
    good = [s for s in out if s and "messages" in s]
    dump_jsonl(good, Path(args.out))
    from collections import Counter
    rep = {"n_in": len(recs), "n_out": len(good), "errors": [s for s in out if s and "error" in s][:5],
           "cot_source": Counter(s["meta"]["cot_source"] for s in good), "virtual": sum(s["meta"]["virtual"] for s in good),
           "check_pass": sum(bool(s["meta"]["check"]["pass"]) for s in good),
           "paraphrase_fail_reasons": Counter(e.split(":")[0] for s in good for e in (s["meta"]["check"].get("paraphrase_errors") or [])),
           "user_chars_mean": round(sum(s["meta"]["user_chars"] for s in good) / max(len(good), 1))}
    Path(args.out).with_suffix(".report.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print(json.dumps(rep, ensure_ascii=False, indent=1, default=str))


if __name__ == "__main__":
    main()
