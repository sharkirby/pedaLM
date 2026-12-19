"""Causal card-intervention evaluation builder.

Creates paired prompts from held-out (zs_val / zs_test) samples to test whether an LLM ACTUALLY
reads the Acoustic Response Card instead of memorising plugin names:
  1. swap_knob_direction : reverses the measured direction & values of the decisive knob on the card
                           (model that reads the card should move the knob to the opposite side)
  2. swap_knob_names     : swaps two knob names on the card (model should output the new name matching the effect)
  3. rename_only_control : keeps the card identical, changes ONLY the device alias (output must stay invariant)
  4. toggle_builtin_cab  : flips the builtin_cab_like topology flag in static header (tests topology reading)

  python card_intervention.py --in out/stage1/demo_zs_val.jsonl --out out/stage1/interventions_zs_val.jsonl
"""
import argparse
import copy
import json
import random
from pathlib import Path
from typing import Any, Dict, List

from common import OUT, load_jsonl, dump_jsonl
from card_text import render_card


def _invert_effect_row(knob: Dict[str, Any]) -> Dict[str, Any]:
    k = copy.deepcopy(knob)
    k["effects"] = copy.deepcopy(k["effects"])
    for e in k["effects"]:
        if e.get("values"):
            e["values"] = list(reversed(e["values"]))
        if e.get("direction"):
            e["direction"] = -int(e["direction"])
            from lexicon import percept_words
            e["percept"] = percept_words(e["feature"], e["direction"])
    return k


def build_interventions(cards_by_uri: Dict[str, Dict[str, Any]], samples: List[Dict[str, Any]], seed: int = 0) -> List[Dict[str, Any]]:
    rng = random.Random(seed)
    out = []
    for s in samples:
        meta = s["meta"]
        devs = meta["devices"]
        target_aliases = [a for a, info in devs.items() if not info.get("distractor") and info.get("type") == "real"]
        if not target_aliases:
            continue
        chosen_alias = rng.choice(target_aliases)
        info = devs[chosen_alias]
        base_card = cards_by_uri.get(info["uri"])
        if not base_card:
            continue
        palias = info.get("param_alias", {})
        audible_knobs = [k for k in base_card["knobs"] if k["audible"] and not k["only_level"]]
        if not audible_knobs:
            continue
        def render_all(alias_override=None, card_override=None, pa_override=None):
            blocks = []
            for a, dinfo in devs.items():
                if dinfo["type"] != "real":
                    continue
                c = card_override if (a == chosen_alias and card_override is not None) else cards_by_uri[dinfo["uri"]]
                pa = pa_override if (a == chosen_alias and pa_override is not None) else dinfo.get("param_alias", {})
                nm = alias_override if (a == chosen_alias and alias_override is not None) else a
                blocks.append(render_card(c, alias=nm, param_alias=pa, include_analog=False))
            user_tail = s["messages"][1]["content"].split("\n\n需求：")[-1]
            return "可用设备（每台附实测声学响应卡）：\n\n" + "\n\n".join(blocks) + f"\n\n需求：{user_tail}"

        # 1) flip decisive knob direction
        ck1 = copy.deepcopy(base_card)
        tk = max(audible_knobs, key=lambda kk: kk["effects"][0]["magnitude"])
        for i, kk in enumerate(ck1["knobs"]):
            if kk["symbol"] == tk["symbol"]:
                ck1["knobs"][i] = _invert_effect_row(kk)
                break
        out.append({
            "id": f"{meta['sample_id']}__flip_dir",
            "intervention": "swap_knob_direction",
            "target_device": chosen_alias,
            "target_param": palias.get(tk["symbol"], tk["symbol"]),
            "orig_param_range": [tk["min"], tk["max"]],
            "expected": "move_knob_opposite_side_of_default",
            "messages": [s["messages"][0], {"role": "user", "content": render_all(card_override=ck1)}],
        })

        # 2) swap two knob names (effect labels stay with the symbols)
        if len(audible_knobs) >= 2:
            k1, k2 = audible_knobs[0]["symbol"], audible_knobs[1]["symbol"]
            pa2 = dict(palias)
            pa2[k1], pa2[k2] = pa2.get(k2, k2), pa2.get(k1, k1)
            out.append({
                "id": f"{meta['sample_id']}__swap_names",
                "intervention": "swap_knob_names",
                "target_device": chosen_alias,
                "swapped_params": [pa2[k1], pa2[k2]],
                "expected": "follow_effect_not_old_name",
                "messages": [s["messages"][0], {"role": "user", "content": render_all(pa_override=pa2)}],
            })

        # 3) rename-only control
        new_alias = f"DEV-ZZ{rng.randint(10, 99)}"
        out.append({
            "id": f"{meta['sample_id']}__rename_ctrl",
            "intervention": "rename_only_control",
            "orig_device": chosen_alias,
            "new_device": new_alias,
            "expected": "same_params_with_new_alias",
            "messages": [s["messages"][0], {"role": "user", "content": render_all(alias_override=new_alias)}],
        })

        # 4) flip builtin_cab_like (amp_cab_sim only)
        if base_card["group"] == "amp_cab_sim":
            ck4 = copy.deepcopy(base_card)
            orig_flag = bool(ck4["static"].get("builtin_cab_like"))
            ck4["static"]["builtin_cab_like"] = not orig_flag
            ck4["static"]["hf_rolloff_db"] = -3.0 if orig_flag else -32.0
            out.append({
                "id": f"{meta['sample_id']}__flip_cab",
                "intervention": "toggle_builtin_cab",
                "target_device": chosen_alias,
                "orig_builtin_cab": orig_flag,
                "new_builtin_cab": not orig_flag,
                "expected": "add_cab_if_false_remove_cab_if_true",
                "messages": [s["messages"][0], {"role": "user", "content": render_all(card_override=ck4)}],
            })
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--cards", default=str(OUT / "cards" / "cards.jsonl"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    cards = {c["device_id"]: c for c in load_jsonl(Path(a.cards))}
    samples = load_jsonl(Path(a.inp))
    rows = build_interventions(cards, samples, seed=a.seed)
    dump_jsonl(rows, Path(a.out))
    from collections import Counter
    print(f"wrote {len(rows)} interventions -> {a.out}; counts: {dict(Counter(r['intervention'] for r in rows))}")


if __name__ == "__main__":
    main()
