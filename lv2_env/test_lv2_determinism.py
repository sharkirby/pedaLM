"""Unit test verifying bit-for-bit LV2 rendering determinism (even with interleaved boards & dirty heap)."""
import json, os, sys
from pathlib import Path
import numpy as np

sys.path.insert(0, "/data/local/guitar_oia_train/lv2_env")
sys.path.insert(0, "/data/local/guitar_oia_train/scripts")
from lv2_rl_env import validate_and_render

TEST_IDS = [
    "train_mt_1154_fa5c868d", "train_mt_0258_984bd83e", "train_mt_0036_5a81039c",
    "train_mt_1119_1a38a70b", "train_mt_0868_eaa5d3d3", "train_mt_0381_9148fd81",
    "train_mt_0353_114544fe", "train_mt_0093_5c631aff", "train_mt_0801_b53d04ba",
    "train_mt_0342_a4776b5e", "train_mt_0607_8cc33b27", "train_mt_1365_c8405c71",
    "train_mt_0271_4fd18a30",
]

def main():
    mt_path = Path("/data/local/guitar_oia_train/dataset/production_v5/final_dataset/train_multi_turn.jsonl")
    mt = {}
    for l in mt_path.read_text(encoding="utf-8").splitlines():
        if l.strip():
            r = json.loads(l)
            mt[r["pair_id"]] = r
    inter = {"topology": "serial", "blocks": [{"plugin": "GxPlexi", "params": {"VOLUME": 0.6}}, {"plugin": "GxUltraCab", "params": {}}]}
    fails = 0
    for pid in TEST_IDS:
        r = mt[pid]
        dk = "bass" if "bass" in r.get("instrument_family", "").lower() else ("gibson" if r.get("style_bucket") in ("guitar_high_gain", "guitar_fuzz") else "guitar")
        for tag, bk in [("prev", "prev_json"), ("upd", "after_json")]:
            board = r.get(bk) or r.get("prev_pedalboard_json" if tag == "prev" else "updated_pedalboard_json")
            r1 = validate_and_render(board, di_key=dk)
            _ = validate_and_render(inter, di_key=dk)
            r2 = validate_and_render(board, di_key=dk)
            diff = float(np.max(np.abs(r1["audio"] - r2["audio"]))) if (r1["audio"] is not None and r2["audio"] is not None) else -1.0
            if not (r1["ok"] and r2["ok"] and diff == 0.0):
                print(f"FAIL {pid}:{tag} ok=({r1['ok']},{r2['ok']}) diff={diff}")
                fails += 1
    assert fails == 0, f"{fails} determinism failures!"
    print(f"PASS: {len(TEST_IDS)*2}/{len(TEST_IDS)*2} renders bit-for-bit deterministic (max_diff=0.0)!")

if __name__ == "__main__":
    main()
