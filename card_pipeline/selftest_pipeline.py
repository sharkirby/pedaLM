"""End-to-end self-test for card_pipeline (no API spend, no GPU)."""
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
from common import OUT, Device, load_jsonl
from virtual_devices import make_virtual, VirtualDevice
from cot_skeleton import check_cot
from lexicon import desc_attrs
import astra_v6


def test_virtual_roundtrip():
    rng = random.Random(42)
    uri = Device("GxPlexi").base_uri
    spec = make_virtual(uri, rng, 999, representable_only=True)
    vd = VirtualDevice(spec)
    base_params = {p["symbol"]: p["min"] + 0.37 * (p["max"] - p["min"]) for p in vd.base_params.values() if not p.get("is_toggled") and not p.get("is_integer")}
    vparams = {}
    for vp in spec["params"]:
        if vp["kind"] == "map":
            inv = vd.from_base_value(vp["symbol"], base_params[vp["base"]])
            assert inv is not None, f"not invertible: {vp}"
            vparams[vp["symbol"]] = inv
        else:
            vparams[vp["symbol"]] = vp["default"]
    back = vd.to_base(vparams)
    for k, v in base_params.items():
        bp = vd.base_params[k]
        assert abs(back[k] - v) <= 1e-4 * max(1.0, abs(bp["max"] - bp["min"])), f"mismatch {k}: {back[k]} vs {v}"
    x = (0.05 * np.random.default_rng(0).standard_normal((2, 4800))).astype(np.float32)
    y_real = Device(uri).render(x, back)
    y_virt = vd.render(x, vparams)
    assert float(np.max(np.abs(y_real - y_virt))) < 1e-6, "virtual render differs from real"
    print("PASS test_virtual_roundtrip")


def test_cot_checker():
    facts = [
        {"id": "b0.role", "block": "DEV-AA11", "type": "role", "text": "DEV-AA11是箱头", "nums": []},
        {"id": "b0.k.Gain", "block": "DEV-AA11", "type": "knob", "param": "Drive", "dir": 1, "value": "0.7",
         "nums": ["0.7", "0.3", "15"], "text": "DEV-AA11的Drive设为0.7（默认0.3），按卡片失真度约15%"},
    ]
    good = "这个需求需要更强的饱和感，所以我选用 DEV-AA11，把它的 Drive 调高到 0.7（默认 0.3），对应失真度大约 15%，整体动态更有咬劲。" + "这样既保住骨架，又让拨弦边缘更加清晰利落，避免声音发闷。" * 2
    assert check_cot(good, facts, ["DEV-AA11"], ["Drive"])["pass"], check_cot(good, facts, ["DEV-AA11"], ["Drive"])
    bad_num = good.replace("15%", "42%")
    assert "unsupported_number:42" in check_cot(bad_num, facts, ["DEV-AA11"], ["Drive"])["errors"]
    bad_dir = "所以选用 DEV-AA11，把 Drive 调低到 0.7（默认 0.3），对应失真度 15%。" + "保持声音清晰干净，避免多余渲染与失真堆积，整体听感自然。" * 2
    assert any("direction_conflict" in e for e in check_cot(bad_dir, facts, ["DEV-AA11"], ["Drive"])["errors"])
    bad_style = "1. 先选 DEV-AA11，Drive 调高到 0.7（默认 0.3），失真 15%。" + "整体听感保持自然。" * 5
    assert "style_violation" in check_cot(bad_style, facts, ["DEV-AA11"], ["Drive"])["errors"]
    bad_brand = good + "搭配 Fender 音色更棒。"
    assert "brand_or_pickup" in check_cot(bad_brand, facts, ["DEV-AA11"], ["Drive"])["errors"]
    print("PASS test_cot_checker")


def test_astra_validator():
    reqs = [{
        "id": "pair_good", "task": "blind_delta", "split": "train", "inst": "guitar", "audio": "x.mp3", "prompt": "p",
        "measured_before": {"rms_db": -20, "crest_db": 12.0, "centroid_hz": 600.0, "flatness": 0.05, "tail_vs_body_db": -30.0, "stereo_width": 0.0, "bands_6": [0.1, 0.2, 0.3, 0.2, 0.15, 0.05]},
        "measured_after": {"rms_db": -20, "crest_db": 12.0, "centroid_hz": 900.0, "flatness": 0.05, "tail_vs_body_db": -30.0, "stereo_width": 0.0, "bands_6": [0.1, 0.15, 0.25, 0.2, 0.2, 0.1]},
    }, {
        "id": "pair_bad_dir", "task": "blind_delta", "split": "train", "inst": "guitar", "audio": "x.mp3", "prompt": "p",
        "measured_before": {"rms_db": -20, "crest_db": 12.0, "centroid_hz": 600.0, "flatness": 0.05, "tail_vs_body_db": -30.0, "stereo_width": 0.0, "bands_6": [0.1, 0.2, 0.3, 0.2, 0.15, 0.05]},
        "measured_after": {"rms_db": -20, "crest_db": 12.0, "centroid_hz": 900.0, "flatness": 0.05, "tail_vs_body_db": -30.0, "stereo_width": 0.0, "bands_6": [0.1, 0.15, 0.25, 0.2, 0.2, 0.1]},
    }, {
        "id": "pair_bad_leak", "task": "blind_delta", "split": "train", "inst": "guitar", "audio": "x.mp3", "prompt": "p",
        "measured_before": {"rms_db": -20, "crest_db": 12.0, "centroid_hz": 600.0, "flatness": 0.05, "tail_vs_body_db": -30.0, "stereo_width": 0.0, "bands_6": [0.1, 0.2, 0.3, 0.2, 0.15, 0.05]},
        "measured_after": {"rms_db": -20, "crest_db": 12.0, "centroid_hz": 900.0, "flatness": 0.05, "tail_vs_body_db": -30.0, "stereo_width": 0.0, "bands_6": [0.1, 0.15, 0.25, 0.2, 0.2, 0.1]},
    }]
    resps = [
        {"id": "pair_good", "parsed": {"audible": True, "change_description": "变亮了", "user_followup": "声音再亮一点，通透些", "alt_followups": ["调亮一点"], "attr_deltas": {"brightness": 2, "low_weight": 0, "mid_bite": 0, "gain": 0, "compression": 0, "space": 0, "width": 0, "modulation": 0}, "confidence": 0.9}},
        {"id": "pair_bad_dir", "parsed": {"audible": True, "change_description": "变暗了", "user_followup": "声音太亮了，调暗一点", "alt_followups": ["暗一点"], "attr_deltas": {"brightness": -2, "low_weight": 0, "mid_bite": 0, "gain": 0, "compression": 0, "space": 0, "width": 0, "modulation": 0}, "confidence": 0.9}},
        {"id": "pair_bad_leak", "parsed": {"audible": True, "change_description": "加了GxPlexi", "user_followup": "用GxPlexi调亮点", "alt_followups": ["亮一点"], "attr_deltas": {"brightness": 2}, "confidence": 0.9}},
    ]
    tmp_req = OUT / "astra_v6" / "blind_delta_selftest_requests.jsonl"
    tmp_rsp = OUT / "astra_v6" / "blind_delta_selftest_responses.jsonl"
    tmp_req.parent.mkdir(parents=True, exist_ok=True)
    tmp_req.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in reqs), encoding="utf-8")
    tmp_rsp.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in resps), encoding="utf-8")
    astra_v6.validate("blind_delta", "selftest")
    acc = [r["id"] for r in load_jsonl(OUT / "astra_v6" / "blind_delta_selftest_accepted.jsonl")]
    rej = {r["id"]: r["reasons"] for r in load_jsonl(OUT / "astra_v6" / "blind_delta_selftest_rejected.jsonl")}
    assert acc == ["pair_good"], acc
    assert "ratings_vs_measurement" in rej["pair_bad_dir"] and "followup_vs_measurement" in rej["pair_bad_dir"], rej
    assert "followup_format_or_leak" in rej["pair_bad_leak"], rej
    for suf in ("requests", "responses", "accepted", "rejected"):
        (OUT / "astra_v6" / f"blind_delta_selftest_{suf}.jsonl").unlink(missing_ok=True)
    print("PASS test_astra_validator")


if __name__ == "__main__":
    test_virtual_roundtrip()
    test_cot_checker()
    test_astra_validator()
    print("ALL SELFTESTS PASSED")
