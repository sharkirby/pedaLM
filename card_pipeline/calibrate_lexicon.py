"""Lexicon calibration: can perceptual words be predicted from measured descriptors?

Weak-label mode (available now): keyword polarity in existing V5 L3 prompts vs measured descriptors of the
rendered target board -> per-attribute AUC. Rating mode (after Astra v6 blind_caption): Spearman between
Astra 1-7 ratings and descriptor scalars. Output: out/lexicon/calibration_report.json

  python calibrate_lexicon.py --weak --n 1500 --workers 16
  python calibrate_lexicon.py --ratings out/astra_v6/blind_caption_train_accepted.jsonl
"""
import argparse
import json
import re
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from common import OUT, RAW_V5, SR, DI_DIR, eng, engine, load_jsonl

WEAK = {
    "brightness": (r"(明亮|通透|清脆|亮|穿透|刺)", r"(暗|闷|柔和|圆润|温暖|暖)"),
    "low_weight": (r"(低频厚|厚实|低频饱满|低音重|浑厚|饱满的低频|低频充足)", r"(低频收紧|低频干净|紧致|低频克制|低频收敛|不浑浊)"),
    "gain": (r"(高增益|重失真|金属|浓烈|饱和|失真|法兹|粗粝|颗粒)", r"(清音|干净|无失真|几乎没有失真)"),
    "space": (r"(混响|空间|余韵|回声|延迟|氛围|厅堂|弥散)", r"(干声|干爽|贴脸|不加混响|无混响|干净直接)"),
    "modulation": (r"(合唱|颤音|相位|镶边|波动|摇曳|晃动)", None),
}


def _feat(args):
    board, inst, style = args
    try:
        fn = "Composite_probe_bass.wav" if inst == "bass" else ("Composite_probe_gibson.wav" if style in ("guitar_high_gain", "guitar_fuzz") else "Composite_probe_strat.wav")
        x, _, act = eng.load_di_wav(str(DI_DIR / fn), max_sec=3.0, tail_sec=1.0)
        y = engine().run_serial_chain(board["blocks"], x)
        d = eng.compute_guitar_psychoacoustics(y, SR, act)
        b = d["bands_6"]
        mono = 0.5 * (y[0] + y[1])[: int(act * SR)]
        # crude modulation feature: envelope fluctuation of 50ms RMS frames
        fr = int(0.05 * SR)
        env = np.sqrt(np.mean(mono[: len(mono) // fr * fr].reshape(-1, fr) ** 2, axis=1) + 1e-12)
        return {"centroid": np.log(d["centroid_hz"]), "hi": b[4] + b[5], "low": b[0] + b[1], "crest": d["crest_db"],
                "flat": d["flatness"], "tail": float(np.clip(d["tail_vs_body_db"], -80, 20)), "width": d["stereo_width"],
                "envvar": float(np.std(np.diff(20 * np.log10(env))))}
    except Exception:
        return None


SCALAR = {
    "brightness": lambda f: f["centroid"] + 3 * f["hi"],
    "low_weight": lambda f: f["low"],
    "gain": lambda f: -f["crest"] + 20 * f["flat"],
    "space": lambda f: f["tail"],
    "modulation": lambda f: f["envvar"] + 2 * f["width"],
}


def auc(pos, neg):
    pos, neg = np.asarray(pos), np.asarray(neg)
    if len(pos) < 10 or len(neg) < 10:
        return None
    allv = np.concatenate([pos, neg])
    ranks = allv.argsort().argsort() + 1
    rp = ranks[: len(pos)].sum()
    return float((rp - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weak", action="store_true")
    ap.add_argument("--ratings", default="")
    ap.add_argument("--n", type=int, default=1500)
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    rep = {}
    if a.weak:
        recs = [r for r in load_jsonl(RAW_V5 / "train_single_turn.jsonl") if r["granularity"] == "L3_detailed"]
        rng = np.random.default_rng(0)
        recs = [recs[i] for i in rng.permutation(len(recs))[: a.n]]
        with Pool(a.workers) as p:
            feats = p.map(_feat, [(r["target_pedalboard_json"], "bass" if "bass" in r["instrument_family"] else "guitar", r.get("style_bucket", "")) for r in recs])
        for attr, (pp, nn) in WEAK.items():
            pos, neg, other = [], [], []
            for r, f in zip(recs, feats):
                if f is None:
                    continue
                t = r["user_prompt"]
                hp = bool(re.search(pp, t))
                hn = bool(re.search(nn, t)) if nn else False
                v = SCALAR[attr](f)
                if hp and not hn:
                    pos.append(v)
                elif hn and not hp:
                    neg.append(v)
                elif not hp and not hn:
                    other.append(v)
            if nn is None:
                neg = other
            rep[attr] = {"auc": auc(pos, neg), "n_pos": len(pos), "n_neg": len(neg)}
        rep["_note"] = "weak labels = keyword polarity in V5 L3 prompts (Astra saw plugin info then); AUC 0.5=chance, >0.75 usable"
    if a.ratings:
        from scipy.stats import spearmanr
        rows = load_jsonl(Path(a.ratings))
        reqs = {r["id"]: r for r in load_jsonl(OUT / "astra_v6" / "blind_caption_train_requests.jsonl")}
        for k in ("brightness", "low_weight", "gain", "space", "width"):
            xs, ys = [], []
            for x in rows:
                d = reqs[x["id"]]["measured"]
                from lexicon import desc_attrs
                xs.append(desc_attrs(d)[k]); ys.append(x["parsed"]["ratings"][k])
            rho = spearmanr(xs, ys).correlation if len(xs) > 10 else None
            rep[f"rating_{k}"] = {"spearman": rho, "n": len(xs)}
    d = OUT / "lexicon"
    d.mkdir(parents=True, exist_ok=True)
    json.dump(rep, open(d / "calibration_report.json", "w"), ensure_ascii=False, indent=1)
    print(json.dumps(rep, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
