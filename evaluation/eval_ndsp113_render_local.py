#!/usr/bin/env python3
"""Local Windows Real-Audio Verifier for the 113-Device Commercial Neural DSP Zero-Shot Benchmark.

Takes GPU inference outputs generated on `nitze_684` (`ndsp113_infer_outputs.json`),
renders EVERY generated SP-DSL chain through the real locally installed Neural DSP
VST3 plugins at 48 kHz Stereo on calibrated studio guitar DI recordings, verifies:
  - Suite S (`ndsp113_scratch`, n=16): LV2-zero-leakage alias validity, bad-param rate,
    real 48 kHz NDSP audio QC, slot recall, negative constraint obedience (`不要混响/不要延迟`),
    cross-suite Franken-chain rate (>=2 distinct NDSP bundles in one chain!), device diversity,
    and saves `-18.0 dBFS` Active-Body RMS normalized 48 kHz WAVs for listening & CLAP scoring.
  - Suite E (`ndsp113_surgical_edit`, n=28): symbolic knob direction (positive & empirically
    verified real inverted-polarity NDSP knobs), compound 2-way edits, atomic add/remove,
    untouched block parameter preservation, real NDSP audio QC, and physical audio delta check!
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
import soundfile as sf

REPO_ROOT = Path(__file__).resolve().parent.parent
for _p in (REPO_ROOT / "card_pipeline", REPO_ROOT / "lv2_env"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import ndsp_slice_devices as nd  # type: ignore
import ndsp_real_hw_names as hw_names  # type: ignore
import sp_dsl  # type: ignore


DI_FILE_MAP = {
    "funk_strat": ("Funk_strat.wav", -26.0),
    "gibson_chug": ("Gibson_chug.wav", -26.0),
    "rock_strat": ("Rock_strat.wav", -26.0),
    "gibson_solo": ("Gibson_rock_solo.wav", -26.0),
    "single_strat": ("Single_note_strat.wav", -26.0),
    "gibson_jazz": ("Gibson_jazz.wav", -30.5),
}


class LocalNDSPRenderVerifier:
    def __init__(self, di_dir: Path, vst3_dir: Path = nd.DEFAULT_NDSP_DIR, use_real_hw_names: bool = False):
        nd.install_windows_pure_dsp_shims(di_dir)
        import audio_level_calib as calib  # type: ignore
        import lv2_engine_linux as eng  # type: ignore

        self.di_dir = Path(di_dir)
        self.calib = calib
        self.eng = eng
        self.chain_eng = nd.NDSPChainEngine(vst3_dir)
        self.use_real_hw_names = use_real_hw_names
        self.name_to_ndsp: Dict[str, str] = (
            dict(hw_names.REAL_HW_TO_NDSP) if use_real_hw_names else {k: k for k in nd.NDSP_SPEC_BY_NAME}
        )
        self.all_names: Set[str] = set(self.name_to_ndsp.keys())
        self._di_cache: Dict[str, Tuple[np.ndarray, int, float]] = {}
        self._prev_cache: Dict[str, Dict[str, Any]] = {}
        self._board_cache: Dict[str, Dict[str, Any]] = {}

    def _spec_of(self, plugin_name: str) -> Dict[str, Any]:
        return nd.NDSP_SPEC_BY_NAME[self.name_to_ndsp[plugin_name]]

    def get_di(self, di_key: str) -> Tuple[np.ndarray, int, float]:
        if di_key not in self._di_cache:
            fname, tgt_db = DI_FILE_MAP[di_key]
            raw_di, sr, act_sec = self.eng.load_di_wav(
                str(self.di_dir / fname),
                target_peak_db=-8.0,
                max_sec=3.5,
                tail_sec=1.2,
            )
            cal = self.calib.calibrate_di_active_rms(
                raw_di, sr=sr, act_sec=act_sec, target_act_rms_db=tgt_db
            )
            self._di_cache[di_key] = (cal, sr, act_sec)
        return self._di_cache[di_key]

    def valid_params(self, plugin_name: str) -> Set[str]:
        if plugin_name not in self.all_names:
            return set()
        return set(self._spec_of(plugin_name)["param_map"].keys())

    def defaults_for(self, plugin_name: str) -> Dict[str, float]:
        if plugin_name not in self.all_names:
            return {}
        return self.chain_eng.get_device(self.name_to_ndsp[plugin_name]).defaults()

    def render_board(self, board: Dict[str, Any], di_key: str) -> Dict[str, Any]:
        if not board or not board.get("blocks"):
            return {"ok": False, "err": "empty_board"}
        ckey = json.dumps({"di": di_key, "blocks": board["blocks"]}, sort_keys=True)
        if ckey in self._board_cache:
            return self._board_cache[ckey]
        x_lr, sr, act_sec = self.get_di(di_key)
        cur = x_lr.copy()
        for blk in board["blocks"]:
            nm = str(blk.get("plugin", "")).strip()
            if nm not in self.all_names:
                return {"ok": False, "err": f"unknown:{nm}"}
            ndsp_nm = self.name_to_ndsp[nm]
            params = {
                k: float(v)
                for k, v in (blk.get("params") or {}).items()
                if isinstance(v, (int, float))
            }
            try:
                cur = self.chain_eng.get_device(ndsp_nm).render(cur, params)
            except Exception as e:
                return {"ok": False, "err": f"render_fail:{nm}:{e}"}
            if cur is None or not np.all(np.isfinite(cur)):
                return {"ok": False, "err": f"non_finite:{nm}"}
        m = self.eng.compute_guitar_psychoacoustics(cur, sr, act_sec)
        res = {"ok": bool(m["valid"]), "metrics": m, "audio": cur, "sr": sr, "act_sec": act_sec}
        self._board_cache[ckey] = res
        return res

    def eval_scratch_list(
        self,
        cases: List[Dict[str, Any]],
        preds: List[Dict[str, Any]],
        save_wav_dir: Optional[Path] = None,
        tag_prefix: str = "",
    ) -> Dict[str, Any]:
        if save_wav_dir is not None:
            save_wav_dir.mkdir(parents=True, exist_ok=True)
        pred_by_id = {p["id"]: p for p in preds}
        n = len(cases)
        n_parse = n_alias = n_audio = n_franken = 0
        n_neg_rev_ok = n_neg_rev_tot = 0
        n_neg_dly_ok = n_neg_dly_tot = 0
        slot_hits = slot_tots = 0
        bad_p = tot_p = 0
        used_plgs: Counter = Counter()
        used_bundles: Counter = Counter()
        samples = []

        for c in cases:
            cid = c["id"]
            txt = pred_by_id[cid]["raw_text"]
            board, err = sp_dsl.extract_board_from_text(txt, allow_json_fallback=False)
            dsl_s = sp_dsl.extract_sp_dsl_code(txt) or ""
            p_ok = bool(board and board.get("blocks"))
            a_ok = au_ok = is_franken = False
            bundles_in_chain: List[str] = []
            wav_rel = None
            rms_db = None

            if p_ok:
                n_parse += 1
                plgs = [str(b["plugin"]).strip() for b in board["blocks"]]
                a_ok = all(p in self.all_names for p in plgs)
                if a_ok:
                    n_alias += 1
                    b_set = []
                    for b in board["blocks"]:
                        pn = b["plugin"]
                        used_plgs[pn] += 1
                        bn = self._spec_of(pn)["bundle"]
                        used_bundles[bn] += 1
                        if bn not in b_set:
                            b_set.append(bn)
                        vp = self.valid_params(pn)
                        for k in (b.get("params") or {}).keys():
                            tot_p += 1
                            if k not in vp:
                                bad_p += 1
                    bundles_in_chain = b_set
                    is_franken = len(b_set) >= 2
                    if is_franken:
                        n_franken += 1

                    slots_present = {self._spec_of(p)["slot"] for p in plgs}
                    for ns in c["need_slots"]:
                        slot_tots += 1
                        if ns in slots_present:
                            slot_hits += 1
                    if c.get("forbid_reverb"):
                        n_neg_rev_tot += 1
                        if "reverb" not in slots_present:
                            n_neg_rev_ok += 1
                    if c.get("forbid_delay"):
                        n_neg_dly_tot += 1
                        if "delay" not in slots_present:
                            n_neg_dly_ok += 1

                    rr = self.render_board(board, di_key=c["di"])
                    au_ok = bool(rr["ok"])
                    if au_ok:
                        n_audio += 1
                        rms_db = rr["metrics"]["rms_db"]
                        if save_wav_dir is not None:
                            norm = self.calib.loudness_norm_body_stereo(
                                rr["audio"], sr=rr["sr"], act_sec=rr["act_sec"], target_rms_db=-18.0
                            )
                            wp = save_wav_dir / f"{tag_prefix}__{cid}.wav"
                            sf.write(str(wp), norm.T, rr["sr"])
                            wav_rel = wp.name

            samples.append({
                "id": cid,
                "di": c["di"],
                "q": c["q"],
                "dsl": dsl_s.replace("\n", " -> "),
                "parse_ok": p_ok,
                "alias_ok": a_ok,
                "audio_ok": au_ok,
                "rms_db": rms_db,
                "n_suites": len(bundles_in_chain),
                "suites": bundles_in_chain,
                "is_franken": is_franken,
                "wav": wav_rel,
            })

        return {
            "n": n,
            "parse_pct": round(100.0 * n_parse / max(n, 1), 1),
            "alias_ok_pct": round(100.0 * n_alias / max(n, 1), 1),
            "audio_ok_pct": round(100.0 * n_audio / max(n, 1), 1),
            "bad_param_pct": round(100.0 * bad_p / max(tot_p, 1), 2),
            "slot_recall_pct": round(100.0 * slot_hits / max(slot_tots, 1), 1),
            "no_reverb_obey_pct": round(100.0 * n_neg_rev_ok / max(n_neg_rev_tot, 1), 1) if n_neg_rev_tot else None,
            "no_delay_obey_pct": round(100.0 * n_neg_dly_ok / max(n_neg_dly_tot, 1), 1) if n_neg_dly_tot else None,
            "franken_chain_pct": round(100.0 * n_franken / max(n_alias, 1), 1),
            "uniq_ndsp_used": len(used_plgs),
            "suites_used": len(used_bundles),
            "top8_devices": used_plgs.most_common(8),
            "samples": samples,
        }

    def eval_edit_list(
        self,
        cases: List[Dict[str, Any]],
        preds: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        pred_by_id = {p["id"]: p for p in preds}
        rows_res = []

        for c in cases:
            cid = c["id"]
            txt = pred_by_id[cid]["raw_text"]
            prev_blocks = c["prev"]
            prev_board = {"blocks": [{"plugin": nm, "params": dict(ps)} for nm, ps in prev_blocks]}
            pred_board, err = sp_dsl.extract_board_from_text(txt, allow_json_fallback=False)

            if not pred_board or not pred_board.get("blocks"):
                rows_res.append({
                    "id": cid, "cat": c["cat"], "parse_ok": False, "alias_ok": False,
                    "sym_pass": False, "audio_ok": False, "phys_ok": None, "untouched": 0.0,
                    "bad_p": 0, "tot_p": 0, "reason": f"parse:{err}",
                })
                continue

            pred_plgs = [str(b["plugin"]).strip() for b in pred_board["blocks"]]
            if not all(p in self.all_names for p in pred_plgs):
                bad = [p for p in pred_plgs if p not in self.all_names]
                rows_res.append({
                    "id": cid, "cat": c["cat"], "parse_ok": True, "alias_ok": False,
                    "sym_pass": False, "audio_ok": False, "phys_ok": None, "untouched": 0.0,
                    "bad_p": 0, "tot_p": 0, "reason": f"unknown:{bad}",
                })
                continue

            bad_p = tot_p = 0
            for b in pred_board["blocks"]:
                vp = self.valid_params(b["plugin"])
                for k in (b.get("params") or {}).keys():
                    tot_p += 1
                    if k not in vp:
                        bad_p += 1

            prev_map = {nm: dict(ps) for nm, ps in prev_blocks}
            pred_map = {
                str(b["plugin"]).strip(): {
                    k: float(v) for k, v in (b.get("params") or {}).items() if isinstance(v, (int, float))
                }
                for b in pred_board["blocks"]
            }

            def _val(plg: str, sym: str, mp: Dict[str, Dict[str, float]]) -> float:
                if sym in mp.get(plg, {}):
                    return float(mp[plg][sym])
                return float(self.defaults_for(plg).get(sym, 0.0))

            touched: Set[str] = set()
            sym_ok = True
            reasons: List[str] = []

            for chk in c["checks"]:
                kind = chk[0]
                if kind == "knob_dir":
                    _, plg, sym, sgn = chk
                    touched.add(plg)
                    if plg not in pred_map:
                        sym_ok = False
                        reasons.append(f"missing:{plg}")
                    else:
                        dv = _val(plg, sym, pred_map) - _val(plg, sym, prev_map)
                        if not ((dv > 1e-4) if sgn > 0 else (dv < -1e-4)):
                            sym_ok = False
                            reasons.append(f"dir:{plg}.{sym}:want={sgn},dv={dv:.4f}")
                elif kind == "knob_dir_any":
                    _, plg, opts = chk
                    touched.add(plg)
                    if plg not in pred_map:
                        sym_ok = False
                        reasons.append(f"missing:{plg}")
                    else:
                        hit = any(
                            ((_val(plg, sym, pred_map) - _val(plg, sym, prev_map)) > 1e-4)
                            if sgn > 0
                            else ((_val(plg, sym, pred_map) - _val(plg, sym, prev_map)) < -1e-4)
                            for sym, sgn in opts
                        )
                        if not hit:
                            sym_ok = False
                            reasons.append(f"dir_any:{plg}:{opts}")
                elif kind == "has_slot":
                    _, sl = chk
                    added = [p for p in pred_plgs if self._spec_of(p)["slot"] == sl and p not in prev_map]
                    touched.update(added)
                    if not added:
                        sym_ok = False
                        reasons.append(f"not_added_slot:{sl}")
                elif kind == "has_any_plugin":
                    _, plgs = chk
                    touched.update(plgs)
                    if not any(p in pred_map for p in plgs):
                        sym_ok = False
                        reasons.append(f"not_added_any:{plgs[:4]}")
                elif kind == "no_plugin":
                    _, plg = chk
                    touched.add(plg)
                    if plg in pred_map:
                        sym_ok = False
                        reasons.append(f"not_removed:{plg}")

            # Untouched preservation on every previous block NOT in touched
            unt_ok = unt_tot = 0
            for nm, p_params in prev_blocks:
                if nm in touched:
                    continue
                unt_tot += 1
                if nm not in pred_map:
                    continue
                same = True
                for k, v in p_params.items():
                    pv = _val(nm, k, pred_map)
                    if abs(pv - float(v)) > max(1e-2, 0.02 * abs(float(v))):
                        same = False
                        break
                if same:
                    unt_ok += 1
            unt_pres = (unt_ok / unt_tot) if unt_tot > 0 else 1.0
            if unt_pres < 0.99:
                sym_ok = False
                reasons.append(f"untouched={unt_ok}/{unt_tot}")

            # Real 48 kHz NDSP audio render & physical verification
            prev_key = json.dumps({"di": c["di"], "prev": prev_blocks}, sort_keys=True)
            if prev_key not in self._prev_cache:
                self._prev_cache[prev_key] = self.render_board(prev_board, di_key=c["di"])
            r_prev = self._prev_cache[prev_key]
            r_pred = self.render_board(pred_board, di_key=c["di"])
            audio_ok = bool(r_pred["ok"])

            phys_ok = None
            phys_delta = None
            if audio_ok and r_prev["ok"] and c.get("phys") is not None:
                axis, want_s = c["phys"]
                mp0, mp1 = r_prev["metrics"], r_pred["metrics"]
                if axis == "bright":
                    dval = (mp1["centroid_hz"] - mp0["centroid_hz"]) / max(mp0["centroid_hz"], 100.0)
                elif axis == "low":
                    dval = (mp1["bands_6"][0] + mp1["bands_6"][1]) - (mp0["bands_6"][0] + mp0["bands_6"][1])
                elif axis == "tail":
                    dval = mp1["tail_vs_body_db"] - mp0["tail_vs_body_db"]
                elif axis == "sat":
                    dval = (mp0["crest_db"] - mp1["crest_db"]) + 10.0 * (mp1["flatness"] - mp0["flatness"])
                elif axis == "comp":
                    dval = mp0["crest_db"] - mp1["crest_db"]
                else:
                    dval = 0.0
                phys_delta = round(float(dval), 4)
                phys_ok = bool((dval > 0.005) if want_s > 0 else (dval < -0.005))

            rows_res.append({
                "id": cid,
                "cat": c["cat"],
                "parse_ok": True,
                "alias_ok": True,
                "sym_pass": sym_ok and audio_ok and bad_p == 0,
                "audio_ok": audio_ok,
                "phys_ok": phys_ok,
                "phys_delta": phys_delta,
                "untouched": round(unt_pres, 4),
                "bad_p": bad_p,
                "tot_p": tot_p,
                "reason": ";".join(reasons) if reasons else "ok",
                "dsl": (sp_dsl.extract_sp_dsl_code(txt) or "").replace("\n", " -> "),
            })

        n = max(len(rows_res), 1)
        by_c = defaultdict(list)
        for r in rows_res:
            by_c[r["cat"]].append(r)
        phys_rows = [r for r in rows_res if r["phys_ok"] is not None]
        tot_p = sum(r["tot_p"] for r in rows_res)
        bad_p = sum(r["bad_p"] for r in rows_res)
        return {
            "n": len(rows_res),
            "parse_pct": round(100.0 * sum(r["parse_ok"] for r in rows_res) / n, 1),
            "alias_ok_pct": round(100.0 * sum(r["alias_ok"] for r in rows_res) / n, 1),
            "audio_ok_pct": round(100.0 * sum(r["audio_ok"] for r in rows_res) / n, 1),
            "sym_pass_pct": round(100.0 * sum(r["sym_pass"] for r in rows_res) / n, 1),
            "untouched_pct": round(100.0 * float(np.mean([r["untouched"] for r in rows_res])), 1),
            "bad_param_pct": round(100.0 * bad_p / max(tot_p, 1), 2),
            "phys_audio_dir_pct": round(100.0 * sum(bool(r["phys_ok"]) for r in phys_rows) / max(len(phys_rows), 1), 1) if phys_rows else None,
            "phys_n": len(phys_rows),
            "by_cat": {
                k: f"{sum(x['sym_pass'] for x in v)}/{len(v)} ({round(100.0 * sum(x['sym_pass'] for x in v) / len(v), 1)}%)"
                for k, v in by_c.items()
            },
            "failures": [{"id": r["id"], "cat": r["cat"], "reason": r["reason"]} for r in rows_res if not r["sym_pass"]],
        }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--infer-json", type=Path, required=True)
    ap.add_argument("--di-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--use-real-hw-names", action="store_true")
    ap.add_argument("--only-models", default=None, help="Comma-separated model tags to render (merges into existing report json)")
    args = ap.parse_args()

    t0 = time.time()
    data = json.loads(args.infer_json.read_text(encoding="utf-8"))
    use_hw = args.use_real_hw_names or (data.get("naming_scheme") == "real_hardware_names")
    ver = LocalNDSPRenderVerifier(args.di_dir, use_real_hw_names=use_hw)
    wav_dir = args.out_dir / "rendered_wavs"
    wav_dir.mkdir(parents=True, exist_ok=True)

    # Also save Dry DI baseline wavs (loudness-matched -18 dBFS) for apples-to-apples CLAP comparison
    dry_dir = args.out_dir / "dry_di_wavs"
    dry_dir.mkdir(parents=True, exist_ok=True)
    for dk in DI_FILE_MAP:
        x_lr, sr, act_s = ver.get_di(dk)
        norm = ver.calib.loudness_norm_body_stereo(x_lr, sr=sr, act_sec=act_s, target_rms_db=-18.0)
        sf.write(str(dry_dir / f"{dk}.wav"), norm.T, sr)

    out_p = args.out_dir / "ndsp113_local_render_report.json"
    existing_models: Dict[str, Any] = {}
    if args.only_models and out_p.exists():
        try:
            existing_models = json.loads(out_p.read_text(encoding="utf-8")).get("models", {})
        except Exception:
            existing_models = {}
    only_set = {s.strip() for s in args.only_models.split(",") if s.strip()} if args.only_models else None

    report: Dict[str, Any] = {
        "n_ndsp_catalog": len(nd.NDSP_DEVICE_SPECS),
        "naming_scheme": "real_hardware_names" if use_hw else "ndsp_suite_prefixed",
        "prefix_tokens": data.get("prefix_tokens", {}),
        "models": dict(existing_models),
    }

    cases_s = data["suite_s_cases"]
    cases_e = data["suite_e_cases"]

    for mtag, mres in data["models"].items():
        if only_set is not None and mtag not in only_set:
            continue
        print(f"\n================ LOCAL REAL-NDSP RENDER: {mtag} ================", flush=True)
        mout: Dict[str, Any] = {}
        has_trie_s = "S_scratch_trie" in mres
        for mode_k, preds in mres.items():
            if mode_k.startswith("S_"):
                save_w = wav_dir
                agg = ver.eval_scratch_list(cases_s, preds, save_wav_dir=save_w, tag_prefix=f"{mtag}__{mode_k}")
                print(
                    f"  [{mtag:14s} | {mode_k:22s}] QC={agg['audio_ok_pct']:5.1f}% | alias={agg['alias_ok_pct']:5.1f}% | "
                    f"BadP={agg['bad_param_pct']:4.2f}% | slot={agg['slot_recall_pct']:5.1f}% | no_rev={agg['no_reverb_obey_pct']}% | "
                    f"franken={agg['franken_chain_pct']:5.1f}% | uniq={agg['uniq_ndsp_used']}/113 ({agg['suites_used']}/8 suites)",
                    flush=True,
                )
            else:
                agg = ver.eval_edit_list(cases_e, preds)
                print(
                    f"  [{mtag:14s} | {mode_k:22s}] PASS={agg['sym_pass_pct']:5.1f}% | QC={agg['audio_ok_pct']:5.1f}% | "
                    f"unt={agg['untouched_pct']:5.1f}% | BadP={agg['bad_param_pct']:4.2f}% | phys={agg['phys_audio_dir_pct']}% | {agg['by_cat']}",
                    flush=True,
                )
            mout[mode_k] = agg
        report["models"][mtag] = mout

    report["elapsed_s"] = round(time.time() - t0, 1)
    out_p = args.out_dir / "ndsp113_local_render_report.json"
    out_p.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nDONE Real-Audio 113-NDSP Verification in {report['elapsed_s']}s -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
