"""
Stage 4B: Full Test-Set Acoustic Evaluation Suite:
  1. Deterministic LV2 Audio Rendering + Loudness-Matched MP3 Export (all 412 Test samples)
  2. LAION CLAP Audio Similarity Evaluation (laion/larger_clap_music, 48kHz native)
  3. gpt-6.3-astra Multimodal Audio-Grounded LLM-as-a-Judge (10 concurrent workers, resumable ckpt)
  4. Self-Contained Interactive Human Evaluation Web Bundle (index.html + samples_data.js + audio/*.mp3)
"""

import argparse
import base64
import json
import re
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
from transformers import ClapModel, ClapProcessor

sys.path.insert(0, "/data/local/guitar_oia_train/lv2_env")
sys.path.insert(0, "/data/local/guitar_oia_train/scripts")
import lv2_engine_linux as eng
from sp_dsl import board_json_to_sp_dsl, extract_board_from_text
from lv2_rl_env import validate_and_render

CONN_PATH = Path("/data/local/guitar_oia_train/.astra_channel_conn.json")
CLAP_DIR = Path("/data/local/models/larger_clap_music_and_speech")
DI_DIR = Path("/data/local/guitar_oia_train/di_bank")
ASTRA_MODEL = "gpt-6.3-astra"
LOCK_CKPT = threading.Lock()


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


def loudness_norm_body(audio_lr: np.ndarray, sr: int = 48000, act_sec: float = 3.0, target_rms_db: float = -18.0) -> np.ndarray:
    """Loudness-match active body RMS to -18 dBFS (preserving tail ratio) with peak guard at -1 dBFS."""
    act_n = min(audio_lr.shape[1], int(act_sec * sr))
    mono = 0.5 * (audio_lr[0, :act_n] + audio_lr[1, :act_n]).astype(np.float64)
    rms = float(np.sqrt(np.mean(mono ** 2)) + 1e-12)
    gain = (10.0 ** (target_rms_db / 20.0)) / rms
    y = audio_lr.astype(np.float32) * float(gain)
    pk = float(np.max(np.abs(y)) + 1e-12)
    max_pk = 10.0 ** (-1.0 / 20.0)
    if pk > max_pk:
        y = y * (max_pk / pk)
    return np.clip(y, -1.0, 1.0).astype(np.float32)


def write_mp3(audio_lr: np.ndarray, sr: int, out_mp3: Path):
    """Encode stereo float32 (2, N) array to 192kbps MP3 via ffmpeg."""
    out_mp3.parent.mkdir(parents=True, exist_ok=True)
    tmp_wav = out_mp3.with_suffix(".tmp.wav")
    sf.write(str(tmp_wav), audio_lr.T, sr, subtype="PCM_16")
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-i", str(tmp_wav), "-codec:a", "libmp3lame", "-b:a", "192k", str(out_mp3)],
        check=True,
    )
    tmp_wav.unlink(missing_ok=True)


# ---- Parallel CPU Audio Renderer ----
_W_HOST = None
_W_DIS = {}


def _init_render_worker():
    global _W_HOST, _W_DIS
    _W_HOST = eng.LV2LinuxEngine(force_rebuild=False)
    for k, fn in [("guitar", "Composite_probe_strat.wav"), ("gibson", "Composite_probe_gibson.wav"), ("bass", "Composite_probe_bass.wav")]:
        _W_DIS[k] = eng.load_di_wav(str(DI_DIR / fn), max_sec=3.0, tail_sec=1.0)


def _render_sample_job(job):
    rec, raw_rec, audio_dir, strip_dir = job
    sid = rec["id"]
    is_mt = rec["task"] == "multi_turn"
    bkt = raw_rec.get("style_bucket", "")
    is_bass = "bass" in raw_rec.get("instrument_family", "").lower()
    dk = "bass" if is_bass else ("gibson" if bkt in ("guitar_high_gain", "guitar_fuzz") else "guitar")
    di_lr, sr, act_sec = _W_DIS[dk]

    out = {"id": sid, "task": rec["task"], "di_key": dk, "sr": sr, "lv2_ok": False}
    audio_dir = Path(audio_dir)
    strip_dir = Path(strip_dir)

    y_dry = loudness_norm_body(di_lr, sr, act_sec)
    gt_board = raw_rec["updated_pedalboard_json"] if is_mt else raw_rec["target_pedalboard_json"]
    y_gt_raw = _W_HOST.run_serial_chain(gt_board["blocks"], di_lr)
    y_gt = loudness_norm_body(y_gt_raw, sr, act_sec)

    dry_mp3 = audio_dir / f"{sid}_dry.mp3"
    gt_mp3 = audio_dir / f"{sid}_gt.mp3"
    if not dry_mp3.exists():
        write_mp3(y_dry, sr, dry_mp3)
    if not gt_mp3.exists():
        write_mp3(y_gt, sr, gt_mp3)
    out["dry_mp3"] = f"audio/{sid}_dry.mp3"
    out["gt_mp3"] = f"audio/{sid}_gt.mp3"
    out["mono_dry"] = (0.5 * (y_dry[0] + y_dry[1])).astype(np.float32)
    out["mono_gt"] = (0.5 * (y_gt[0] + y_gt[1])).astype(np.float32)

    y_prev = None
    if is_mt:
        y_prev_raw = _W_HOST.run_serial_chain(raw_rec["prev_pedalboard_json"]["blocks"], di_lr)
        y_prev = loudness_norm_body(y_prev_raw, sr, act_sec)
        prev_mp3 = audio_dir / f"{sid}_prev.mp3"
        if not prev_mp3.exists():
            write_mp3(y_prev, sr, prev_mp3)
        out["prev_mp3"] = f"audio/{sid}_prev.mp3"
        out["mono_prev"] = (0.5 * (y_prev[0] + y_prev[1])).astype(np.float32)

    board, _ = extract_board_from_text(rec.get("output", ""), allow_json_fallback=True)
    if board is not None:
        r_pred = validate_and_render(board, di_key=dk)
        if r_pred["ok"]:
            y_pred = loudness_norm_body(r_pred["audio"], sr, act_sec)
            pred_mp3 = audio_dir / f"{sid}_pred.mp3"
            if not pred_mp3.exists():
                write_mp3(y_pred, sr, pred_mp3)
            out["pred_mp3"] = f"audio/{sid}_pred.mp3"
            out["mono_pred"] = (0.5 * (y_pred[0] + y_pred[1])).astype(np.float32)
            out["lv2_ok"] = True

            sil = np.zeros((2, int(0.5 * sr)), dtype=np.float32)
            seg1 = y_prev if is_mt else y_dry
            strip = np.hstack([seg1, sil, y_pred, sil, y_gt])
            strip_mp3 = strip_dir / f"{sid}_judge.mp3"
            if not strip_mp3.exists():
                write_mp3(strip, sr, strip_mp3)
            out["strip_mp3"] = str(strip_mp3)

    return out


# ---- LAION CLAP Evaluator ----
@torch.no_grad()
def compute_clap_scores(rendered: List[Dict[str, Any]], clap_dir: Path, device: str = "cuda") -> Dict[str, Dict[str, Any]]:
    print(f"Loading LAION CLAP from {clap_dir} on {device}...", flush=True)
    proc = ClapProcessor.from_pretrained(str(clap_dir))
    model = ClapModel.from_pretrained(str(clap_dir)).to(device).eval()

    def _embed_batch(waves: List[np.ndarray], bs: int = 32) -> np.ndarray:
        embs = []
        for i in range(0, len(waves), bs):
            batch = waves[i : i + bs]
            inp = proc(audio=batch, sampling_rate=48000, return_tensors="pt", padding=True).to(device)
            feat = model.get_audio_features(**inp)
            if not isinstance(feat, torch.Tensor):
                feat = feat.pooler_output if hasattr(feat, "pooler_output") else feat[0]
            feat = F.normalize(feat.float(), dim=-1)
            embs.append(feat.cpu().numpy())
        return np.concatenate(embs, axis=0) if embs else np.zeros((0, 512), dtype=np.float32)

    keys, waves = [], []
    for item in rendered:
        sid = item["id"]
        keys.append((sid, "dry")); waves.append(item["mono_dry"])
        keys.append((sid, "gt")); waves.append(item["mono_gt"])
        if "mono_prev" in item:
            keys.append((sid, "prev")); waves.append(item["mono_prev"])
        if "mono_pred" in item:
            keys.append((sid, "pred")); waves.append(item["mono_pred"])

    print(f"Extracting CLAP audio embeddings for {len(waves)} clips...", flush=True)
    mat = _embed_batch(waves, bs=32)
    emb_map = {k: mat[i] for i, k in enumerate(keys)}

    scores = {}
    for item in rendered:
        sid = item["id"]
        e_dry = emb_map[(sid, "dry")]
        e_gt = emb_map[(sid, "gt")]
        s_dry_gt = float(np.dot(e_dry, e_gt))
        rec_s: Dict[str, Any] = {"clap_dry_gt": round(s_dry_gt, 4)}
        if (sid, "prev") in emb_map:
            rec_s["clap_prev_gt"] = round(float(np.dot(emb_map[(sid, "prev")], e_gt)), 4)
        if (sid, "pred") in emb_map:
            s_pg = float(np.dot(emb_map[(sid, "pred")], e_gt))
            rec_s["clap_pred_gt"] = round(s_pg, 4)
            rec_s["clap_gain_over_dry"] = round(s_pg - s_dry_gt, 4)
            if "clap_prev_gt" in rec_s:
                rec_s["clap_delta_gain"] = round(s_pg - rec_s["clap_prev_gt"], 4)
                rec_s["clap_closer_to_gt"] = bool(s_pg > rec_s["clap_prev_gt"])
        scores[sid] = rec_s
    del model
    torch.cuda.empty_cache()
    return scores


# ---- gpt-6.3-astra Multimodal Audio-Grounded LLM-as-a-Judge ----
def call_astra_audio_judge(conn: Dict[str, str], prompt_text: str, mp3_path: Path, cache_key: str) -> Dict[str, Any]:
    url = conn["url"].rstrip("/") + "/v1/responses"
    key = conn["key"]
    b64 = base64.b64encode(mp3_path.read_bytes()).decode("ascii")
    payload = {
        "model": ASTRA_MODEL,
        "prompt_cache_key": cache_key,
        "input": [{
            "role": "user",
            "content": [
                {"type": "input_text", "text": prompt_text},
                {"type": "input_audio", "audio_url": f"data:audio/mpeg;base64,{b64}"},
            ],
        }],
        "max_output_tokens": 900,
    }
    t0 = time.time()
    for attempt in range(14):
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json", "User-Agent": "curl/8.0"},
        )
        try:
            with urllib.request.urlopen(req, timeout=180) as r:
                data = json.loads(r.read().decode("utf-8"))
            text = "\n".join(
                c["text"]
                for item in data.get("output", [])
                if item.get("type") == "message"
                for c in item.get("content", [])
                if "text" in c
            ).strip()
            parsed = _try_parse_json(text)
            if parsed is None and attempt < 13:
                payload["prompt_cache_key"] = f"{cache_key}_j{attempt}"
                time.sleep(1.0)
                continue
            return {"parsed": parsed, "usage": data.get("usage", {}), "elapsed_s": round(time.time() - t0, 2)}
        except urllib.error.HTTPError as e:
            body = e.read().decode("utf-8", errors="replace")[:260]
            if e.code == 400 and "Audio input is not supported" in body and attempt < 13:
                payload["prompt_cache_key"] = f"{cache_key}_r{attempt}"
                time.sleep(0.35)
                continue
            if e.code in (429, 500, 502, 503, 504) and attempt < 13:
                time.sleep(min(25.0, 2.0 * (1.5 ** min(attempt, 6))))
                continue
            raise RuntimeError(f"Astra HTTP {e.code}: {body}")
        except Exception:
            if attempt < 13:
                time.sleep(min(15.0, 1.5 * (attempt + 1)))
                continue
            raise
    raise RuntimeError("Astra judge failed after 14 attempts")


def run_astra_judge_all(
    rendered: List[Dict[str, Any]],
    raw_by_id: Dict[str, Dict[str, Any]],
    pred_by_id: Dict[str, Dict[str, Any]],
    ckpt_path: Path,
    workers: int = 10,
) -> Dict[str, Dict[str, Any]]:
    conn = json.loads(CONN_PATH.read_text(encoding="utf-8"))
    done: Dict[str, Dict[str, Any]] = {}
    if ckpt_path.exists():
        for l in ckpt_path.read_text(encoding="utf-8").splitlines():
            if l.strip():
                try:
                    o = json.loads(l)
                    done[o["id"]] = o
                except Exception:
                    pass

    pending = [it for it in rendered if it["id"] not in done]
    print(f"Astra 6.3 Audio Judge: existing={len(done)}, pending={len(pending)} (workers={workers})...", flush=True)

    t0 = time.time()
    stats = {"done": 0, "err": 0, "total": len(pending)}

    def _judge_one(it):
        sid = it["id"]
        raw = raw_by_id[sid]
        pred = pred_by_id[sid]
        is_mt = it["task"] == "multi_turn"

        if not it["lv2_ok"]:
            out = {
                "id": sid, "task": it["task"], "lv2_ok": False,
                "overall_score": 1.0, "usable": False,
                "comment_zh": f"模型输出未能通过LV2可执行/音频质检（{pred.get('reason', 'invalid')}）。",
            }
            if is_mt:
                out.update({"edit_direction_score": 1.0, "preservation_score": 1.0, "ref_similarity": 1.0})
            else:
                out.update({"prompt_adherence": 1.0, "ref_similarity": 1.0, "sound_quality": 1.0, "exclusion_respected": False})
            with LOCK_CKPT:
                with open(ckpt_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(out, ensure_ascii=False) + "\n")
                stats["done"] += 1
            return out

        if not is_mt:
            gran = raw.get("granularity", "")
            l1_note = "注意：这是一条极简模糊需求(L1)，多种合理细分风格都算满足用户要求，prompt_adherence 只评第2段是否符合用户需求本身，ref_similarity 单独评第2段与第3段参考音色的接近程度。" if gran == "L1_underspecified" else ""
            l4_note = "注意：这是一条带排除/克制约束的需求(L4)，请仔细听第2段是否违规出现了用户明确排除的效果器，并如实填写 exclusion_respected。" if gran == "L4_negative_exclusion" else ""
            prompt = (
                "你是专业电吉他/电贝斯音频评测专家（Audio-Grounded LLM-as-a-Judge）。\n"
                "你将听到一段由 3 个 4 秒片段拼接而成的音频（中间各隔 0.5 秒静音，已做响度匹配）：\n"
                "- 第1段（0.0s~4.0s）：干声 DI（DRY）\n"
                "- 第2段（4.5s~8.5s）：待测模型生成的真实 LV2 音色输出（MODEL）\n"
                "- 第3段（9.0s~13.0s）：参考目标音色（REFERENCE GT）\n\n"
                f"乐器大类：{raw.get('instrument_family')}\n"
                f"提示词粒度：{gran}\n"
                f"用户音色需求：{raw['user_prompt']}\n"
                f"{l1_note}\n{l4_note}\n\n"
                "请严格根据你【实际听到的声音】给第2段（MODEL）打分（1~5分，允许0.5分，5=极佳，4=良好可用，3=基本合格但有偏差，2=偏差明显，1=完全不符或难听）：\n"
                "- prompt_adherence (1~5): MODEL 的真实听感（失真度、明暗、低频、混响/延迟/调制、排除约束）与用户需求的契合度\n"
                "- ref_similarity (1~5): MODEL 与第3段 REFERENCE 的声学听感接近度（同族等效箱头/混响只要听感接近即高分）\n"
                "- sound_quality (1~5): 音色自然度、可弹奏性与音乐性（无刺耳毛刺、浑浊闷糊或明显缺陷）\n"
                "- exclusion_respected (true/false): 是否遵守了用户需求中的所有排除/克制要求（无排除要求则填 true）\n"
                "- overall_score (1~5): 综合评分\n"
                "- usable (true/false): 作为实际录音/演出的吉他/贝斯音色是否合格可用（通常 overall_score >= 3.5）\n"
                "- comment_zh: 1~2句简短具体的中文听感点评（说明亮点或偏差在哪）\n"
                "只输出合法 JSON。"
            )
        else:
            prompt = (
                "你是专业电吉他/电贝斯多轮调音评测专家（Audio-Grounded LLM-as-a-Judge）。\n"
                "你将听到一段由 3 个 4 秒片段拼接而成的音频（中间各隔 0.5 秒静音，已做响度匹配）：\n"
                "- 第1段（0.0s~4.0s）：修改前的原始音色（BEFORE）\n"
                "- 第2段（4.5s~8.5s）：待测模型根据用户指令修改后的真实 LV2 输出（MODEL_AFTER）\n"
                "- 第3段（9.0s~13.0s）：参考目标修改后的音色（REFERENCE_AFTER）\n\n"
                f"乐器大类：{raw.get('instrument_family')}\n"
                f"编辑层级：{raw.get('edit_tier')}\n"
                f"用户修改指令：{raw['user_followup']}\n\n"
                "请严格根据你【实际听到的前后声学变化】给第2段（MODEL_AFTER）打分（1~5分，允许0.5分）：\n"
                "- edit_direction_score (1~5): 从 BEFORE 到 MODEL_AFTER 是否清晰、准确地朝用户指令要求的方向变化了\n"
                "- preservation_score (1~5): 未要求修改的底色骨架（未动的效果/音色基础）是否保持稳定自然、没有改坏\n"
                "- ref_similarity (1~5): MODEL_AFTER 与第3段 REFERENCE_AFTER 的听感接近程度\n"
                "- overall_score (1~5): 综合评分\n"
                "- usable (true/false): 本次多轮修改是否合格可用（通常 overall_score >= 3.5）\n"
                "- comment_zh: 1~2句简短具体的中文听感点评\n"
                "只输出合法 JSON。"
            )

        try:
            res = call_astra_audio_judge(conn, prompt, Path(it["strip_mp3"]), cache_key=f"judge_sft_v5_{sid}")
            p = res.get("parsed") or {}
            out = {"id": sid, "task": it["task"], "lv2_ok": True, "elapsed_s": res["elapsed_s"], **p}
            with LOCK_CKPT:
                with open(ckpt_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(out, ensure_ascii=False) + "\n")
                stats["done"] += 1
                if stats["done"] % 25 == 0 or stats["done"] == stats["total"]:
                    mins = (time.time() - t0) / 60.0
                    print(f"  [Astra Judge {mins:4.1f}m] {stats['done']}/{stats['total']} (err={stats['err']})", flush=True)
            return out
        except Exception as e:
            with LOCK_CKPT:
                stats["err"] += 1
                stats["done"] += 1
            print(f"  [Astra Judge ERR] {sid}: {e}", flush=True)
            return None

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for res in pool.map(_judge_one, pending):
            if res is not None:
                done[res["id"]] = res
    return done


HUMAN_HTML = r'''<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Guitar/Bass LV2 SFT v5 — Human Evaluation Studio</title>
<style>
  :root { --bg:#0f1117; --card:#171a23; --border:#2a2f3d; --text:#e6e8ef; --muted:#939bb0; --accent:#5b8cff; --ok:#3ecf8e; --warn:#f5a623; --err:#ff5c5c; }
  * { box-sizing:border-box; }
  body { margin:0; font-family:-apple-system,BlinkMacSystemFont,"Segoe UI","PingFang SC","Microsoft YaHei",sans-serif; background:var(--bg); color:var(--text); }
  header { position:sticky; top:0; z-index:20; background:#131620ee; backdrop-filter:blur(8px); border-bottom:1px solid var(--border); padding:12px 20px; display:flex; flex-wrap:wrap; gap:12px; align-items:center; justify-content:space-between; }
  .title { font-weight:700; font-size:16px; }
  .controls { display:flex; flex-wrap:wrap; gap:8px; align-items:center; }
  select, button { background:#1e2330; color:var(--text); border:1px solid var(--border); border-radius:6px; padding:6px 10px; font-size:13px; cursor:pointer; }
  button:hover { border-color:var(--accent); }
  button.primary { background:var(--accent); border-color:var(--accent); color:#fff; font-weight:600; }
  .prog { font-size:13px; color:var(--ok); font-weight:600; }
  main { max-width:1180px; margin:16px auto; padding:0 16px 60px; }
  .nav-bar { display:flex; justify-content:space-between; align-items:center; margin-bottom:12px; }
  .card { background:var(--card); border:1px solid var(--border); border-radius:10px; padding:18px; margin-bottom:14px; }
  .badges { display:flex; flex-wrap:wrap; gap:6px; margin-bottom:10px; }
  .badge { font-size:12px; padding:3px 8px; border-radius:12px; background:#23293a; color:#c8d0e5; }
  .badge.ok { background:#153628; color:var(--ok); }
  .badge.err { background:#3b1b1f; color:var(--err); }
  .prompt-box { font-size:16px; line-height:1.6; background:#12151e; border-left:3px solid var(--accent); padding:12px 14px; border-radius:6px; margin:8px 0 14px; }
  .audio-grid { display:grid; grid-template-columns:repeat(auto-fit, minmax(260px, 1fr)); gap:12px; margin:12px 0; }
  .audio-card { background:#12151e; border:1px solid var(--border); border-radius:8px; padding:10px 12px; }
  .audio-card h4 { margin:0 0 6px; font-size:13px; color:var(--muted); display:flex; justify-content:space-between; }
  audio { width:100%; height:36px; }
  .rate-panel { background:#141a26; border:1px solid #2e3a54; border-radius:10px; padding:14px 16px; margin-top:12px; }
  .rate-row { display:flex; flex-wrap:wrap; align-items:center; gap:10px; margin:8px 0; }
  .rate-label { width:140px; font-size:13px; color:#cbd3e6; font-weight:600; }
  .score-btns button { min-width:38px; padding:6px 10px; font-weight:600; }
  .score-btns button.active { background:var(--accent); border-color:var(--accent); color:#fff; }
  textarea { width:100%; background:#10131b; color:var(--text); border:1px solid var(--border); border-radius:6px; padding:8px; font-size:13px; resize:vertical; }
  details { margin-top:10px; background:#12151e; border:1px solid var(--border); border-radius:8px; padding:10px 12px; }
  summary { cursor:pointer; font-size:13px; font-weight:600; color:var(--muted); }
  pre { white-space:pre-wrap; word-break:break-word; font-size:12px; line-height:1.5; background:#0c0e14; padding:10px; border-radius:6px; overflow-x:auto; margin:8px 0 0; color:#d4dcf0; }
  .cols-2 { display:grid; grid-template-columns:1fr 1fr; gap:12px; }
  @media (max-width:800px) { .cols-2 { grid-template-columns:1fr; } }
  .metrics-grid { display:flex; flex-wrap:wrap; gap:10px; margin-top:8px; font-size:12px; }
  .metric-pill { background:#1d2230; padding:4px 9px; border-radius:6px; }
  label.chk { font-size:13px; color:var(--muted); display:flex; align-items:center; gap:5px; cursor:pointer; }
</style>
</head>
<body>
<header>
  <div>
    <div class="title">Guitar/Bass LV2 SFT v5 — Human Evaluation Studio</div>
    <div class="prog" id="progText">Loading...</div>
  </div>
  <div class="controls">
    <select id="fTask"><option value="all">全部任务</option><option value="single_turn">单轮 Single-Turn</option><option value="multi_turn">多轮 Multi-Turn</option></select>
    <select id="fSub"><option value="all">全部分组</option><option value="L1_underspecified">L1 极简</option><option value="L2_shuffled_colloquial">L2 乱序</option><option value="L3_detailed">L3 详细</option><option value="L4_negative_exclusion">L4 排除</option><option value="tier1_param">Tier1 调参</option><option value="tier2_slot_swap">Tier2 换块</option><option value="tier3_add_remove">Tier3 增删</option></select>
    <select id="fRated"><option value="all">全部状态</option><option value="unrated">仅未评分</option><option value="rated">仅已评分</option><option value="fail">仅LV2失败</option></select>
    <label class="chk"><input type="checkbox" id="chkBlind"> 盲测隐藏Pred/GT标签</label>
    <label class="chk"><input type="checkbox" id="chkHideAI" checked> 隐藏AI/CLAP分数</label>
    <button class="primary" onclick="exportCSV()">导出 CSV</button>
    <button onclick="exportJSON()">导出 JSON</button>
    <button onclick="importJSON()">导入进度</button>
  </div>
</header>
<main>
  <div class="nav-bar">
    <div>
      <button onclick="go(-1)">← 上一条 (P)</button>
      <span id="idxText" style="margin:0 12px; font-size:13px; color:var(--muted);">0 / 0</span>
      <button onclick="go(1)">下一条 (N) →</button>
      <button onclick="goNextUnrated()" style="margin-left:8px;">跳到下一条未评</button>
    </div>
    <div style="font-size:12px; color:var(--muted);">快捷键：1~5 给综合分 | N/P 切题 | 评分自动保存到浏览器本地</div>
  </div>
  <div id="content"></div>
</main>
<script src="samples_data.js"></script>
<script>
const STORAGE_KEY = "guitar_sft_v5_human_ratings_v1";
let ratings = JSON.parse(localStorage.getItem(STORAGE_KEY) || "{}");
let filtered = [];
let curIdx = 0;
function saveRatings() { localStorage.setItem(STORAGE_KEY, JSON.stringify(ratings)); updateProgress(); }
function updateProgress() {
  const nTot = SAMPLES.length;
  const nDone = SAMPLES.filter(s => ratings[s.id] && ratings[s.id].overall).length;
  const avg = nDone ? (SAMPLES.reduce((acc, s) => acc + (ratings[s.id]?.overall || 0), 0) / nDone).toFixed(2) : "-";
  document.getElementById("progText").textContent = `已评分: ${nDone} / ${nTot} (${(100*nDone/Math.max(nTot,1)).toFixed(1)}%) | 当前人类均分: ${avg}`;
}
function applyFilter(keepId) {
  const ft = document.getElementById("fTask").value;
  const fs = document.getElementById("fSub").value;
  const fr = document.getElementById("fRated").value;
  filtered = SAMPLES.filter(s => {
    if (ft !== "all" && s.task !== ft) return false;
    if (fs !== "all" && (s.granularity || s.edit_tier) !== fs) return false;
    const isR = !!(ratings[s.id] && ratings[s.id].overall);
    if (fr === "unrated" && isR) return false;
    if (fr === "rated" && !isR) return false;
    if (fr === "fail" && s.lv2_ok) return false;
    return true;
  });
  if (keepId) { const pos = filtered.findIndex(x => x.id === keepId); curIdx = pos >= 0 ? pos : 0; } else curIdx = 0;
  render();
}
function setRate(id, field, val) {
  if (!ratings[id]) ratings[id] = {};
  ratings[id][field] = val;
  ratings[id].updated_at = new Date().toISOString();
  saveRatings(); render();
}
function go(delta) { if (!filtered.length) return; curIdx = Math.max(0, Math.min(filtered.length - 1, curIdx + delta)); render(); }
function goNextUnrated() {
  for (let i = curIdx + 1; i < filtered.length; i++) if (!(ratings[filtered[i].id]?.overall)) { curIdx = i; render(); return; }
  for (let i = 0; i <= curIdx; i++) if (!(ratings[filtered[i].id]?.overall)) { curIdx = i; render(); return; }
  alert("当前筛选列表已全部评分完毕！");
}
function esc(s) { return String(s || "").replace(/[&<>]/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;"}[c])); }
function renderScoreRow(id, label, field, cur) {
  let btns = [1,2,3,4,5].map(v => `<button class="${cur===v?'active':''}" onclick="setRate('${id}','${field}',${v})">${v}</button>`).join("");
  return `<div class="rate-row"><div class="rate-label">${label}</div><div class="score-btns">${btns}</div></div>`;
}
function render() {
  updateProgress();
  const box = document.getElementById("content");
  if (!filtered.length) { document.getElementById("idxText").textContent = "0 / 0"; box.innerHTML = `<div class="card">当前筛选条件下无样本。</div>`; return; }
  const s = filtered[curIdx];
  document.getElementById("idxText").textContent = `${curIdx + 1} / ${filtered.length} (${s.id})`;
  const r = ratings[s.id] || {};
  const blind = document.getElementById("chkBlind").checked;
  const hideAI = document.getElementById("chkHideAI").checked;
  const isMT = s.task === "multi_turn";
  const swapAB = blind && (s.id.split("").reduce((a,c)=>a+c.charCodeAt(0),0) % 2 === 1);
  let audioCards = isMT
    ? `<div class="audio-card"><h4><span>修改前音频 (BEFORE)</span></h4><audio controls preload="none" src="${s.prev_mp3 || ''}"></audio></div>`
    : `<div class="audio-card"><h4><span>干声 DI (DRY)</span></h4><audio controls preload="none" src="${s.dry_mp3 || ''}"></audio></div>`;
  const predCard = `<div class="audio-card"><h4><span>${blind ? (swapAB ? '候选 B' : '候选 A') : '模型输出 (SFT Pred)'}</span><span>${s.lv2_ok ? 'LV2 OK' : 'LV2 FAIL'}</span></h4>${s.pred_mp3 ? `<audio controls preload="none" src="${s.pred_mp3}"></audio>` : `<div style="color:var(--err);font-size:13px;padding:8px 0;">渲染失败: ${esc(s.reason)}</div>`}</div>`;
  const gtCard = `<div class="audio-card"><h4><span>${blind ? (swapAB ? '候选 A' : '候选 B') : '参考目标 (GT Ref)'}</span></h4><audio controls preload="none" src="${s.gt_mp3 || ''}"></audio></div>`;
  audioCards += swapAB ? (gtCard + predCard) : (predCard + gtCard);
  const aiHtml = hideAI ? `<details><summary>展开查看 AI 自动指标（DSP / CLAP / Astra 6.3 Judge）</summary>${renderAI(s)}</details>` : `<div style="margin-top:10px;">${renderAI(s)}</div>`;
  box.innerHTML = `<div class="card">
    <div class="badges">
      <span class="badge">${isMT ? '多轮编辑 Multi-Turn' : '单轮生成 Single-Turn'}</span>
      <span class="badge">${esc(s.granularity || s.edit_tier)}</span>
      <span class="badge">${esc(s.style_bucket)}</span>
      <span class="badge">${esc(s.instrument_family)}</span>
      <span class="badge ${s.lv2_ok ? 'ok' : 'err'}">${s.lv2_ok ? 'LV2 可执行通过' : 'LV2 失败: ' + esc(s.reason)}</span>
      ${r.overall ? `<span class="badge ok">已评: ${r.overall}★</span>` : ''}
    </div>
    <div class="prompt-box"><strong>${isMT ? '用户修改需求' : '用户音色需求'}：</strong>${esc(s.prompt)}</div>
    <div class="audio-grid">${audioCards}</div>
    <div class="rate-panel">
      ${renderScoreRow(s.id, isMT ? '修改方向准确 (1-5)' : '听感契合度 (1-5)', 'adherence', r.adherence)}
      ${renderScoreRow(s.id, isMT ? '未改部分稳定 (1-5)' : '音质可用性 (1-5)', 'quality', r.quality)}
      ${renderScoreRow(s.id, '综合评分 (1-5) ★', 'overall', r.overall)}
      <div class="rate-row"><div class="rate-label">人工备注 (可选)</div><textarea rows="2" placeholder="记录听感优缺点、可用于后续RL设计..." onchange="setRate('${s.id}','note',this.value)">${esc(r.note || '')}</textarea></div>
    </div>
    ${aiHtml}
    <details><summary>展开查看模型 &lt;think&gt; 思考过程 &amp; Python DSL（对比 GT DSL）</summary>
      <div class="cols-2">
        <div><div style="font-size:12px;color:var(--muted);margin-top:8px;">模型完整输出（&lt;think&gt; + DSL）</div><pre>${esc(s.model_output)}</pre></div>
        <div><div style="font-size:12px;color:var(--muted);margin-top:8px;">${isMT ? '修改前 Prev DSL + 参考 GT DSL' : '参考 GT Python DSL'}</div><pre>${isMT ? '# --- PREV ---\n' + esc(s.prev_dsl) + '\n\n# --- GT UPDATED ---\n' : ''}${esc(s.gt_dsl)}</pre></div>
      </div>
    </details></div>`;
}
function renderAI(s) {
  const c = s.clap || {}, a = s.astra_judge || {};
  return `<div class="metrics-grid">
    <span class="metric-pill">DSP Active MR-STFT: <b>${s.d_act ?? '-'}</b></span>
    <span class="metric-pill">DSP Tail MR-STFT: <b>${s.d_tail ?? '-'}</b></span>
    <span class="metric-pill">DSP Phys Dist: <b>${s.d_phys ?? '-'}</b></span>
    <span class="metric-pill">CLAP(Pred,GT): <b>${c.clap_pred_gt ?? '-'}</b> (vs Dry: ${c.clap_dry_gt ?? '-'})</span>
    <span class="metric-pill">Astra 6.3 综合: <b>${a.overall_score ?? '-'}</b> / 5 (${a.usable ? '可用' : '不可用'})</span>
    ${s.task==='single_turn' ? `<span class="metric-pill">Astra 契合:${a.prompt_adherence??'-'} 相似:${a.ref_similarity??'-'} 音质:${a.sound_quality??'-'}</span>` : `<span class="metric-pill">Astra 方向:${a.edit_direction_score??'-'} 保持:${a.preservation_score??'-'} 相似:${a.ref_similarity??'-'}</span>`}
  </div>${a.comment_zh ? `<div style="margin-top:8px;font-size:13px;color:#c8d0e5;"><b>Astra 6.3 听感点评：</b>${esc(a.comment_zh)}</div>` : ''}`;
}
function exportJSON() {
  const out = SAMPLES.map(s => ({ id: s.id, task: s.task, group: s.granularity || s.edit_tier, style_bucket: s.style_bucket, lv2_ok: s.lv2_ok, human: ratings[s.id] || null, clap: s.clap, astra_judge: s.astra_judge }));
  downloadBlob(JSON.stringify(out, null, 2), "human_eval_ratings_sft_v5.json", "application/json");
}
function exportCSV() {
  const cols = ["id","task","group","style_bucket","lv2_ok","human_adherence","human_quality","human_overall","human_note","clap_pred_gt","astra_overall","astra_usable"];
  const lines = [cols.join(",")];
  for (const s of SAMPLES) {
    const h = ratings[s.id] || {};
    const vals = [s.id, s.task, s.granularity||s.edit_tier, s.style_bucket, s.lv2_ok, h.adherence||"", h.quality||"", h.overall||"", (h.note||"").replace(/"/g,'""'), s.clap?.clap_pred_gt??"", s.astra_judge?.overall_score??"", s.astra_judge?.usable??""];
    lines.push(vals.map(v => `"${v}"`).join(","));
  }
  downloadBlob("\uFEFF" + lines.join("\n"), "human_eval_ratings_sft_v5.csv", "text/csv;charset=utf-8");
}
function importJSON() {
  const inp = document.createElement("input"); inp.type = "file"; inp.accept = ".json";
  inp.onchange = e => { const f = e.target.files[0]; if (!f) return; const rd = new FileReader(); rd.onload = () => { for (const x of JSON.parse(rd.result)) if (x.id && x.human) ratings[x.id] = x.human; saveRatings(); render(); alert("导入成功！"); }; rd.readAsText(f); };
  inp.click();
}
function downloadBlob(text, name, mime) { const a = document.createElement("a"); a.href = URL.createObjectURL(new Blob([text], {type: mime})); a.download = name; a.click(); }
document.getElementById("fTask").onchange = () => applyFilter();
document.getElementById("fSub").onchange = () => applyFilter();
document.getElementById("fRated").onchange = () => applyFilter();
document.getElementById("chkBlind").onchange = () => render();
document.getElementById("chkHideAI").onchange = () => render();
document.addEventListener("keydown", e => {
  if (e.target.tagName === "TEXTAREA" || e.target.tagName === "INPUT") return;
  if (e.key === "n" || e.key === "N" || e.key === "ArrowRight") go(1);
  if (e.key === "p" || e.key === "P" || e.key === "ArrowLeft") go(-1);
  if (["1","2","3","4","5"].includes(e.key) && filtered[curIdx]) setRate(filtered[curIdx].id, "overall", Number(e.key));
});
applyFilter();
</script>
</body>
</html>
'''


def _mean(vals):
    v = [float(x) for x in vals if x is not None]
    return round(float(np.mean(v)), 4) if v else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preds-jsonl", default="/data/local/guitar_oia_train/checkpoints/eval_sft_sp.preds.jsonl")
    ap.add_argument("--raw-v5", default="/data/local/guitar_oia_train/dataset/raw_v5")
    ap.add_argument("--clap-dir", default=str(CLAP_DIR))
    ap.add_argument("--out-dir", default="/data/local/guitar_oia_train/checkpoints/human_eval_sft_v5_sp")
    ap.add_argument("--out-json", default="/data/local/guitar_oia_train/checkpoints/eval_sft_sp_clap.json")
    ap.add_argument("--render-workers", type=int, default=16)
    ap.add_argument("--astra-workers", type=int, default=10)
    ap.add_argument("--skip-new-astra", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    out_dir = Path(args.out_dir)
    audio_dir = out_dir / "audio"
    strip_dir = out_dir / "judge_strips"
    audio_dir.mkdir(parents=True, exist_ok=True)
    strip_dir.mkdir(parents=True, exist_ok=True)

    raw_dir = Path(args.raw_v5)
    raw_by_id: Dict[str, Dict[str, Any]] = {}
    for l in (raw_dir / "test_single_turn.jsonl").read_text(encoding="utf-8").splitlines():
        if l.strip():
            r = json.loads(l); raw_by_id[r["sample_id"]] = r
    for l in (raw_dir / "test_multi_turn.jsonl").read_text(encoding="utf-8").splitlines():
        if l.strip():
            r = json.loads(l); raw_by_id[r["pair_id"]] = r

    preds = [json.loads(l) for l in Path(args.preds_jsonl).read_text(encoding="utf-8").splitlines() if l.strip()]
    pred_by_id = {p["id"]: p for p in preds}

    print(f"=== [1/4] Rendering & encoding audio for {len(preds)} Test samples ({args.render_workers} CPU workers) ===", flush=True)
    jobs = [(p, raw_by_id[p["id"]], str(audio_dir), str(strip_dir)) for p in preds if p["id"] in raw_by_id]
    with ProcessPoolExecutor(max_workers=args.render_workers, initializer=_init_render_worker) as pool:
        rendered = list(pool.map(_render_sample_job, jobs, chunksize=4))
    print(f"Rendered {len(rendered)} samples (LV2 ok={sum(1 for x in rendered if x['lv2_ok'])}) in {time.time()-t0:.1f}s", flush=True)

    print("=== [2/4] Computing LAION CLAP Audio Similarity Scores ===", flush=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    clap_scores = compute_clap_scores(rendered, Path(args.clap_dir), device=device)

    print("=== [3/4] Running gpt-6.3-astra Multimodal Audio LLM-as-a-Judge ===", flush=True)
    astra_ckpt = out_dir / "astra_judge_ckpt.jsonl"
    if args.skip_new_astra:
        astra_scores = {}
        if astra_ckpt.exists():
            for l in astra_ckpt.read_text(encoding="utf-8").splitlines():
                if l.strip():
                    try: o = json.loads(l); astra_scores[o["id"]] = o
                    except Exception: pass
        print(f"Loaded {len(astra_scores)} existing Astra 6.3 judge records (skipping new API calls)", flush=True)
    else:
        astra_scores = run_astra_judge_all(rendered, raw_by_id, pred_by_id, astra_ckpt, workers=args.astra_workers)

    print("=== [4/4] Aggregating metrics & building Human Evaluation Bundle ===", flush=True)
    s_clap, s_dry, s_gain = [], [], []
    m_clap_p, m_clap_c, m_closer = [], [], []
    s_ast_all, s_ast_adh, s_ast_ref, s_ast_qual, s_ast_use, s_l4_ex = [], [], [], [], [], []
    m_ast_all, m_ast_dir, m_ast_pres, m_ast_ref, m_ast_use = [], [], [], [], []
    by_gran = defaultdict(lambda: {"clap": [], "overall": [], "adh": [], "ref": [], "qual": [], "usable": []})
    by_tier = defaultdict(lambda: {"clap_gain": [], "closer": [], "overall": [], "dir": [], "pres": [], "usable": []})

    bundle_samples = []
    for it in rendered:
        sid = it["id"]
        raw = raw_by_id[sid]
        pred = pred_by_id[sid]
        cs = clap_scores.get(sid, {})
        aj = astra_scores.get(sid, {})
        is_mt = it["task"] == "multi_turn"

        if not is_mt:
            g = raw.get("granularity", "unknown")
            if "clap_pred_gt" in cs:
                s_clap.append(cs["clap_pred_gt"]); s_dry.append(cs["clap_dry_gt"]); s_gain.append(cs["clap_gain_over_dry"])
                by_gran[g]["clap"].append(cs["clap_pred_gt"])
            if "overall_score" in aj:
                s_ast_all.append(aj["overall_score"])
                s_ast_adh.append(aj.get("prompt_adherence"))
                s_ast_ref.append(aj.get("ref_similarity"))
                s_ast_qual.append(aj.get("sound_quality"))
                s_ast_use.append(1.0 if aj.get("usable") else 0.0)
                by_gran[g]["overall"].append(aj["overall_score"])
                by_gran[g]["adh"].append(aj.get("prompt_adherence"))
                by_gran[g]["ref"].append(aj.get("ref_similarity"))
                by_gran[g]["qual"].append(aj.get("sound_quality"))
                by_gran[g]["usable"].append(1.0 if aj.get("usable") else 0.0)
                if g == "L4_negative_exclusion" and "exclusion_respected" in aj:
                    s_l4_ex.append(1.0 if aj["exclusion_respected"] else 0.0)
        else:
            tr = raw.get("edit_tier", "unknown")
            if "clap_pred_gt" in cs:
                m_clap_p.append(cs["clap_prev_gt"]); m_clap_c.append(cs["clap_pred_gt"])
                m_closer.append(1.0 if cs.get("clap_closer_to_gt") else 0.0)
                by_tier[tr]["clap_gain"].append(cs.get("clap_delta_gain"))
                by_tier[tr]["closer"].append(1.0 if cs.get("clap_closer_to_gt") else 0.0)
            if "overall_score" in aj:
                m_ast_all.append(aj["overall_score"])
                m_ast_dir.append(aj.get("edit_direction_score"))
                m_ast_pres.append(aj.get("preservation_score"))
                m_ast_ref.append(aj.get("ref_similarity"))
                m_ast_use.append(1.0 if aj.get("usable") else 0.0)
                by_tier[tr]["overall"].append(aj["overall_score"])
                by_tier[tr]["dir"].append(aj.get("edit_direction_score"))
                by_tier[tr]["pres"].append(aj.get("preservation_score"))
                by_tier[tr]["usable"].append(1.0 if aj.get("usable") else 0.0)

        bundle_samples.append({
            "id": sid,
            "task": it["task"],
            "granularity": raw.get("granularity", ""),
            "edit_tier": raw.get("edit_tier", ""),
            "style_bucket": raw.get("style_bucket", ""),
            "instrument_family": raw.get("instrument_family", ""),
            "prompt": raw["user_followup"] if is_mt else raw["user_prompt"],
            "lv2_ok": it["lv2_ok"],
            "reason": pred.get("reason", ""),
            "d_act": pred.get("d_act"),
            "d_tail": pred.get("d_tail"),
            "d_phys": pred.get("d_phys"),
            "phi": pred.get("phi"),
            "dry_mp3": it.get("dry_mp3"),
            "prev_mp3": it.get("prev_mp3"),
            "pred_mp3": it.get("pred_mp3"),
            "gt_mp3": it.get("gt_mp3"),
            "model_output": pred.get("output", ""),
            "prev_dsl": board_json_to_sp_dsl(raw["prev_pedalboard_json"]) if is_mt else "",
            "gt_dsl": board_json_to_sp_dsl(raw["updated_pedalboard_json"] if is_mt else raw["target_pedalboard_json"]),
            "clap": cs,
            "astra_judge": aj,
        })

    report = {
        "evaluated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "elapsed_sec": round(time.time() - t0, 1),
        "clap_model": str(args.clap_dir),
        "astra_judge_model": ASTRA_MODEL,
        "single_turn": {
            "n_total": sum(1 for x in rendered if x["task"] == "single_turn"),
            "n_lv2_ok": len(s_clap),
            "clap_audio_sim_pred_gt": _mean(s_clap),
            "clap_audio_sim_dry_gt": _mean(s_dry),
            "clap_gain_over_dry": _mean(s_gain),
            "astra_overall_1to5": _mean(s_ast_all),
            "astra_prompt_adherence_1to5": _mean(s_ast_adh),
            "astra_ref_similarity_1to5": _mean(s_ast_ref),
            "astra_sound_quality_1to5": _mean(s_ast_qual),
            "astra_usable_pct": round(100 * float(np.mean(s_ast_use)), 2) if s_ast_use else None,
            "astra_l4_exclusion_respected_pct": round(100 * float(np.mean(s_l4_ex)), 2) if s_l4_ex else None,
            "by_granularity": {
                g: {
                    "n": len(v["overall"]),
                    "clap_pred_gt": _mean(v["clap"]),
                    "astra_overall": _mean(v["overall"]),
                    "astra_adherence": _mean(v["adh"]),
                    "astra_ref_sim": _mean(v["ref"]),
                    "astra_quality": _mean(v["qual"]),
                    "astra_usable_pct": round(100 * float(np.mean(v["usable"])), 2) if v["usable"] else None,
                }
                for g, v in sorted(by_gran.items())
            },
        },
        "multi_turn": {
            "n_total": sum(1 for x in rendered if x["task"] == "multi_turn"),
            "n_lv2_ok": len(m_clap_c),
            "clap_audio_sim_prev_gt": _mean(m_clap_p),
            "clap_audio_sim_pred_gt": _mean(m_clap_c),
            "clap_closer_to_gt_pct": round(100 * float(np.mean(m_closer)), 2) if m_closer else None,
            "astra_overall_1to5": _mean(m_ast_all),
            "astra_edit_direction_1to5": _mean(m_ast_dir),
            "astra_preservation_1to5": _mean(m_ast_pres),
            "astra_ref_similarity_1to5": _mean(m_ast_ref),
            "astra_usable_pct": round(100 * float(np.mean(m_ast_use)), 2) if m_ast_use else None,
            "by_edit_tier": {
                t: {
                    "n": len(v["overall"]),
                    "clap_delta_gain": _mean(v["clap_gain"]),
                    "clap_closer_pct": round(100 * float(np.mean(v["closer"])), 2) if v["closer"] else None,
                    "astra_overall": _mean(v["overall"]),
                    "astra_direction": _mean(v["dir"]),
                    "astra_preservation": _mean(v["pres"]),
                    "astra_usable_pct": round(100 * float(np.mean(v["usable"])), 2) if v["usable"] else None,
                }
                for t, v in sorted(by_tier.items())
            },
        },
    }

    Path(args.out_json).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "eval_full_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    with open(out_dir / "all_test_samples.jsonl", "w", encoding="utf-8") as f:
        for row in bundle_samples:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    (out_dir / "samples_data.js").write_text("const SAMPLES = " + json.dumps(bundle_samples, ensure_ascii=False) + ";\n", encoding="utf-8")
    (out_dir / "index.html").write_text(HUMAN_HTML, encoding="utf-8")

    print("\n================ CLAP + ASTRA 6.3 JUDGE SUMMARY ================")
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
    print(f"Human Evaluation Bundle READY -> {out_dir}/index.html (n={len(bundle_samples)})", flush=True)


if __name__ == "__main__":
    main()
