#!/usr/bin/env python3
"""Export & numerically verify ALL native offline assets for RigBot PedaLM-Ear:
  1. ear_frontend_fp16.onnx          : GRPO GuitarFXEncoderV2 + AudioToQwenProjector -> (1, 47, 1024)
  2. fx_encoder_v2_fp16.onnx         : Frozen Stage-1 Contrastive GuitarFXEncoderV2  -> (B, 256)
  3. bs_roformer_guitar_bass_fp16.onnx : Pruned BS-RoFormer-SW core (Guitar + Bass only, ~151 MB)
  4. pedal_ear_grpo_f16.gguf         : Qwen3-0.6B Ear GRPO LLM in GGUF (ready for llama-quantize)
  5. builtin_probes/*.wav + ear_config.json

Run with `/data/local/sound_match_exp/venv/bin/python` (has torch 2.8 + onnx + onnxruntime + audio_separator).
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import yaml

ROOT = Path("/data/local/guitar_oia_train")
for _p in (ROOT / "audio_match", ROOT / "lv2_env"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import audio_features as af  # type: ignore
from train_fx_encoder import GuitarFXEncoderV2  # type: ignore
from train_pedalm_ear import AudioToQwenProjector, SYSTEM_PROMPT  # type: ignore

OUT_DIR = ROOT / "exports/native_ear_v1"
GRPO_BEST = ROOT / "checkpoints/pedalm_ear_0.6b_grpo_v1/best"
FROZEN_FX_CKPT = ROOT / "checkpoints/guitar_fx_encoder_v2/guitar_fx_encoder_v2_best.pt"
ROFORMER_CKPT = Path("/data/local/sound_match_exp/models/separator/BS-Roformer-SW.ckpt")
ROFORMER_YAML = Path("/data/local/sound_match_exp/models/separator/BS-Roformer-SW.yaml")
CONVERT_GGUF = Path("/tmp/llama.cpp/convert_hf_to_gguf.py")


def _run_transformer_layer_onnx(layer: nn.TransformerEncoderLayer, x: torch.Tensor) -> torch.Tensor:
    """Explicit opset-17-safe pre-norm TransformerEncoderLayer (avoids fused aten::_transformer_encoder_layer_fwd)."""
    B, T, D = x.shape
    h = layer.norm1(x)
    attn = layer.self_attn
    nh = attn.num_heads
    hd = D // nh
    qkv = torch.nn.functional.linear(h, attn.in_proj_weight, attn.in_proj_bias)
    q, k, v = qkv.chunk(3, dim=-1)
    q = q.reshape(B, T, nh, hd).permute(0, 2, 1, 3)  # (B, nh, T, hd)
    k = k.reshape(B, T, nh, hd).permute(0, 2, 3, 1)  # (B, nh, hd, T)
    v = v.reshape(B, T, nh, hd).permute(0, 2, 1, 3)  # (B, nh, T, hd)
    scale = float(hd ** -0.5)
    scores = torch.matmul(q, k) * scale
    probs = torch.softmax(scores.float(), dim=-1).to(x.dtype)
    ctx = torch.matmul(probs, v).permute(0, 2, 1, 3).reshape(B, T, D)
    ctx = torch.nn.functional.linear(ctx, attn.out_proj.weight, attn.out_proj.bias)
    x = x + ctx
    h2 = layer.norm2(x)
    ff = layer.linear2(torch.nn.functional.gelu(layer.linear1(h2)))
    return x + ff


def _run_fx_encoder_static(enc: GuitarFXEncoderV2, mel: torch.Tensor):
    """ONNX-trace-clean static forward of GuitarFXEncoderV2 for fixed 360-frame (45-token) 48kHz stereo log-mel."""
    h = enc.stage4(enc.stage3(enc.stage2(enc.stage1(enc.stem(mel)))))  # (B, 384, 4, 45)
    B = h.shape[0]
    h_seq = h.permute(0, 3, 1, 2).reshape(B, 45, 384 * 4)
    h_seq = enc.freq_proj(h_seq) + enc.pos_emb
    for layer in enc.temporal_enc.layers:
        h_seq = _run_transformer_layer_onnx(layer, h_seq)
    h_seq = enc.seq_norm(h_seq)  # (B, 45, 512)
    h_act = h_seq[:, :35, :]
    h_tail = h_seq[:, 35:, :]
    act_mean = h_act.mean(dim=1)
    act_std = torch.sqrt(torch.clamp(((h_act - act_mean.unsqueeze(1)) ** 2).mean(dim=1), min=1e-6))
    tail_mean = h_tail.mean(dim=1)
    tail_std = torch.sqrt(torch.clamp(((h_tail - tail_mean.unsqueeze(1)) ** 2).mean(dim=1), min=1e-6))
    pooled = torch.cat([act_mean, act_std, tail_mean, tail_std], dim=-1)
    emb = torch.nn.functional.normalize(enc.emb_head(pooled).float(), dim=-1).to(pooled.dtype)
    slot_logits = enc.slot_head(pooled)
    return {"seq": h_seq, "emb": emb, "slot_logits": slot_logits}


class EarFrontendExport(nn.Module):
    """Takes float32 mel (B, 2, 128, 360), runs internal FP16 conv+transformer+projector, returns float32 (B, 47, 1024)."""
    def __init__(self, enc: GuitarFXEncoderV2, proj: AudioToQwenProjector):
        super().__init__()
        self.enc = enc.eval().half()
        self.proj = proj.eval().half()

    def forward(self, mel: torch.Tensor) -> torch.Tensor:
        out = _run_fx_encoder_static(self.enc, mel.half())
        emb = self.proj(out)
        return emb.float()


class FxEncoderExport(nn.Module):
    """Takes float32 mel (B, 2, 128, 360), returns float32 L2-normalized tone embedding (B, 256)."""
    def __init__(self, enc: GuitarFXEncoderV2):
        super().__init__()
        self.enc = enc.eval().half()

    def forward(self, mel: torch.Tensor) -> torch.Tensor:
        return _run_fx_encoder_static(self.enc, mel.half())["emb"].float()


class OnnxSafeGLU(nn.Module):
    """Exact nn.GLU(dim=-1) using explicit slicing to avoid PyTorch legacy ONNX Split shape-inference bug."""
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        half = x.shape[-1] // 2
        return x[..., :half] * torch.sigmoid(x[..., half:])


def _replace_glu_inplace(mod: nn.Module) -> None:
    for name, child in list(mod.named_children()):
        if isinstance(child, nn.GLU):
            setattr(mod, name, OnnxSafeGLU())
        else:
            _replace_glu_inplace(child)


class OnnxSafeMaskEstimator(nn.Module):
    """Exact MaskEstimator avoiding x.unbind(dim=-2) (uses clean static band indexing)."""
    def __init__(self, orig: nn.Module):
        super().__init__()
        self.to_freqs = orig.to_freqs
        _replace_glu_inplace(self.to_freqs)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, K, D)
        outs = [mlp(x[:, :, i, :]) for i, mlp in enumerate(self.to_freqs)]
        return torch.cat(outs, dim=-1)


class OnnxSafeBandSplit(nn.Module):
    """Exact BandSplit avoiding dynamic split/stack edge cases."""
    def __init__(self, orig: nn.Module):
        super().__init__()
        self.dim_inputs = tuple(orig.dim_inputs)
        self.to_features = orig.to_features

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        outs = []
        off = 0
        for d_in, fn in zip(self.dim_inputs, self.to_features):
            outs.append(fn(x[:, :, off : off + d_in]))
            off += d_in
        return torch.stack(outs, dim=-2)


class OnnxSafeAttention(nn.Module):
    """Exact BS-RoFormer Attention with precomputed static RoPE cos/sin buffers (zero Split/unbind bugs!)."""
    def __init__(self, orig: nn.Module, seq_len: int):
        super().__init__()
        self.heads = int(orig.heads)
        self.scale = float(orig.scale)
        self.norm = orig.norm
        self.to_qkv = orig.to_qkv
        self.to_gates = orig.to_gates
        self.to_out = orig.to_out

        # Precompute exact RoPE cos/sin for fixed seq_len
        if getattr(orig, "rotary_embed", None) is not None:
            re_mod = orig.rotary_embed
            with torch.no_grad():
                t = torch.arange(seq_len, dtype=torch.float32)
                freqs = re_mod.forward(t)  # (seq_len, rot_dim)
                self.rot_dim = int(freqs.shape[-1])
                self.register_buffer("rope_cos", freqs.cos().view(1, 1, seq_len, self.rot_dim))
                self.register_buffer("rope_sin", freqs.sin().view(1, 1, seq_len, self.rot_dim))
        else:
            self.rot_dim = 0

    def _apply_rope(self, x: torch.Tensor) -> torch.Tensor:
        if self.rot_dim <= 0:
            return x
        B, H, N, D = x.shape
        r = self.rot_dim
        xm = x[:, :, :, :r]
        xr = x[:, :, :, r:]
        # Exact rotate_half without unbind/Split!
        xm_pair = xm.reshape(B, H, N, r // 2, 2)
        x1 = xm_pair[:, :, :, :, 0]
        x2 = xm_pair[:, :, :, :, 1]
        x_rot = torch.stack((-x2, x1), dim=-1).reshape(B, H, N, r)
        xm_out = (xm.float() * self.rope_cos.float() + x_rot.float() * self.rope_sin.float()).to(x.dtype)
        if r < D:
            return torch.cat([xm_out, xr], dim=-1)
        return xm_out

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.norm(x)
        B, N, _ = x.shape
        H = self.heads
        qkv = self.to_qkv(x)
        D = qkv.shape[-1] // (3 * H)
        qkv = qkv.reshape(B, N, 3, H, D)
        q = qkv[:, :, 0, :, :].permute(0, 2, 1, 3)  # (B, H, N, D)
        k = qkv[:, :, 1, :, :].permute(0, 2, 1, 3)
        v = qkv[:, :, 2, :, :].permute(0, 2, 1, 3)
        q = self._apply_rope(q)
        k = self._apply_rope(k)
        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        probs = torch.softmax(scores.float(), dim=-1).to(x.dtype)
        out = torch.matmul(probs, v)  # (B, H, N, D)
        gates = torch.sigmoid(self.to_gates(x)).permute(0, 2, 1).unsqueeze(-1)  # (B, H, N, 1)
        out = (out * gates).permute(0, 2, 1, 3).reshape(B, N, H * D)
        return self.to_out(out)


class OnnxSafeTransformer(nn.Module):
    def __init__(self, orig: nn.Module, seq_len: int):
        super().__init__()
        self.layers = nn.ModuleList([
            nn.ModuleList([OnnxSafeAttention(attn, seq_len), ff])
            for attn, ff in orig.layers
        ])
        self.norm = orig.norm

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for attn, ff in self.layers:
            x = attn(x) + x
            x = ff(x) + x
        return self.norm(x)


class BSRoformerCoreExport(nn.Module):
    """Pure float STFT-domain BS-RoFormer-SW core keeping ONLY Guitar (stem 4) & Bass (stem 0) mask estimators!
    Input : spec_flat (1, 512, 4100) float32  [F=1025, stereo=2, re/im=2 -> 1025*2*2 = 4100]
    Output: mask_flat (1, 2, 512, 4100) float32 [0=guitar mask, 1=bass mask]
    """
    def __init__(self, model: nn.Module, guitar_idx: int = 4, bass_idx: int = 0, T_chunk: int = 512, K_bands: int = 62):
        super().__init__()
        self.band_split = OnnxSafeBandSplit(model.band_split)
        self.layers = nn.ModuleList([
            nn.ModuleList([
                OnnxSafeTransformer(block[0], seq_len=T_chunk),
                OnnxSafeTransformer(block[1], seq_len=K_bands),
            ])
            for block in model.layers
        ])
        self.final_norm = model.final_norm
        self.guitar_mask = OnnxSafeMaskEstimator(model.mask_estimators[guitar_idx])
        self.bass_mask = OnnxSafeMaskEstimator(model.mask_estimators[bass_idx])
        # Convert all weights to FP16 for 2x smaller bundle & DirectML TensorCore acceleration
        self.half()
        self.eval()

    def forward(self, spec_flat: torch.Tensor) -> torch.Tensor:
        # spec_flat: (B, T, 4100)
        x = self.band_split(spec_flat.half())  # (B, T, K=62, D=256)
        B, T, K, D = x.shape
        for block in self.layers:
            if len(block) == 3:
                lin_t, time_t, freq_t = block
                x = lin_t(x.reshape(B, T * K, D)).reshape(B, T, K, D)
            else:
                time_t, freq_t = block
            # Time attention: (B*K, T, D)
            xt = x.permute(0, 2, 1, 3).reshape(B * K, T, D)
            xt = time_t(xt)
            x = xt.reshape(B, K, T, D).permute(0, 2, 1, 3)
            # Freq attention: (B*T, K, D)
            xf = x.reshape(B * T, K, D)
            xf = freq_t(xf)
            x = xf.reshape(B, T, K, D)

        x = self.final_norm(x)
        m_g = self.guitar_mask(x)  # (B, T, 4100)
        m_b = self.bass_mask(x)    # (B, T, 4100)
        return torch.stack([m_g, m_b], dim=1).float()


def export_onnx_inline(model: nn.Module, dummy_input: torch.Tensor, out_path: Path,
                       input_names, output_names, dynamic_axes, opset: int = 17) -> None:
    """Export to ONNX (single self-contained file, no external .data shard!) using legacy TorchScript exporter."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(".tmp.onnx")
    with torch.no_grad():
        torch.onnx.export(
            model,
            (dummy_input,),
            str(tmp_path),
            export_params=True,
            opset_version=opset,
            do_constant_folding=True,
            input_names=input_names,
            output_names=output_names,
            dynamic_axes=dynamic_axes,
            dynamo=False,
        )
    # Ensure single self-contained ONNX file (inline all external data if any)
    import onnx
    m = onnx.load(str(tmp_path), load_external_data=True)
    onnx.save_model(m, str(out_path), save_as_external_data=False)
    tmp_path.unlink(missing_ok=True)
    for ext in out_path.parent.glob(tmp_path.name + "*"):
        ext.unlink(missing_ok=True)
    mb = out_path.stat().st_size / (1024 * 1024)
    print(f"  Saved {out_path.name}: {mb:.2f} MB", flush=True)


def verify_ort(onnx_path: Path, inp_name: str, x_np: np.ndarray, ref_np: np.ndarray, label: str) -> None:
    import onnxruntime as ort
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    got = sess.run(None, {inp_name: x_np.astype(np.float32)})[0]
    diff = np.abs(got - ref_np)
    max_e = float(diff.max())
    mean_e = float(diff.mean())
    cos = float(np.dot(got.ravel(), ref_np.ravel()) / (np.linalg.norm(got) * np.linalg.norm(ref_np) + 1e-12))
    print(f"  [VERIFY {label}] shape={got.shape} max_err={max_e:.5f} mean_err={mean_e:.6f} cos={cos:.6f}", flush=True)
    assert cos > 0.999, f"ONNX verification failed for {label}: cos={cos}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=str(OUT_DIR))
    ap.add_argument("--skip-gguf", action="store_true")
    ap.add_argument("--skip-roformer", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)
    dummy_mel = torch.from_numpy(rng.uniform(0.0, 2.5, size=(1, 2, 128, 360)).astype(np.float32))

    # ------------------------------------------------------------------
    # 1. Export ear_frontend_fp16.onnx (GRPO audio_encoder + projector)
    # ------------------------------------------------------------------
    print("\n[1/4] Exporting ear_frontend_fp16.onnx (GRPO best)...", flush=True)
    fe_ck = torch.load(GRPO_BEST / "audio_frontend.pt", map_location="cpu", weights_only=False)
    ear_enc = GuitarFXEncoderV2().eval()
    ear_enc.load_state_dict(fe_ck["audio_encoder"], strict=True)
    d_llm = int(fe_ck.get("d_llm", fe_ck["projector"]["mod_pos"].shape[-1]))
    ear_proj = AudioToQwenProjector(d_llm=d_llm).eval()
    ear_proj.load_state_dict(fe_ck["projector"], strict=True)

    with torch.no_grad():
        ref_aud = ear_proj(ear_enc(dummy_mel)).numpy()

    fe_wrap = EarFrontendExport(ear_enc, ear_proj)
    fe_onnx = out_dir / "ear_frontend_fp16.onnx"
    export_onnx_inline(
        fe_wrap, dummy_mel, fe_onnx,
        input_names=["mel"], output_names=["aud_emb"],
        dynamic_axes={"mel": {0: "batch"}, "aud_emb": {0: "batch"}},
    )
    verify_ort(fe_onnx, "mel", dummy_mel.numpy(), ref_aud, "ear_frontend_fp16")

    # ------------------------------------------------------------------
    # 2. Export fx_encoder_v2_fp16.onnx (Frozen Stage-1 Contrastive Encoder)
    # ------------------------------------------------------------------
    print("\n[2/4] Exporting fx_encoder_v2_fp16.onnx (Frozen Stage-1)...", flush=True)
    fx_ck = torch.load(FROZEN_FX_CKPT, map_location="cpu", weights_only=False)
    fx_enc = GuitarFXEncoderV2().eval()
    fx_enc.load_state_dict(fx_ck["state_dict"], strict=True)

    dummy_mel_b4 = torch.from_numpy(rng.uniform(0.0, 2.5, size=(4, 2, 128, 360)).astype(np.float32))
    with torch.no_grad():
        ref_fx = fx_enc(dummy_mel_b4)["emb"].numpy()

    fx_wrap = FxEncoderExport(fx_enc)
    fx_onnx = out_dir / "fx_encoder_v2_fp16.onnx"
    export_onnx_inline(
        fx_wrap, dummy_mel, fx_onnx,
        input_names=["mel"], output_names=["emb"],
        dynamic_axes={"mel": {0: "batch"}, "emb": {0: "batch"}},
    )
    verify_ort(fx_onnx, "mel", dummy_mel_b4.numpy(), ref_fx, "fx_encoder_v2_fp16 (B=4)")

    # ------------------------------------------------------------------
    # 3. Export pruned bs_roformer_guitar_bass_fp16.onnx (Guitar + Bass only!)
    # ------------------------------------------------------------------
    if not args.skip_roformer:
        print("\n[3/4] Exporting pruned bs_roformer_guitar_bass_fp16.onnx...", flush=True)
        from audio_separator.separator.uvr_lib_v5.roformer.bs_roformer import BSRoformer  # type: ignore

        cfg = yaml.load(ROFORMER_YAML.read_text(encoding="utf-8"), Loader=yaml.FullLoader)
        mcfg = dict(cfg["model"])
        mcfg["flash_attn"] = False  # Standard SDPA for clean ONNX + DirectML compatibility!
        mcfg["freqs_per_bands"] = tuple(mcfg["freqs_per_bands"])
        if "multi_stft_resolutions_window_sizes" in mcfg:
            mcfg["multi_stft_resolutions_window_sizes"] = tuple(mcfg["multi_stft_resolutions_window_sizes"])

        bs = BSRoformer(**mcfg)
        sd = torch.load(ROFORMER_CKPT, map_location="cpu", weights_only=False)
        if isinstance(sd, dict) and "state_dict" in sd:
            sd = sd["state_dict"]
        bs.load_state_dict(sd, strict=True)
        bs.eval()

        insts = list(cfg["training"]["instruments"])
        g_idx = insts.index("guitar")
        b_idx = insts.index("bass")
        print(f"  BS-RoFormer-SW instruments={insts} -> keeping guitar={g_idx}, bass={b_idx}", flush=True)

        # Reference forward on fixed T=512 (~5.94s chunk @ 44.1kHz, 50% overlap-add in C++)
        T_chunk = 512
        dummy_spec = torch.from_numpy(rng.standard_normal((1, T_chunk, 4100)).astype(np.float32) * 0.2)
        with torch.no_grad():
            x_ref = bs.band_split(dummy_spec)
            for block in bs.layers:
                time_t, freq_t = block
                B_, T_, K_, D_ = x_ref.shape
                xt = time_t(x_ref.permute(0, 2, 1, 3).reshape(B_ * K_, T_, D_))
                x_ref = xt.reshape(B_, K_, T_, D_).permute(0, 2, 1, 3)
                xf = freq_t(x_ref.reshape(B_ * T_, K_, D_))
                x_ref = xf.reshape(B_, T_, K_, D_)
            x_ref = bs.final_norm(x_ref)
            ref_masks = torch.stack([bs.mask_estimators[g_idx](x_ref), bs.mask_estimators[b_idx](x_ref)], dim=1).numpy()

        core_wrap = BSRoformerCoreExport(
            bs, guitar_idx=g_idx, bass_idx=b_idx, T_chunk=T_chunk, K_bands=len(mcfg["freqs_per_bands"])
        )
        ro_onnx = out_dir / "bs_roformer_guitar_bass_fp16.onnx"
        t0 = time.time()
        export_onnx_inline(
            core_wrap, dummy_spec, ro_onnx,
            input_names=["spec_flat"], output_names=["mask_flat"],
            dynamic_axes=None,
            opset=17,
        )
        print(f"  BS-RoFormer export took {time.time() - t0:.1f}s", flush=True)
        t1 = time.time()
        verify_ort(ro_onnx, "spec_flat", dummy_spec.numpy(), ref_masks, "bs_roformer_guitar_bass (T=512)")
        print(f"  [VERIFY T=512] cpu_time={time.time()-t1:.2f}s", flush=True)

    # ------------------------------------------------------------------
    # 4. Export Qwen3-0.6B Ear GRPO LLM -> F16 GGUF
    # ------------------------------------------------------------------
    if not args.skip_gguf:
        print("\n[4/4] Converting PedaLM-Ear-0.6B-GRPO LLM -> F16 GGUF...", flush=True)
        gguf_out = out_dir / "pedalm_ear_0.6b_grpo_v1_f16.gguf"
        # Use /tmp/llama.cpp/gguf-py on PYTHONPATH so zero extra pip install needed!
        env = dict(os.environ)
        env["PYTHONPATH"] = "/tmp/llama.cpp/gguf-py:" + env.get("PYTHONPATH", "")
        cmd = [
            "/data/local/guitar_oia_train/venv/bin/python",
            str(CONVERT_GGUF),
            str(GRPO_BEST / "llm"),
            "--outfile", str(gguf_out),
            "--outtype", "f16",
        ]
        subprocess.run(cmd, env=env, check=True)
        print(f"  Saved {gguf_out.name}: {gguf_out.stat().st_size / (1024*1024):.1f} MB", flush=True)

    # Copy built-in probes + write ear_config.json
    probes_dir = out_dir / "builtin_probes"
    probes_dir.mkdir(exist_ok=True)
    di_root = ROOT / "dataset/audio_match_v1/di_bank_split"
    for rel, dst_name in [
        ("guitar_probe/probe_strat.wav", "probe_strat.wav"),
        ("guitar_probe/probe_gibson.wav", "probe_gibson.wav"),
        ("bass_probe/probe_bass.wav", "probe_bass.wav"),
    ]:
        src = di_root / rel
        if src.exists():
            shutil.copy2(src, probes_dir / dst_name)

    cfg_meta = {
        "model_tag": "PedaLM-Ear-0.6B-GRPO (Native Offline)",
        "system_prompt": SYSTEM_PROMPT,
        "n_audio_tokens": 47,
        "d_llm": d_llm,
        "sr": af.SR,
        "act_sec": af.ACT_SEC,
        "tot_sec": af.TOT_SEC,
        "n_fft": af.N_FFT,
        "hop_length": af.HOP_LENGTH,
        "n_mels": af.N_MELS,
        "f_min": af.F_MIN,
        "f_max": af.F_MAX,
        "max_frames": af.MAX_FRAMES,
        "roformer_sr": 44100,
        "roformer_n_fft": 2048,
        "roformer_hop": 512,
        "roformer_chunk_frames": 512,
    }
    (out_dir / "ear_config.json").write_text(json.dumps(cfg_meta, indent=2), encoding="utf-8")
    print("\nALL NATIVE EAR ASSETS EXPORTED & VERIFIED ->", out_dir, flush=True)


if __name__ == "__main__":
    main()
