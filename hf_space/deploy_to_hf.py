#!/usr/bin/env python3
"""
Package and deploy pedaLM to Hugging Face Hub (Model Weights + LV2 Runtime Assets + Docker Space).

Usage examples:
  # 1. On the Linux GPU server: package compact inference-only model + 124 headless LV2 plugins (~22 MB) + 10 DIs (~8 MB)
  python hf_space/deploy_to_hf.py --package-assets \
      --model-dir /data/local/guitar_oia_train/checkpoints/qwen3_0.6b_sft_v6_sp_best \
      --lv2-env-dir /data/local/guitar_oia_train/lv2_env \
      --di-dir /data/local/guitar_oia_train/di_bank \
      --stage-dir ./hf_stage

  # 2. Push Model + Runtime Assets to Hugging Face Model Hub (after `huggingface-cli login`)
  python hf_space/deploy_to_hf.py --push-model \
      --stage-dir ./hf_stage \
      --model-repo nitze/pedaLM-0.6B-v6

  # 3. Push Docker Space to Hugging Face Spaces (auto-builds Ubuntu 22.04 + LV2 C Host + FastAPI Studio)
  python hf_space/deploy_to_hf.py --push-space \
      --space-repo nitze/pedaLM \
      --model-repo nitze/pedaLM-0.6B-v6

  # Or run everything end-to-end on a machine with both local files and HF Hub access:
  python hf_space/deploy_to_hf.py --all --model-repo nitze/pedaLM-0.6B-v6 --space-repo nitze/pedaLM
"""

import argparse
import json
import shutil
import tarfile
from pathlib import Path
from typing import List


REPO_ROOT = Path(__file__).resolve().parent.parent

INFERENCE_MODEL_FILES = [
    "config.json",
    "generation_config.json",
    "model.safetensors",
    "model.safetensors.index.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
    "merges.txt",
    "special_tokens_map.json",
    "added_tokens.json",
    "chat_template.jinja",
]

DI_FILES = [
    "Funk_strat.wav",
    "Rock_strat.wav",
    "Gibson_jazz.wav",
    "Gibson_chug.wav",
    "Gibson_rock_solo.wav",
    "fingering_bass.wav",
    "Funky_slap_bass.wav",
    "Composite_probe_strat.wav",
    "Composite_probe_gibson.wav",
    "Composite_probe_bass.wav",
]

MODEL_CARD = """---
license: other
license_name: pedalm-academic-noncommercial-1.0
base_model: Qwen/Qwen3-0.6B
tags:
  - audio
  - guitar
  - bass
  - lv2
  - dsp
  - music-production
  - pedalm
---

# pedaLM-0.6B-v6

Fine-tuned **Qwen3-0.6B** checkpoint (`V6 Clean + Fine-Grained & Compound Multi-Turn`, Epoch 2) for **pedaLM** — generating and surgically editing executable **MOD Desktop LV2** electric guitar & bass pedalboard chains in **SP-Tree Line DSL** with **Pedal Isolated Chain-of-Thought** reasoning.

- **GitHub Repository**: https://github.com/sharkirby/pedaLM
- **Interactive Docker Space**: https://huggingface.co/spaces/{space_repo}
- **Bundled Runtime Assets**:
  - `lv2_plugins_124.tar.gz`: Compact headless Linux x86_64 DSP bundles for all 124 LV2 plugins (UI graphics stripped)
  - `di_bank_10.tar.gz`: 10 Active-RMS calibrated guitar & bass DI tracks for studio auditioning
"""


def package_assets(model_dir: Path, lv2_env_dir: Path, di_dir: Path, stage_dir: Path, space_repo: str) -> Path:
    model_stage = stage_dir / "model_repo"
    if model_stage.exists():
        shutil.rmtree(model_stage)
    model_stage.mkdir(parents=True, exist_ok=True)

    # 1. Copy inference-only model weights (skip optimizer.pt / scheduler.pt / rng_state)
    copied = []
    for name in INFERENCE_MODEL_FILES:
        src = model_dir / name
        if src.exists():
            shutil.copy2(src, model_stage / name)
            copied.append(name)
    for shard in sorted(model_dir.glob("model-*.safetensors")):
        shutil.copy2(shard, model_stage / shard.name)
        copied.append(shard.name)
    assert any(n.endswith(".safetensors") for n in copied), f"No safetensors weights found in {model_dir}"
    (model_stage / "README.md").write_text(MODEL_CARD.format(space_repo=space_repo), encoding="utf-8")
    print(f"[Package] Copied {len(copied)} inference model files to {model_stage}")

    # 2. Pack compact headless 124-plugin LV2 bundle (strip modgui PNGs and *_ui.so)
    idx_path = lv2_env_dir / "lv2_port_index_linux.json"
    u124_path = lv2_env_dir / "v5_124_uris.json"
    idx = json.loads(idx_path.read_text(encoding="utf-8"))
    u124 = json.loads(u124_path.read_text(encoding="utf-8"))

    bundles = sorted({Path(idx[u]["so_path"]).parent for u in u124 if u in idx and Path(idx[u]["so_path"]).exists()})
    lv2_tar = model_stage / "lv2_plugins_124.tar.gz"
    seen_names = set()
    n_files = 0
    with tarfile.open(lv2_tar, "w:gz", compresslevel=6) as tf:
        for bdir in bundles:
            bname = bdir.name
            if bname in seen_names:
                bname = f"{bdir.parent.name}_{bdir.name}"
            seen_names.add(bname)
            for p in sorted(bdir.rglob("*")):
                if not p.is_file():
                    continue
                rel = p.relative_to(bdir)
                if "modgui" in rel.parts or p.name.endswith("_ui.so") or p.name.endswith("_ui.ttl"):
                    continue
                tf.add(p, arcname=f"{bname}/{rel.as_posix()}")
                n_files += 1
    print(f"[Package] Packed {len(bundles)} LV2 bundles ({n_files} files) -> {lv2_tar} ({lv2_tar.stat().st_size/1e6:.2f} MB)")

    # 3. Pack 10 built-in DI clips
    di_tar = model_stage / "di_bank_10.tar.gz"
    n_dis = 0
    with tarfile.open(di_tar, "w:gz", compresslevel=6) as tf:
        for fn in DI_FILES:
            p = di_dir / fn
            if p.exists():
                tf.add(p, arcname=fn)
                n_dis += 1
    print(f"[Package] Packed {n_dis} DI clips -> {di_tar} ({di_tar.stat().st_size/1e6:.2f} MB)")
    return model_stage


def build_space_stage(stage_dir: Path, model_repo: str) -> Path:
    space_stage = stage_dir / "space_repo"
    if space_stage.exists():
        shutil.rmtree(space_stage)
    space_stage.mkdir(parents=True, exist_ok=True)

    # Space root files
    readme = (REPO_ROOT / "hf_space/README.md").read_text(encoding="utf-8").replace("nitze/pedaLM-0.6B-v6", model_repo)
    dockerfile = (REPO_ROOT / "hf_space/Dockerfile").read_text(encoding="utf-8").replace("nitze/pedaLM-0.6B-v6", model_repo)
    (space_stage / "README.md").write_text(readme, encoding="utf-8")
    (space_stage / "Dockerfile").write_text(dockerfile, encoding="utf-8")
    shutil.copy2(REPO_ROOT / "hf_space/requirements.txt", space_stage / "requirements.txt")

    # LV2 host sources + metadata (no prebuilt binaries, compiled fresh inside Docker!)
    lv2_dst = space_stage / "lv2_env"
    lv2_dst.mkdir(parents=True, exist_ok=True)
    for fn in [
        "lv2_offline_host.c",
        "det_rng_shim.c",
        "det_rng.map",
        "build_host.sh",
        "lv2_engine_linux.py",
        "sp_dsl.py",
        "v5_124_uris.json",
        "lv2_fx_catalog_full.json",
    ]:
        shutil.copy2(REPO_ROOT / "lv2_env" / fn, lv2_dst / fn)

    # Prompt formatter
    ap_dst = space_stage / "annotation_pipeline"
    ap_dst.mkdir(parents=True, exist_ok=True)
    shutil.copy2(REPO_ROOT / "annotation_pipeline/pack_sft_dataset.py", ap_dst / "pack_sft_dataset.py")

    # Backend + Frontend
    wd_dst = space_stage / "web_demo"
    wd_dst.mkdir(parents=True, exist_ok=True)
    for fn in ["server.py", "tone_baker.py"]:
        shutil.copy2(REPO_ROOT / "web_demo" / fn, wd_dst / fn)

    shutil.copytree(REPO_ROOT / "docs", space_stage / "docs")
    print(f"[Space] Staged self-contained Hugging Face Docker Space at {space_stage}")
    return space_stage


def push_model(model_stage: Path, model_repo: str, private: bool = False) -> None:
    from huggingface_hub import HfApi

    api = HfApi()
    api.create_repo(repo_id=model_repo, repo_type="model", private=private, exist_ok=True)
    api.upload_folder(
        folder_path=str(model_stage),
        repo_id=model_repo,
        repo_type="model",
        commit_message="Upload pedaLM-0.6B-v6 inference weights and compact 124-plugin LV2 runtime assets",
    )
    print(f"[Push] Model & assets live at https://huggingface.co/{model_repo}")


def push_space(space_stage: Path, space_repo: str, private: bool = False) -> None:
    from huggingface_hub import HfApi

    api = HfApi()
    api.create_repo(repo_id=space_repo, repo_type="space", space_sdk="docker", private=private, exist_ok=True)
    api.upload_folder(
        folder_path=str(space_stage),
        repo_id=space_repo,
        repo_type="space",
        commit_message="Deploy pedaLM Docker Space (Ubuntu 22.04 + 124 real LV2 plugins + Qwen3-0.6B)",
    )
    print(f"[Push] Docker Space building at https://huggingface.co/spaces/{space_repo}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Package and deploy pedaLM to Hugging Face Hub & Docker Spaces.")
    ap.add_argument("--package-assets", action="store_true", help="Package model weights + LV2 plugins + DI bank locally")
    ap.add_argument("--push-model", action="store_true", help="Upload packaged model & LV2 assets to HF Model Hub")
    ap.add_argument("--push-space", action="store_true", help="Stage and upload Docker Space to HF Spaces")
    ap.add_argument("--all", action="store_true", help="Run package-assets, push-model, and push-space sequentially")
    ap.add_argument("--model-dir", type=Path, default=Path("/data/local/guitar_oia_train/checkpoints/qwen3_0.6b_sft_v6_sp_best"))
    ap.add_argument("--lv2-env-dir", type=Path, default=Path("/data/local/guitar_oia_train/lv2_env"))
    ap.add_argument("--di-dir", type=Path, default=Path("/data/local/guitar_oia_train/di_bank"))
    ap.add_argument("--stage-dir", type=Path, default=Path("./hf_stage"))
    ap.add_argument("--model-repo", default="nitze/pedaLM-0.6B-v6")
    ap.add_argument("--space-repo", default="nitze/pedaLM")
    ap.add_argument("--private", action="store_true", help="Create HF repos as private")
    args = ap.parse_args()

    if not any([args.package_assets, args.push_model, args.push_space, args.all]):
        ap.print_help()
        return

    model_stage = args.stage_dir / "model_repo"
    if args.package_assets or args.all:
        model_stage = package_assets(args.model_dir, args.lv2_env_dir, args.di_dir, args.stage_dir, args.space_repo)
    if args.push_model or args.all:
        push_model(model_stage, args.model_repo, private=args.private)
    if args.push_space or args.all:
        space_stage = build_space_stage(args.stage_dir, args.model_repo)
        push_space(space_stage, args.space_repo, private=args.private)


if __name__ == "__main__":
    main()
