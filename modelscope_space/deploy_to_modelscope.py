#!/usr/bin/env python3
"""
Package and deploy pedaLM to ModelScope Hub (Model Weights + 124 LV2 Assets) and ModelScope Docker Studio.

Usage:
  export MODELSCOPE_API_TOKEN="your_modelscope_sdk_token"

  # 1. Push packaged model weights + 124 LV2 plugins (22 MB) + 10 DIs (6.1 MB) to ModelScope Model Hub
  python modelscope_space/deploy_to_modelscope.py --push-model \
      --model-stage /data/local/guitar_oia_train/hf_stage/model_repo \
      --model-repo <your_ms_username>/pedaLM-0.6B-v6

  # 2. Stage clean ModelScope Docker Studio folder (and optionally push directly to an existing Studio git repo)
  python modelscope_space/deploy_to_modelscope.py --stage-space \
      --model-repo <your_ms_username>/pedaLM-0.6B-v6 \
      --stage-dir ./ms_stage

  # Optional: push staged Studio directly via Git (after creating a Docker Studio at https://modelscope.cn/studios/create)
  python modelscope_space/deploy_to_modelscope.py --stage-space --push-space \
      --model-repo <your_ms_username>/pedaLM-0.6B-v6 \
      --studio-repo <your_ms_username>/pedaLM \
      --stage-dir ./ms_stage
"""

import argparse
import json
import os
import shutil
import subprocess
from pathlib import Path
from urllib.parse import quote


REPO_ROOT = Path(__file__).resolve().parent.parent

MS_CONFIGURATION = {
    "framework": "pytorch",
    "task": "text-generation",
    "model": {"type": "qwen3"},
}


def push_model_to_modelscope(model_stage: Path, model_repo: str, token: str, private: bool = False) -> None:
    from modelscope.hub.api import HubApi
    from modelscope.hub.constants import ModelVisibility

    assert model_stage.exists(), f"Model stage folder not found: {model_stage}"
    cfg_path = model_stage / "configuration.json"
    if not cfg_path.exists():
        cfg_path.write_text(json.dumps(MS_CONFIGURATION, indent=2) + "\n", encoding="utf-8")

    api = HubApi()
    api.login(token)
    vis = ModelVisibility.PRIVATE if private else ModelVisibility.PUBLIC
    try:
        api.get_model(model_repo)
        print(f"[ModelScope] Model repo {model_repo} already exists.")
    except Exception:
        print(f"[ModelScope] Creating model repo {model_repo} ...")
        api.create_model(model_id=model_repo, visibility=vis, license="other")

    print(f"[ModelScope] Uploading {model_stage} -> {model_repo} ...")
    api.upload_folder(
        repo_id=model_repo,
        folder_path=str(model_stage),
        path_in_repo="",
        commit_message="Upload pedaLM-0.6B-v6 inference weights, 124 headless LV2 plugins, and 10 calibrated DIs",
        revision="master",
    )
    print(f"[ModelScope] Model live at https://www.modelscope.cn/models/{model_repo}")


def build_studio_stage(stage_dir: Path, model_repo: str) -> Path:
    studio_stage = stage_dir / "studio_repo"
    if studio_stage.exists():
        shutil.rmtree(studio_stage)
    studio_stage.mkdir(parents=True, exist_ok=True)

    readme = (REPO_ROOT / "modelscope_space/README.md").read_text(encoding="utf-8").replace("__MS_MODEL_REPO__", model_repo)
    dockerfile = (REPO_ROOT / "modelscope_space/Dockerfile").read_text(encoding="utf-8").replace("__MS_MODEL_REPO__", model_repo)
    (studio_stage / "README.md").write_text(readme, encoding="utf-8")
    (studio_stage / "Dockerfile").write_text(dockerfile, encoding="utf-8")
    shutil.copy2(REPO_ROOT / "modelscope_space/requirements.txt", studio_stage / "requirements.txt")
    if (REPO_ROOT / "LICENSE").exists():
        shutil.copy2(REPO_ROOT / "LICENSE", studio_stage / "LICENSE")

    lv2_dst = studio_stage / "lv2_env"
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

    ap_dst = studio_stage / "annotation_pipeline"
    ap_dst.mkdir(parents=True, exist_ok=True)
    shutil.copy2(REPO_ROOT / "annotation_pipeline/pack_sft_dataset.py", ap_dst / "pack_sft_dataset.py")

    wd_dst = studio_stage / "web_demo"
    wd_dst.mkdir(parents=True, exist_ok=True)
    for fn in ["server.py", "tone_baker.py"]:
        shutil.copy2(REPO_ROOT / "web_demo" / fn, wd_dst / fn)

    shutil.copytree(REPO_ROOT / "docs", studio_stage / "docs")
    print(f"[ModelScope] Staged self-contained Docker Studio at {studio_stage}")
    return studio_stage


def push_studio_via_git(studio_stage: Path, studio_repo: str, token: str) -> None:
    ns = studio_repo.split("/")[0]
    remote_url = f"https://oauth2:{quote(token, safe='')}@www.modelscope.cn/studios/{studio_repo}.git"
    env = {**os.environ, "GIT_TERMINAL_PROMPT": "0"}

    def _git(*args: str) -> None:
        subprocess.run(["git", *args], cwd=str(studio_stage), check=True, env=env)

    _git("init")
    _git("checkout", "-B", "master")
    _git("config", "user.name", ns)
    _git("config", "user.email", f"{ns}@users.noreply.modelscope.cn")
    _git("add", "-A")
    _git("commit", "-m", "Deploy pedaLM Docker Studio (Ubuntu 22.04 + 124 LV2 DSP plugins + Qwen3-0.6B)")
    _git("remote", "add", "origin", remote_url)
    _git("push", "-u", "--force", "origin", "master")
    # Immediately strip token from local .git/config after push!
    _git("remote", "set-url", "origin", f"https://www.modelscope.cn/studios/{studio_repo}.git")
    print(f"[ModelScope] Docker Studio pushed -> https://www.modelscope.cn/studios/{studio_repo}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Package and deploy pedaLM to ModelScope Hub & Docker Studio.")
    ap.add_argument("--push-model", action="store_true", help="Upload packaged model weights & 124 LV2 assets to ModelScope Model Hub")
    ap.add_argument("--stage-space", action="store_true", help="Stage self-contained ModelScope Docker Studio directory")
    ap.add_argument("--push-space", action="store_true", help="Push staged Docker Studio via Git to ModelScope Studio")
    ap.add_argument("--model-stage", type=Path, default=Path("/data/local/guitar_oia_train/hf_stage/model_repo"))
    ap.add_argument("--stage-dir", type=Path, default=Path("./ms_stage"))
    ap.add_argument("--model-repo", required=True, help="Target ModelScope model ID, e.g. <user>/pedaLM-0.6B-v6")
    ap.add_argument("--studio-repo", default="", help="Target ModelScope Studio ID, e.g. <user>/pedaLM")
    ap.add_argument("--private", action="store_true")
    args = ap.parse_args()

    token = os.environ.get("MODELSCOPE_API_TOKEN", "").strip()
    if (args.push_model or args.push_space) and not token:
        raise SystemExit("Please set MODELSCOPE_API_TOKEN environment variable (from https://www.modelscope.cn/my/myaccesstoken).")

    if args.push_model:
        push_model_to_modelscope(args.model_stage, args.model_repo, token, private=args.private)
    studio_stage = args.stage_dir / "studio_repo"
    if args.stage_space or args.push_space:
        studio_stage = build_studio_stage(args.stage_dir, args.model_repo)
    if args.push_space:
        if not args.studio_repo:
            raise SystemExit("--studio-repo is required with --push-space")
        push_studio_via_git(studio_stage, args.studio_repo, token)


if __name__ == "__main__":
    main()
