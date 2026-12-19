"""
Modal Serverless GPU deployment for pedaLM (Qwen3-0.6B SP-DSL + 124 Real LV2 Plugins + NAM-Nano Baking).

Features:
  - Scales to 0 containers when idle ($0 idle cost; scaledown_window=120s)
  - Hard cost protection: max_containers=1 + per-IP rate limiting (PEDALM_RATE_LIMIT_RPM=15)
  - Pre-bakes nitze/pedaLM-0.6B-v6 weights (~1.2 GB), 124 headless LV2 DSP plugins (~22 MB),
    10 calibrated DIs (~6.1 MB), compiled C LV2 host, and port index into the Modal image
    for fast ~5s cold starts
  - Supports both L4 (default, native BF16 + fast NAM-Nano baking) and T4 via PEDALM_MODAL_GPU

Deploy:
  modal setup
  modal deploy modal_app/serve.py
"""

import os
from pathlib import Path

import modal

REPO_ROOT = Path(__file__).resolve().parent.parent
MODEL_REPO = os.environ.get("PEDALM_MODEL_ID", "nitze/pedaLM-0.6B-v6")
GPU_SPEC = os.environ.get("PEDALM_MODAL_GPU", "L4")

app = modal.App("pedalm-studio")


def _bake_model_and_lv2_assets() -> None:
    """Runs once during `modal deploy` image build to bake weights, 124 LV2 plugins, DIs, and port index."""
    import os as _os
    import sys as _sys
    import tarfile
    from pathlib import Path as _Path
    from huggingface_hub import snapshot_download

    model_dir = _Path("/app/baked_model")
    assets_dir = _Path("/app/assets")
    plug_dir = assets_dir / "lv2_plugins"
    di_dir = assets_dir / "di_bank"
    model_dir.mkdir(parents=True, exist_ok=True)
    plug_dir.mkdir(parents=True, exist_ok=True)
    di_dir.mkdir(parents=True, exist_ok=True)

    print(f"[ImageBuild] Downloading {MODEL_REPO} into {model_dir}...", flush=True)
    snapshot_download(
        repo_id=MODEL_REPO,
        local_dir=str(model_dir),
        ignore_patterns=["*.pt", "*.pth", "optimizer*"],
    )

    def _safe_extract(tar_p: _Path, dest: _Path) -> None:
        dest_real = dest.resolve()
        with tarfile.open(tar_p, "r:*") as tf:
            for member in tf.getmembers():
                target = (dest / member.name).resolve()
                if str(target).startswith(str(dest_real)):
                    tf.extract(member, dest)

    lv2_tgz = model_dir / "lv2_plugins_124.tar.gz"
    di_tgz = model_dir / "di_bank_10.tar.gz"
    assert lv2_tgz.exists(), f"Missing {lv2_tgz} in {MODEL_REPO}"
    assert di_tgz.exists(), f"Missing {di_tgz} in {MODEL_REPO}"
    _safe_extract(lv2_tgz, plug_dir)
    _safe_extract(di_tgz, di_dir)
    lv2_tgz.unlink(missing_ok=True)
    di_tgz.unlink(missing_ok=True)

    # Pre-build deterministic LV2 port index JSON so container cold start skips RDF parsing
    _os.environ["PEDALM_LV2_ENV_DIR"] = "/app/lv2_env"
    _os.environ["PEDALM_LV2_PLUGIN_DIR"] = str(plug_dir)
    _os.environ["PEDALM_PORT_INDEX_CACHE"] = str(assets_dir / "lv2_port_index_linux.json")
    _sys.path.insert(0, "/app/lv2_env")
    import lv2_engine_linux as eng

    idx = eng.build_or_load_port_index(force_rebuild=True)
    print(f"[ImageBuild] Pre-indexed {len(idx)} LV2 plugins -> {assets_dir / 'lv2_port_index_linux.json'}", flush=True)


image = (
    modal.Image.from_registry("ubuntu:22.04", add_python="3.11")
    .apt_install("gcc", "libc6-dev", "ffmpeg", "libsndfile1", "ca-certificates")
    .run_commands(
        "pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cu124",
        "pip install --no-cache-dir fastapi uvicorn[standard] pydantic numpy scipy soundfile rdflib transformers accelerate huggingface_hub safetensors",
    )
    .add_local_dir(
        REPO_ROOT / "lv2_env",
        remote_path="/app/lv2_env",
        copy=True,
        ignore=["__pycache__", "*.pyc", "*.so", "lv2_isolated_runner", "lv2_port_index_linux.json", "mod_desktop_linux"],
    )
    .add_local_file(
        REPO_ROOT / "annotation_pipeline" / "pack_sft_dataset.py",
        remote_path="/app/annotation_pipeline/pack_sft_dataset.py",
        copy=True,
    )
    .add_local_dir(
        REPO_ROOT / "web_demo",
        remote_path="/app/web_demo",
        copy=True,
        ignore=["__pycache__", "*.pyc", "*.log", "cf", "cf.*", "docs"],
    )
    .add_local_dir(
        REPO_ROOT / "docs",
        remote_path="/app/docs",
        copy=True,
    )
    .run_commands(
        "sed -i 's/\\r$//' /app/lv2_env/build_host.sh && chmod +x /app/lv2_env/build_host.sh && bash /app/lv2_env/build_host.sh",
    )
    .run_function(_bake_model_and_lv2_assets)
    .env(
        {
            "PEDALM_ROOT": "/app",
            "PEDALM_LV2_ENV_DIR": "/app/lv2_env",
            "PEDALM_LV2_PLUGIN_DIR": "/app/assets/lv2_plugins",
            "PEDALM_PORT_INDEX_CACHE": "/app/assets/lv2_port_index_linux.json",
            "PEDALM_DI_DIR": "/app/assets/di_bank",
            "GUITAR_MODEL_DIR": "/app/baked_model",
            "GUITAR_WEB_DIR": "/app/docs",
            "PEDALM_RATE_LIMIT_RPM": "15",
            "PEDALM_MAX_QUEUE": "4",
            "PEDALM_ENABLE_BAKE": "1",
            "PEDALM_ENABLE_DOCS": "0",
        }
    )
)


@app.function(
    image=image,
    gpu=GPU_SPEC,
    cpu=4.0,
    memory=12288,
    min_containers=0,
    max_containers=1,
    scaledown_window=120,
    timeout=300,
)
@modal.concurrent(max_inputs=8)
@modal.asgi_app(label="pedalm")
def web():
    import sys

    if "/app/web_demo" not in sys.path:
        sys.path.insert(0, "/app/web_demo")
    import server

    server.startup_load()
    return server.app
