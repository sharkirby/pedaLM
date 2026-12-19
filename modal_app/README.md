# Deploying pedaLM on Modal (Serverless GPU)

Deploy the full interactive **pedaLM Tone Studio** (Qwen3-0.6B SP-DSL + 124 real MOD Desktop LV2 DSP plugins + GPU NAM-Nano real-time sound-card baking) to **Modal** with:

- **Zero idle cost**: `min_containers=0`, `scaledown_window=120` (shuts down 2 min after last request)
- **Strict spend & abuse protection**: `max_containers=1` hard cap + `PEDALM_RATE_LIMIT_RPM=15` per IP + `PEDALM_MAX_QUEUE=4`
- **Fast cold starts (~5–8s)**: Weights (`nitze/pedaLM-0.6B-v6`), 124 LV2 plugins (`22 MB`), 10 calibrated DIs (`6.1 MB`), compiled C LV2 host, and port index are baked into the container image during `modal deploy`.
- **Zero exposure of private/lab servers**: Runs completely isolated on Modal cloud GPUs.

## Quick Deploy

```bash
pip install -U modal
modal setup
modal deploy modal_app/serve.py
```

By default this deploys on an **NVIDIA L4** GPU (native BF16 + fast NAM-Nano baking). To deploy on a lower-cost **T4** GPU instead:

```bash
PEDALM_MODAL_GPU=T4 modal deploy modal_app/serve.py
```

Once deployed, Modal prints your public HTTPS studio URL (`https://<your-workspace>--pedalm.modal.run`).
