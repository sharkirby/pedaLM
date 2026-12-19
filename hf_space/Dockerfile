FROM ubuntu:22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

# System build & audio runtime dependencies (Ubuntu 22.04 glibc 2.35 matches precompiled Linux LV2 DSP plugins)
RUN apt-get update && apt-get install -y --no-install-recommends \
        python3 \
        python3-pip \
        gcc \
        libc6-dev \
        ffmpeg \
        libsndfile1 \
        ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# Switch to cu124 at build time if deploying on a GPU Space: --build-arg TORCH_INDEX_URL=https://download.pytorch.org/whl/cu124
ARG TORCH_INDEX_URL=https://download.pytorch.org/whl/cpu
RUN python3 -m pip install --upgrade pip \
    && python3 -m pip install torch --index-url "${TORCH_INDEX_URL}"

WORKDIR /app
COPY requirements.txt /app/requirements.txt
RUN python3 -m pip install -r /app/requirements.txt

# Copy portable pedaLM runtime (LV2 C host, SP-DSL, prompt formatter, FastAPI backend, frontend)
COPY lv2_env/ /app/lv2_env/
COPY annotation_pipeline/pack_sft_dataset.py /app/annotation_pipeline/pack_sft_dataset.py
COPY web_demo/ /app/web_demo/
COPY docs/ /app/docs/

# Compile portable headless LV2 host, isolated runner, and deterministic RNG shim
RUN chmod +x /app/lv2_env/build_host.sh && bash /app/lv2_env/build_host.sh

# Hugging Face Spaces requires non-root UID 1000
RUN useradd -m -u 1000 user \
    && mkdir -p /tmp/pedalm_assets /home/user/.cache/huggingface \
    && chown -R user:user /app /tmp/pedalm_assets /home/user

USER user
ENV HOME=/home/user \
    HF_HOME=/home/user/.cache/huggingface \
    PEDALM_ROOT=/app \
    PEDALM_LV2_ENV_DIR=/app/lv2_env \
    PEDALM_PORT_INDEX_CACHE=/tmp/pedalm_assets/lv2_port_index_linux.json \
    PEDALM_ASSETS_DIR=/tmp/pedalm_assets \
    GUITAR_WEB_DIR=/app/docs \
    PEDALM_MODEL_ID=sharkirby/pedaLM-0.6B-v6 \
    PEDALM_RATE_LIMIT_RPM=20 \
    PEDALM_MAX_QUEUE=4 \
    PEDALM_CPU_BF16=1

EXPOSE 7860
CMD ["python3", "-m", "uvicorn", "server:app", "--app-dir", "/app/web_demo", "--host", "0.0.0.0", "--port", "7860", "--log-level", "info"]
