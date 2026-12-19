FROM ubuntu:22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

# Use Alibaba Cloud mirrors for fast, reliable builds inside ModelScope Studio (China mainland)
RUN sed -i 's|http://archive.ubuntu.com/ubuntu/|http://mirrors.aliyun.com/ubuntu/|g; s|http://security.ubuntu.com/ubuntu/|http://mirrors.aliyun.com/ubuntu/|g' /etc/apt/sources.list \
    && apt-get update && apt-get install -y --no-install-recommends \
        python3 \
        python3-pip \
        gcc \
        libc6-dev \
        ffmpeg \
        libsndfile1 \
        ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# Install PyTorch (default wheel from Aliyun PyPI supports BOTH ModelScope CPU & GPU Studios)
ARG PIP_INDEX_URL=https://mirrors.aliyun.com/pypi/simple/
RUN python3 -m pip install --upgrade pip -i "${PIP_INDEX_URL}" \
    && python3 -m pip install torch -i "${PIP_INDEX_URL}"

WORKDIR /app
COPY requirements.txt /app/requirements.txt
RUN python3 -m pip install -r /app/requirements.txt -i "${PIP_INDEX_URL}"

# Copy portable pedaLM runtime
COPY lv2_env/ /app/lv2_env/
COPY annotation_pipeline/pack_sft_dataset.py /app/annotation_pipeline/pack_sft_dataset.py
COPY web_demo/ /app/web_demo/
COPY docs/ /app/docs/

# Compile portable headless LV2 C host, isolated runner, and deterministic RNG shim
RUN sed -i 's/\r$//' /app/lv2_env/build_host.sh \
    && chmod +x /app/lv2_env/build_host.sh \
    && bash /app/lv2_env/build_host.sh \
    && mkdir -p /tmp/pedalm_assets /tmp/ms_cache \
    && chmod -R 777 /tmp/pedalm_assets /tmp/ms_cache

ENV MODELSCOPE_CACHE=/tmp/ms_cache \
    PEDALM_HUB=modelscope \
    PEDALM_ROOT=/app \
    PEDALM_LV2_ENV_DIR=/app/lv2_env \
    PEDALM_PORT_INDEX_CACHE=/tmp/pedalm_assets/lv2_port_index_linux.json \
    PEDALM_ASSETS_DIR=/tmp/pedalm_assets \
    GUITAR_WEB_DIR=/app/docs \
    PEDALM_MODEL_ID=__MS_MODEL_REPO__ \
    PEDALM_RATE_LIMIT_RPM=20 \
    PEDALM_MAX_QUEUE=4 \
    PEDALM_CPU_BF16=1

EXPOSE 7860
CMD ["python3", "-m", "uvicorn", "server:app", "--app-dir", "/app/web_demo", "--host", "0.0.0.0", "--port", "7860", "--log-level", "info"]
