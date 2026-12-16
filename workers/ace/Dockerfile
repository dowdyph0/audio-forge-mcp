# ACE-Step 1.5 (music), from the dgx-spark branch of my ACE-Step fork. Its uv.lock pins everything, including
# flash-attn 2.8.3 built from source for the GB10 (needs nvcc, hence the devel image).
FROM nvcr.io/nvidia/cuda:13.0.1-devel-ubuntu24.04
COPY --from=ghcr.io/astral-sh/uv:0.12.8 /uv /usr/local/bin/uv
ENV DEBIAN_FRONTEND=noninteractive PYTHONUNBUFFERED=1 UV_NO_CACHE=1 UV_PYTHON_INSTALL_DIR=/opt/python MAX_JOBS=8
RUN apt-get update && apt-get install -y --no-install-recommends git libsndfile1 ffmpeg ca-certificates \
    && rm -rf /var/lib/apt/lists/*
ARG ACE_REF=312bdc2dbf2ea1ba4d87f63456046e2797cb17d9
RUN git clone --filter=blob:none https://github.com/dowdyph0/ACE-Step-1.5.git /opt/ace-step \
    && cd /opt/ace-step && git checkout ${ACE_REF} \
    && uv python install 3.11 && uv sync --locked --python 3.11 \
    && .venv/bin/python -c "import acestep, flash_attn; print('acestep + flash_attn ok')"
ENV PATH=/opt/ace-step/.venv/bin:$PATH ACESTEP_ROOT=/opt/ace-step ACESTEP_PROJECT_ROOT=/opt/ace-step \
    ACESTEP_CHECKPOINTS_DIR=/models/ace-step \
    LD_LIBRARY_PATH=/usr/local/nvidia/lib:/usr/local/nvidia/lib64
# ^ drop /usr/local/cuda/lib64 at runtime: its cuBLAS 13.0.2 shadows the newer one torch ships and fails on the GB10
WORKDIR /app
COPY worker_common.py ./
COPY ace/worker.py ./
USER 1000
CMD ["python", "worker.py", "--host", "0.0.0.0", "--port", "8000"]
