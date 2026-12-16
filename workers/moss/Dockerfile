# MOSS-SoundEffect v2 (sound effects), installed from the dgx-spark branch of my MOSS-TTS fork.
FROM nvcr.io/nvidia/cuda:13.0.0-base-ubuntu24.04
COPY --from=ghcr.io/astral-sh/uv:0.12.8 /uv /usr/local/bin/uv
ENV DEBIAN_FRONTEND=noninteractive PYTHONUNBUFFERED=1 UV_NO_CACHE=1 VIRTUAL_ENV=/opt/venv PATH=/opt/venv/bin:$PATH
RUN apt-get update && apt-get install -y --no-install-recommends python3.12 python3.12-venv python3.12-dev gcc libc6-dev git libsndfile1 ffmpeg \
    && rm -rf /var/lib/apt/lists/* && uv venv --python /usr/bin/python3.12 /opt/venv
ARG MOSS_REF=13f2beb70199428360841e31569ac4af69293f5b
RUN uv pip install --index-strategy unsafe-best-match --extra-index-url https://download.pytorch.org/whl/cu130 \
      "moss-soundeffect-v2[torch-cu130] @ git+https://github.com/dowdyph0/MOSS-TTS@${MOSS_REF}#subdirectory=moss_soundeffect_v2" \
      fastapi "uvicorn[standard]" pydantic
WORKDIR /app
COPY worker_common.py ./
COPY moss/worker.py ./
USER 1000
CMD ["python", "worker.py", "--host", "0.0.0.0", "--port", "8000"]
