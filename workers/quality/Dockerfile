# Quality: Audiobox Aesthetics, DNSMOS, UTMOSv2 and Whisper large-v3-turbo.
FROM nvcr.io/nvidia/cuda:13.0.0-base-ubuntu24.04
COPY --from=ghcr.io/astral-sh/uv:0.12.8 /uv /usr/local/bin/uv
ENV DEBIAN_FRONTEND=noninteractive PYTHONUNBUFFERED=1 UV_NO_CACHE=1 VIRTUAL_ENV=/opt/venv PATH=/opt/venv/bin:$PATH
RUN apt-get update && apt-get install -y --no-install-recommends python3.12 python3.12-venv python3.12-dev wget \
      build-essential git libsndfile1 ffmpeg && rm -rf /var/lib/apt/lists/* && uv venv --python /usr/bin/python3.12 /opt/venv
RUN uv pip install --index-strategy unsafe-best-match --extra-index-url https://download.pytorch.org/whl/cu130 \
      torch==2.11.0 torchaudio==2.11.0 transformers audiobox_aesthetics speechmos onnxruntime librosa numpy soundfile \
      "utmosv2 @ git+https://github.com/sarulab-speech/UTMOSv2" fastapi "uvicorn[standard]" pydantic
WORKDIR /app
COPY worker_common.py ./
COPY quality/worker.py ./
USER 1000
CMD ["python", "worker.py", "--host", "0.0.0.0", "--port", "8000"]
