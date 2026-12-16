# Chatterbox Multilingual (speech). chatterbox-tts pins torch 2.6 (no aarch64 CUDA build), so it is installed
# with --no-deps on top of torch 2.11 cu130 and its other requirements.
FROM nvcr.io/nvidia/cuda:13.0.0-base-ubuntu24.04
COPY --from=ghcr.io/astral-sh/uv:0.12.8 /uv /usr/local/bin/uv
ENV DEBIAN_FRONTEND=noninteractive PYTHONUNBUFFERED=1 UV_NO_CACHE=1 VIRTUAL_ENV=/opt/venv PATH=/opt/venv/bin:$PATH
RUN apt-get update && apt-get install -y --no-install-recommends python3.12 python3.12-venv python3.12-dev \
      build-essential git libsndfile1 ffmpeg && rm -rf /var/lib/apt/lists/* && uv venv --python /usr/bin/python3.12 /opt/venv
RUN uv pip install --index-strategy unsafe-best-match --extra-index-url https://download.pytorch.org/whl/cu130 \
      torch==2.11.0 torchaudio==2.11.0 "numpy<2" librosa==0.11.0 s3tokenizer transformers==5.2.0 diffusers==0.29.0 \
      "resemble-perth>=1.0.0" conformer==0.3.2 safetensors==0.5.3 spacy-pkuseg pykakasi==2.3.0 pyloudnorm omegaconf \
      soundfile fastapi "uvicorn[standard]" pydantic \
    && uv pip install --no-deps chatterbox-tts==0.1.7
WORKDIR /app
COPY worker_common.py ./
COPY chatterbox/worker.py ./
USER 1000
CMD ["python", "worker.py", "--host", "0.0.0.0", "--port", "8000"]
