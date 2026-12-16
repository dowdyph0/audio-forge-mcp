# MOSS-TTS v1.5 + MOSS-VoiceGenerator (speech, voice design). The models ship their code on the Hugging Face Hub
# (trust_remote_code); this image only provides the runtime they expect (transformers 5.0.0, torch cu130).
FROM nvcr.io/nvidia/cuda:13.0.0-base-ubuntu24.04
COPY --from=ghcr.io/astral-sh/uv:0.12.8 /uv /usr/local/bin/uv
ENV DEBIAN_FRONTEND=noninteractive PYTHONUNBUFFERED=1 UV_NO_CACHE=1 VIRTUAL_ENV=/opt/venv PATH=/opt/venv/bin:$PATH
RUN apt-get update && apt-get install -y --no-install-recommends python3.12 python3.12-venv git libsndfile1 ffmpeg \
    && rm -rf /var/lib/apt/lists/* && uv venv --python /usr/bin/python3.12 /opt/venv
RUN uv pip install --index-strategy unsafe-best-match --extra-index-url https://download.pytorch.org/whl/cu130 \
      torch==2.11.0 torchaudio==2.11.0 torchcodec transformers==5.0.0 "accelerate>=1.10.1" \
      safetensors numpy scipy librosa==0.11.0 tiktoken einops orjson PyYAML soundfile \
      fastapi "uvicorn[standard]" pydantic
WORKDIR /app
COPY worker_common.py ./
COPY tts/worker.py ./
USER 1000
CMD ["python", "worker.py", "--host", "0.0.0.0", "--port", "8000"]
