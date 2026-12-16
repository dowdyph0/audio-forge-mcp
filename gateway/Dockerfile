# MCP gateway: no GPU, no model; ffmpeg editing and the quality detector run here.
FROM ubuntu:24.04
COPY --from=ghcr.io/astral-sh/uv:0.12.8 /uv /usr/local/bin/uv
ENV DEBIAN_FRONTEND=noninteractive PYTHONUNBUFFERED=1 UV_NO_CACHE=1 VIRTUAL_ENV=/opt/venv PATH=/opt/venv/bin:$PATH
RUN apt-get update && apt-get install -y --no-install-recommends python3.12 python3.12-venv ffmpeg libsndfile1 \
      ca-certificates && rm -rf /var/lib/apt/lists/* && uv venv --python /usr/bin/python3.12 /opt/venv
COPY requirements.txt /tmp/
RUN uv pip install -r /tmp/requirements.txt
WORKDIR /app
COPY . .
USER 1000
CMD ["python", "server.py"]
