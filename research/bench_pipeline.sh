#!/bin/bash
# Unattended TTS benchmark: render the 200 unseen MLS sentences with each candidate, then score (bench_eval.py).
#   nohup ./bench_pipeline.sh > ~/datasets/tts_bench/pipeline.log 2>&1 &
cd "$(dirname "$0")"
D="$HOME/datasets/tts_bench"
run() { echo "== $1 $(date +%T)"; "$2" bench_tts.py run --model "$1" --dir "$D" 2>&1 | grep -E "rendered|Error|error" | tail -3; }
run moss ../.venv-mosstts/bin/python
run moss_t1 ../.venv-mosstts/bin/python
run qwen ../.venv-qwentts/bin/python
run chatterbox ../.venv-chatterbox/bin/python
echo "== eval $(date +%T)"
uv run -q --with numpy --with soundfile --with scikit-learn --with librosa --with httpx python bench_eval.py --dir "$D" 2>&1 \
  | grep -vE "Warning|warn" | tee "$D/REPORT.txt"
echo "== done $(date +%T)"
