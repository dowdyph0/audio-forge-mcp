#!/bin/bash
# Unattended speech-detector improvement (see PLAN.md): MLS matched pairs -> train -> install -> report.
#   nohup research/overnight_speech.sh [hours] > ~/datasets/mls_matched/overnight.log 2>&1 &
# The new speech detector is installed in any case (it uses the features the gateway now computes for speech:
# 16 kHz band + prosody); it decides the verdict only if its AUC >= MIN_GATE_AUC (server.py), else it is info.
set -u
HOURS="${1:-6.5}"
cd "$(dirname "$0")"
OUT="$HOME/datasets/mls_matched"
mkdir -p "$OUT"
REPORT="$OUT/REPORT.txt"
echo "== start $(date)" | tee "$REPORT"
uv run -q --with numpy --with soundfile --with httpx --with pyarrow --with huggingface_hub \
    python build_matched_speech_mls.py --hours "$HOURS" 2>&1 | grep -vE "it/s|^\s*$" | tail -20 | tee -a "$REPORT"
echo "== pairs: $(wc -l < "$OUT/manifest.jsonl") at $(date)" | tee -a "$REPORT"
cp -n ai_detector.joblib "ai_detector.before_speech_$(date +%Y%m%d).joblib"
uv run -q --with numpy --with soundfile --with scikit-learn --with librosa \
    python train_detector.py --matched --set speech_mls --out ai_detector.joblib 2>&1 \
    | grep -E "==|learned|wrote" | tee -a "$REPORT"
echo "== done $(date). Restart the gateway (docker compose restart gateway) to load the new speech detector." | tee -a "$REPORT"
