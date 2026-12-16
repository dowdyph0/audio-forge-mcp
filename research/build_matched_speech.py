#!/usr/bin/env python3
"""Content-matched real/generated SPEECH pairs (see build_matched_set.py): FSD50K CC0/CC-BY speech clips with a
clean background (DNSMOS BAK >= 3.5, so background noise is not what separates them) are transcribed by Whisper;
MOSS-TTS v1.5 says the same text in the same language, cloning the clip's own voice (how voices are made in
production). Both go through the MCP's dialogue chain (compressor, -16 LUFS, limiter, mono).

  tts_worker.py on --tts and quality_worker.py on --quality, then:
  uv run --with numpy --with soundfile --with httpx research/build_matched_speech.py
Writes ~/datasets/fsd50k/matched_speech/{real,gen}/<id>.ogg + manifest.jsonl (resumable).
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import dsp  # noqa: E402

HOME = Path.home()
SPEECH = ("Male_speech_and_man_speaking", "Female_speech_and_woman_speaking", "Speech")
POST = {"format": "ogg", "loudness_lufs": -16.0, "true_peak_db": -1.0, "trim_silence": True, "fade_in_s": 0.005,
        "fade_out_s": 0.03, "channels": 1, "sample_rate": 48000, "bit_depth": 16, "limiter": True,
        "compressor": {"threshold_db": -24, "ratio": 3, "attack_ms": 5, "release_ms": 80}}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fsd", type=Path, default=HOME / "datasets/fsd50k")
    ap.add_argument("--n", type=int, default=150)
    ap.add_argument("--tts", default="http://127.0.0.1:8783")
    ap.add_argument("--quality", default="http://127.0.0.1:8784")
    a = ap.parse_args()
    random.seed(13)
    out = a.fsd / "matched_speech"
    for d in ("real", "gen", "_raw"):
        (out / d).mkdir(parents=True, exist_ok=True)
    manifest = out / "manifest.jsonl"
    done = {json.loads(line)["id"] for line in manifest.read_text().splitlines()} if manifest.exists() else set()

    info = json.loads((a.fsd / "FSD50K.metadata/eval_clips_info_FSD50K.json").read_text())
    with open(a.fsd / "FSD50K.ground_truth/eval.csv", newline="") as fh:
        labels = {row["fname"]: row["labels"] for row in csv.DictReader(fh)}
    cand = [k for k, v in info.items() if ("publicdomain/zero" in v["license"] or "licenses/by/" in v["license"])
            and any(s in labels.get(k, "").split(",") for s in SPEECH) and "Singing" not in labels.get(k, "")]
    random.shuffle(cand)
    made = len(done)
    for k in cand:
        if made >= a.n:
            break
        if k in done:
            continue
        src = a.fsd / "FSD50K.eval_audio" / f"{k}.wav"
        dur = dsp.sb.probe_duration(src)
        if not 2.0 <= dur <= 25.0:
            continue
        try:
            q = httpx.post(f"{a.quality}/assess", json={"path": str(src), "speech": True}, timeout=900).json()
            text, lang = q["asr"]["transcript"].strip(), q["asr"].get("language")
            if q["dnsmos"].get("bak_mos", 0) < 3.5 or len(text) < 15 or not lang:
                continue
            r = httpx.post(f"{a.tts}/speak", json={"items": [{"text": text, "language": lang, "reference": str(src)}],
                                                   "variants": 1, "seed": 7000 + made, "out_dir": str(out / "_raw")},
                           timeout=1800)
            if r.status_code == 400:  # a language MOSS-TTS does not speak
                continue
            r.raise_for_status()
            raw = Path(r.json()["files"][0]["path"])
            dsp.process(raw, out / "gen" / f"{k}.ogg", POST)
            dsp.process(src, out / "real" / f"{k}.ogg", POST)
            raw.unlink(missing_ok=True)
        except Exception as ex:  # noqa: BLE001
            print(f"skip {k}: {ex}", flush=True)
            continue
        with open(manifest, "a") as fh:
            fh.write(json.dumps({"id": k, "text": text, "language": lang, "seconds": dur}) + "\n")
        made += 1
        print(f"{made}/{a.n} {lang}", flush=True)


if __name__ == "__main__":
    main()
