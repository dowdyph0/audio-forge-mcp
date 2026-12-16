#!/usr/bin/env python3
"""Content-matched real/generated MUSIC pairs (see build_matched_set.py for effects): for each sampled FSD50K
CC0/CC-BY music clip (FSD50K is all mono, so both sides are delivered mono: stereo cues are covered by the
forensic calibration on stereo music instead), ACE-Step renders a
caption from its labels + tags with the MCP's production settings (xl-sft, LM 1.7B, 50 steps, CFG 7, shift 3),
at least 10 s (ACE-Step's minimum) and cut to the real clip's length; both go through the same delivery chain.

  ace_worker.py on --ace, then: uv run --with numpy --with soundfile --with httpx research/build_matched_music.py
Writes ~/datasets/fsd50k/matched_music/{real,gen}/<id>.ogg + manifest.jsonl (resumable).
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
from build_matched_set import prompt_for  # noqa: E402

HOME = Path.home()
SKIP = ("Singing", "Speech", "speaking", "Choir", "Chant", "Rapping", "Humming", "Whistling")


def post_for(seconds: float) -> dict:
    return {"format": "ogg", "loudness_lufs": -18.0, "true_peak_db": -1.0, "trim_silence": False, "channels": 1,
            "fade_in_s": 0.0, "fade_out_s": min(1.0, seconds / 4), "sample_rate": 48000, "bit_depth": 16,
            "max_seconds": seconds}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fsd", type=Path, default=HOME / "datasets/fsd50k")
    ap.add_argument("--n", type=int, default=150)
    ap.add_argument("--ace", default="http://127.0.0.1:8782")
    a = ap.parse_args()
    random.seed(11)
    out = a.fsd / "matched_music"
    for d in ("real", "gen", "_raw"):
        (out / d).mkdir(parents=True, exist_ok=True)
    manifest = out / "manifest.jsonl"
    done = {json.loads(line)["id"] for line in manifest.read_text().splitlines()} if manifest.exists() else set()

    info = json.loads((a.fsd / "FSD50K.metadata/eval_clips_info_FSD50K.json").read_text())
    with open(a.fsd / "FSD50K.ground_truth/eval.csv", newline="") as fh:
        labels = {row["fname"]: row["labels"] for row in csv.DictReader(fh)}
    cand = [(k, labels[k], v.get("tags", [])) for k, v in info.items()
            if ("publicdomain/zero" in v["license"] or "licenses/by/" in v["license"])
            and ("Music" in labels.get(k, "") or "Musical_instrument" in labels.get(k, ""))
            and not any(s in labels.get(k, "") for s in SKIP)]
    random.shuffle(cand)
    made = len(done)
    for k, lab, tags in cand:
        if made >= a.n:
            break
        if k in done:
            continue
        src = a.fsd / "FSD50K.eval_audio" / f"{k}.wav"
        dur = min(30.0, dsp.sb.probe_duration(src))
        if dur < 3:
            continue
        caption = f"{prompt_for(lab, tags)}, instrumental"
        body = {"dit": "acestep-v15-xl-sft", "lm": "acestep-5Hz-lm-1.7B",
                "params": {"task_type": "text2music", "caption": caption, "lyrics": "[Instrumental]",
                           "instrumental": True, "duration": max(10.0, dur), "inference_steps": 50,
                           "guidance_scale": 7.0, "shift": 3.0, "thinking": True, "use_cot_caption": False},
                "seeds": [5000 + made], "out_dir": str(out / "_raw")}
        try:
            r = httpx.post(f"{a.ace}/generate", json=body, timeout=3600)
            r.raise_for_status()
            raw = Path(r.json()["files"][0]["path"])
            dsp.process(raw, out / "gen" / f"{k}.ogg", post_for(dur))
            dsp.process(src, out / "real" / f"{k}.ogg", post_for(dur))
            raw.unlink(missing_ok=True)
        except Exception as ex:  # noqa: BLE001
            print(f"skip {k}: {ex}", flush=True)
            continue
        with open(manifest, "a") as fh:
            fh.write(json.dumps({"id": k, "label": lab, "caption": caption, "seconds": dur}) + "\n")
        made += 1
        print(f"{made}/{a.n}", flush=True)


if __name__ == "__main__":
    main()
