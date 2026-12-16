#!/usr/bin/env python3
"""Content-matched real/generated pairs for training and honestly evaluating the AI-artifact detector.

For each sampled FSD50K CC0/CC-BY non-music, non-speech clip, MOSS-SoundEffect v2 renders the same thing (prompt
from its FSD label + tags, same duration up to 30 s, the MCP's production settings: hi-fi tags, 50 steps), and BOTH
the real clip and the generated one go through the identical delivery chain (dsp.process: silence trim, fades,
-16 LUFS peak-capped, ogg q6). Whatever still separates them is the generator, not the content or the processing.

  a running stack (docker compose up -d), then:
  uv run --with numpy --with soundfile --with httpx research/build_matched_set.py --n 600
Writes ~/datasets/fsd50k/matched/{real,gen}/<fsd id>.ogg and manifest.jsonl (resumable).
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import re
import sys
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import dsp  # noqa: E402

HOME = Path.home()
SKIP = ("Music", "Musical_instrument", "Speech", "speaking", "Singing", "Conversation", "Chatter", "Laughter",
        "Crying", "Screaming", "Whispering", "Giggle", "Shout", "Yell", "Human_voice")
HIFI = ", high fidelity 48 kHz studio recording, crisp, detailed transients, full bandwidth, sharp and present"
HIFI_NEG = "muffled, dull, lo-fi, low quality, low bitrate, telephone, band-limited, underwater"
POST = {"format": "ogg", "loudness_lufs": -16.0, "true_peak_db": -1.0, "trim_silence": True, "fade_in_s": 0.005,
        "fade_out_s": 0.02, "sample_rate": 48000, "bit_depth": 16}


def prompt_for(label_list: str, tags: list[str]) -> str:
    words = [w.replace("_", " ").lower() for w in label_list.split(",")[:2]]
    words = [re.sub(r"\(.*?\)", "", w).replace(" and ", ", ").strip() for w in words]
    extra = [t.lower() for t in tags if re.fullmatch(r"[a-zA-Z][a-zA-Z-]{2,15}", t)][:4]
    return ", ".join(dict.fromkeys(words + extra))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fsd", type=Path, default=HOME / "datasets/fsd50k")
    ap.add_argument("--n", type=int, default=600)
    ap.add_argument("--moss", default="http://127.0.0.1:8781")
    ap.add_argument("--batch", type=int, default=32, help="items per worker request")
    a = ap.parse_args()
    random.seed(7)
    out = a.fsd / "matched"
    (out / "real").mkdir(parents=True, exist_ok=True)
    (out / "gen").mkdir(parents=True, exist_ok=True)
    manifest = out / "manifest.jsonl"
    done = {json.loads(line)["id"] for line in manifest.read_text().splitlines()} if manifest.exists() else set()

    info = json.loads((a.fsd / "FSD50K.metadata/eval_clips_info_FSD50K.json").read_text())
    with open(a.fsd / "FSD50K.ground_truth/eval.csv", newline="") as fh:
        labels = {row["fname"]: row["labels"] for row in csv.DictReader(fh)}
    pool = []
    for k, v in info.items():
        lab = labels.get(k, "")
        if not ("publicdomain/zero" in v["license"] or "licenses/by/" in v["license"]) or any(s in lab for s in SKIP):
            continue
        dur = dsp.sb.probe_duration(a.fsd / "FSD50K.eval_audio" / f"{k}.wav")
        if 0.5 <= dur:
            pool.append((k, lab, v.get("tags", []), min(30.0, dur)))
    random.shuffle(pool)
    todo = [p for p in pool if p[0] not in done][: max(0, a.n - len(done))]
    print(f"{len(pool)} eligible clips, {len(done)} pairs done, {len(todo)} to render")

    for start in range(0, len(todo), a.batch):
        chunk = todo[start: start + a.batch]
        body = {"items": [{"prompt": prompt_for(lab, tags) + HIFI, "negative_prompt": HIFI_NEG, "seconds": dur,
                           "variants": 1} for _, lab, tags, dur in chunk],
                "steps": 50, "cfg_scale": 4.0, "sigma_shift": 5.0, "seed": 1000 + start,
                "out_dir": str(out / "_raw")}
        r = httpx.post(f"{a.moss}/generate", json=body, timeout=3600)
        r.raise_for_status()
        for f in r.json()["files"]:
            k, lab, tags, dur = chunk[f["item"]]
            try:
                post = {**POST, "max_seconds": dur}
                dsp.process(Path(f["path"]), out / "gen" / f"{k}.ogg", post)
                dsp.process(a.fsd / "FSD50K.eval_audio" / f"{k}.wav", out / "real" / f"{k}.ogg", post)
            except Exception as ex:  # noqa: BLE001  a silent take etc.: skip the pair
                print(f"skip {k}: {ex}")
                continue
            with open(manifest, "a") as fh:
                fh.write(json.dumps({"id": k, "label": lab, "prompt": prompt_for(lab, tags), "seconds": dur}) + "\n")
            Path(f["path"]).unlink(missing_ok=True)
        print(f"{min(start + a.batch, len(todo))}/{len(todo)}", flush=True)


if __name__ == "__main__":
    main()
