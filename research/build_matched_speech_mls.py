#!/usr/bin/env python3
"""Content-matched speech pairs from Multilingual LibriSpeech (CC-BY-4.0, facebook/multilingual_librispeech, test
split): for each clip, MOSS-TTS v1.5 says the same transcript in the same language, cloning the same speaker from a
DIFFERENT clip of theirs (so it cannot copy the clip). MLS is 16 kHz, so both sides are delivered at 16 kHz through
the MCP's dialogue chain: the speech detector judges the speech band, the top end is checked elsewhere.

Self-contained for an unattended run: starts its own TTS worker, restarts it if it dies, stops at --hours,
resumable. Writes ~/datasets/mls_matched/{real,gen}/<id>.ogg + manifest.jsonl (with a speaker group for CV).
  uv run --with numpy --with soundfile --with httpx --with pyarrow --with huggingface_hub \\
      research/build_matched_speech_mls.py --hours 7
"""
from __future__ import annotations

import argparse
import io
import json
import os
import random
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

import httpx
import soundfile as sf

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import dsp  # noqa: E402

LANGS = {"english": "en", "spanish": "es", "german": "de", "french": "fr", "italian": "it", "portuguese": "pt",
         "polish": "pl", "dutch": "nl"}
# (repo, file) of each language's test split; English MLS lives in its own repo (CC-BY-4.0 too, no "id" column)
SOURCES = {lang: ("facebook/multilingual_librispeech", f"{lang}/test-00000-of-00001.parquet") for lang in LANGS}
SOURCES["english"] = ("parler-tts/mls_eng", "data/test-00000-of-00001.parquet")
POST16 = {"format": "ogg", "loudness_lufs": -16.0, "true_peak_db": -1.0, "trim_silence": True, "fade_in_s": 0.005,
          "fade_out_s": 0.03, "channels": 1, "sample_rate": 16000, "bit_depth": 16, "limiter": True,
          "compressor": {"threshold_db": -24, "ratio": 3, "attack_ms": 5, "release_ms": 80}}


class Worker:
    """A private tts_worker.py on `port`, restarted when it stops answering."""

    def __init__(self, port: int, log: Path):
        self.url, self.port, self.log, self.proc = f"http://127.0.0.1:{port}", port, log, None

    def up(self) -> None:
        try:
            if httpx.get(f"{self.url}/health", timeout=5).status_code == 200:
                return
        except httpx.HTTPError:
            pass
        if self.proc:
            self.proc.kill()
        print("starting TTS worker", flush=True)
        self.proc = subprocess.Popen([str(HERE.parent / ".venv-mosstts/bin/python"), "tts_worker.py", "--port",
                                      str(self.port)], cwd=HERE, stdout=open(self.log, "a"), stderr=subprocess.STDOUT,
                                     env={**os.environ, "AUDIO_MCP_IDLE_S": "0", "PYTHONUNBUFFERED": "1"})
        for _ in range(120):
            time.sleep(2)
            try:
                if httpx.get(f"{self.url}/health", timeout=5).status_code == 200:
                    return
            except httpx.HTTPError:
                pass
        raise RuntimeError("TTS worker did not start")

    def speak(self, body: dict) -> dict:
        for attempt in range(2):
            self.up()
            try:
                r = httpx.post(f"{self.url}/speak", json=body, timeout=900)
                if r.status_code == 200:
                    return r.json()
                if r.status_code < 500:
                    raise ValueError(r.text[:300])
            except httpx.HTTPError as ex:
                print(f"  worker error: {ex}", flush=True)
            if self.proc:
                self.proc.kill()
                self.proc = None
        raise RuntimeError("TTS failed twice")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path.home() / "datasets/mls_matched")
    ap.add_argument("--per-lang", type=int, default=400)
    ap.add_argument("--hours", type=float, default=7.0)
    ap.add_argument("--port", type=int, default=8793)
    a = ap.parse_args()
    from huggingface_hub import hf_hub_download
    import pyarrow.parquet as pq

    deadline = time.time() + a.hours * 3600
    for d in ("real", "gen", "_raw", "_src"):
        (a.out / d).mkdir(parents=True, exist_ok=True)
    manifest = a.out / "manifest.jsonl"
    done = [json.loads(line) for line in manifest.read_text().splitlines()] if manifest.exists() else []
    per = defaultdict(int)
    for r in done:
        per[r["lang"]] += 1
    seen = {r["id"] for r in done}
    worker = Worker(a.port, a.out / "tts_worker.log")
    random.seed(17)
    # round-robin over languages so a short night still covers all of them
    queues = {}
    for lang in LANGS:
        f = hf_hub_download(*SOURCES[lang], repo_type="dataset")
        cols = [c for c in ("id", "original_path", "begin_time", "audio", "transcript", "speaker_id", "audio_duration")
                if c in pq.read_schema(f).names]
        t = pq.read_table(f, columns=cols).to_pylist()
        for row in t:
            if "id" not in row:  # English: build one from the source file and offset
                row["id"] = f"en_{Path(row['original_path']).stem}_{int(float(row['begin_time']) * 100)}"
        by_spk = defaultdict(list)
        for row in t:
            by_spk[row["speaker_id"]].append(row)
        clips = [(row, by_spk[row["speaker_id"]]) for row in t if 4 <= row["audio_duration"] <= 16
                 and len(by_spk[row["speaker_id"]]) > 1 and row["id"] not in seen]
        random.shuffle(clips)
        queues[lang] = clips
        print(f"{lang}: {len(t)} clips, {len(clips)} usable, {per[lang]} done", flush=True)

    made = 0
    while time.time() < deadline and any(queues[lg] and per[lg] < a.per_lang for lg in LANGS):
        for lang in LANGS:
            if time.time() >= deadline or not queues[lang] or per[lang] >= a.per_lang:
                continue
            row, same = queues[lang].pop()
            ref = random.choice([r for r in same if r["id"] != row["id"]])
            k = row["id"]
            try:
                src, refp = a.out / "_src" / f"{k}.wav", a.out / "_src" / f"{k}_ref.wav"
                for rr, p in ((row, src), (ref, refp)):
                    x, sr = sf.read(io.BytesIO(rr["audio"]["bytes"]), dtype="float32")
                    sf.write(p, x, sr)
                res = worker.speak({"items": [{"text": row["transcript"], "language": LANGS[lang],
                                               "reference": str(refp)}],
                                    "variants": 1, "seed": 9000 + made, "out_dir": str(a.out / "_raw")})
                raw = Path(res["files"][0]["path"])
                dsp.process(raw, a.out / "gen" / f"{k}.ogg", POST16)
                dsp.process(src, a.out / "real" / f"{k}.ogg", POST16)
                for p in (raw, src, refp):
                    p.unlink(missing_ok=True)
            except Exception as ex:  # noqa: BLE001  one bad clip must not stop the night
                print(f"skip {k}: {ex}", flush=True)
                continue
            with open(manifest, "a") as fh:
                fh.write(json.dumps({"id": k, "lang": lang, "speaker": row["speaker_id"], "group":
                                     f"{lang}_{row['speaker_id']}", "text": row["transcript"]}) + "\n")
            per[lang] += 1
            made += 1
            if made % 25 == 0:
                print(f"{time.strftime('%H:%M')} {dict(per)}", flush=True)
    if worker.proc:
        worker.proc.terminate()
    print(f"finished: {dict(per)}", flush=True)


if __name__ == "__main__":
    main()
