#!/usr/bin/env python3
"""Audio quality worker. Runs in its own container (workers/quality/Dockerfile).

Models (all allow commercial use):
  aesthetics  facebook/audiobox-aesthetics (CC-BY-4.0, Meta 2025): any audio -> 1..10 scores for
              PQ production quality (fidelity, clarity, artifacts: the "canned" axis), PC production complexity,
              CE content enjoyment, CU content usefulness. Speech, music and sound alike; 10 s windows, averaged.
  dnsmos      Microsoft DNSMOS (MIT, ONNX, CPU) for speech: SIG signal distortion, BAK background, OVRL overall,
              P808 MOS, all 1..5. Signal-level, so it works for any language.
  utmos       UTMOSv2 (MIT code + weights, sarulab; VoiceMOS 2024 winner) for speech: naturalness MOS 1..5 of
              synthetic speech - how much it sounds like TTS. Installed from the local clone ~/UTMOSv2.
  asr         openai/whisper-large-v3-turbo (MIT) for speech: transcript + detected language; with the
              expected text, character / word error rate (mispronounced, skipped or invented words).

POST /assess {path, speech: bool, expected_text, language} -> {"aesthetics", "dnsmos"?, "asr"?, "elapsedS"}
GET  /health -> {"ok", "loaded"}
"""
from __future__ import annotations

import argparse
import re
import time
import unicodedata

import numpy as np
import soundfile as sf
import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from worker_common import Idle, control

ASR_MODEL = "openai/whisper-large-v3-turbo"


class Req(BaseModel):
    path: str
    speech: bool = False
    expected_text: str | None = None
    language: str | None = None  # whisper language code; None = detect


idle = Idle()
models: dict = {}
app = FastAPI()
control(app, idle)


def aes():
    if "aes" not in models:
        from audiobox_aesthetics.infer import initialize_predictor

        print("loading audiobox-aesthetics ...", flush=True)
        models["aes"] = initialize_predictor()
        idle.loaded = True
    return models["aes"]


def asr():
    if "asr" not in models:
        import torch
        from transformers import pipeline

        print(f"loading {ASR_MODEL} ...", flush=True)
        models["asr"] = pipeline("automatic-speech-recognition", model=ASR_MODEL, dtype=torch.bfloat16,
                                 device="cuda")
        idle.loaded = True
    return models["asr"]


def utmos():
    if "utmos" not in models:
        import utmosv2

        print("loading UTMOSv2 ...", flush=True)
        models["utmos"] = utmosv2.create_model(pretrained=True, device="cuda")
        idle.loaded = True
    return models["utmos"]


def read_audio(path: str) -> tuple[np.ndarray, int]:
    """[samples, channels] float32 + rate; formats libsndfile cannot read (m4a, aac...) go through ffmpeg."""
    try:
        return sf.read(path, always_2d=True, dtype="float32")
    except sf.LibsndfileError:
        import subprocess
        import tempfile

        with tempfile.NamedTemporaryFile(suffix=".wav") as t:
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", path, "-c:a", "pcm_f32le", t.name], check=True)
            return sf.read(t.name, always_2d=True, dtype="float32")


def resample16k(x: np.ndarray, sr: int) -> np.ndarray:
    import librosa

    mono = x.mean(axis=1) if x.ndim == 2 else x
    mono = mono / max(1.0, float(np.abs(mono).max()))  # DNSMOS rejects samples over full scale
    y = librosa.resample(mono.astype(np.float32), orig_sr=sr, target_sr=16000) if sr != 16000 else mono
    return np.clip(y, -1.0, 1.0)  # resampling can overshoot again


def norm_text(s: str) -> str:
    s = unicodedata.normalize("NFKC", s).lower()
    s = "".join(" " if unicodedata.category(c)[0] in "PSZ" else c for c in s)
    return re.sub(r"\s+", " ", re.sub(r"\[pause [\d.]+s\]", " ", s)).strip()


def edit_distance(a: list, b: list) -> int:
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


@app.get("/health")
def health():
    return {"ok": True, "loaded": bool(models), "models": sorted(models)}


@app.post("/assess")
def assess(r: Req):
    import torch

    with idle.busy:
        idle.touch()
        t0 = time.time()
        try:
            x, sr = read_audio(r.path)
            if len(x) < sr * 0.1:
                raise HTTPException(400, "audio shorter than 0.1 s")
            out: dict = {}
            row = aes().forward([{"path": torch.from_numpy(x.T.copy()), "sample_rate": sr}])[0]
            out["aesthetics"] = {k: round(float(v), 2) for k, v in row.items()}
            if r.speech or r.expected_text:
                y = resample16k(x, sr)
                from speechmos import dnsmos

                d = dnsmos.run(y, 16000)
                out["dnsmos"] = {k: round(float(v), 2) for k, v in d.items() if isinstance(v, (int, float))}
                out["utmos"] = round(float(utmos().predict(data=torch.from_numpy(y.copy()), sr=16000, num_workers=0,
                                                            verbose=False)), 2)
                kw = {"task": "transcribe", **({"language": r.language} if r.language else {})}
                res = asr()({"raw": y, "sampling_rate": 16000}, return_timestamps=len(y) > 30 * 16000,
                            return_language=True, generate_kwargs=kw)
                chunks = res.get("chunks") or []
                lang = r.language or next((c.get("language") for c in chunks if c.get("language")), None)
                a = {"transcript": res["text"].strip(), "language": lang,
                     "charsPerSecond": round(len(norm_text(res["text"]).replace(" ", "")) / (len(y) / 16000), 1)}
                if r.expected_text:
                    ref, hyp = norm_text(r.expected_text), norm_text(res["text"])
                    a["cer"] = round(edit_distance(list(ref), list(hyp)) / max(1, len(ref)), 3)
                    a["wer"] = round(edit_distance(ref.split(), hyp.split()) / max(1, len(ref.split())), 3)
                out["asr"] = a
        except HTTPException:
            raise
        except Exception as ex:
            raise HTTPException(500, f"quality: {ex}")
        finally:
            idle.touch()
        out["elapsedS"] = round(time.time() - t0, 1)
        return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8774)
    ap.add_argument("--host", default="127.0.0.1", help="0.0.0.0 inside a container")
    a = ap.parse_args()
    uvicorn.run(app, host=a.host, port=a.port)
