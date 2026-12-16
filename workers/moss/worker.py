#!/usr/bin/env python3
"""MOSS-SoundEffect v2 worker (sound effects). Runs in its own container (workers/moss/Dockerfile).

POST /generate {items: [{prompt, negative_prompt, seconds, variants, duration_hint}],
                steps, cfg_scale, sigma_shift, seed, out_dir}
     -> {"files": [{"path", "sampleRate", "seed", "item", "variant"}], "elapsedS"}
GET  /health  -> {"ok", "loaded", "model"}
Pipeline API: MOSS-TTS/moss_soundeffect_v2/pipeline_moss_soundeffect.py (__call__). Same model settings as
sfx_batch.Moss2Backend: bf16, up to 4 prompts per call mixed across items (the DiT always denoises a 30 s
latent, so 4 clips cost about the same as 2 on the GB10). The seed of a call is seed + its first clip index.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import soundfile as sf
import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from worker_common import Idle, control

MODEL = "OpenMOSS-Team/MOSS-SoundEffect-v2.0"
MAX_S = 30.0
BATCH = 4
# the model ignores very short duration hints and the latent is 30 s anyway: return at least this much and
# let the gateway trim the silence and cap at the requested length
MIN_RETURN_S = 4.0


class Item(BaseModel):
    prompt: str
    negative_prompt: str = ""
    seconds: float = Field(5.0, ge=0.5, le=MAX_S)
    variants: int = Field(1, ge=1, le=16)
    duration_hint: bool = True  # append " duration: X.Xs" to the prompt (training convention)


class Req(BaseModel):
    items: list[Item] = Field(min_length=1, max_length=64)
    steps: int = Field(50, ge=1, le=200)
    cfg_scale: float = 4.0
    sigma_shift: float = 5.0
    seed: int = 0
    out_dir: str


idle = Idle()
pipe = None
app = FastAPI()
control(app, idle)


def load():
    global pipe
    if pipe is None:
        import torch
        from moss_soundeffect_v2 import MossSoundEffectPipeline

        print(f"loading {MODEL} ...", flush=True)
        pipe = MossSoundEffectPipeline.from_pretrained(MODEL, torch_dtype=torch.bfloat16, device="cuda")
        idle.loaded = True
    return pipe


@app.get("/health")
def health():
    return {"ok": True, "loaded": pipe is not None, "model": MODEL}


@app.post("/generate")
def generate(r: Req):
    with idle.busy:
        idle.touch()
        t0 = time.time()
        p = load()
        out = Path(r.out_dir)
        out.mkdir(parents=True, exist_ok=True)
        clips = [(i, v, it) for i, it in enumerate(r.items) for v in range(it.variants)]
        files = []
        try:
            for start in range(0, len(clips), BATCH):
                chunk = clips[start:start + BATCH]
                ret = [max(it.seconds, MIN_RETURN_S) for _, _, it in chunk]
                audio = p(prompt=[it.prompt.strip() + (f" duration: {round(it.seconds, 1):.1f}s"
                                                       if it.duration_hint else "") for _, _, it in chunk],
                          append_duration_suffix=False, negative_prompt=[it.negative_prompt for _, _, it in chunk],
                          seconds=ret, num_inference_steps=r.steps, cfg_scale=r.cfg_scale,
                          sigma_shift=r.sigma_shift, seed=r.seed + start)  # (B, C, T) cropped to the longest
                for (i, v, _), s, a in zip(chunk, ret, audio.detach().float().cpu().numpy()):
                    path = out / f"raw_{i:02d}_{v:02d}.wav"
                    sf.write(path, a[:, :int(s * p.sample_rate)].T, p.sample_rate, subtype="FLOAT")
                    files.append({"path": str(path), "sampleRate": p.sample_rate, "seed": r.seed + start,
                                  "item": i, "variant": v})
        except Exception as ex:
            raise HTTPException(500, f"moss2: {ex}")
        finally:
            idle.touch()
        return {"files": files, "elapsedS": round(time.time() - t0, 1)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8771)
    ap.add_argument("--host", default="127.0.0.1", help="0.0.0.0 inside a container")
    a = ap.parse_args()
    uvicorn.run(app, host=a.host, port=a.port)
