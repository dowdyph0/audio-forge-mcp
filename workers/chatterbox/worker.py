#!/usr/bin/env python3
"""Chatterbox Multilingual worker (speech, default engine). Runs in its own container (workers/chatterbox/Dockerfile).

ResembleAI Chatterbox Multilingual (MIT): 23 languages, zero-shot voice cloning from a short reference, the best
ranked open-weight model in human-preference TTS arenas (2026). 24 kHz output; every file carries Resemble's
imperceptible Perth watermark. Installed with --no-deps (it pins torch 2.6, which has no aarch64 CUDA build).

POST /speak {items: [{text, language, reference, exaggeration?, cfg_weight?}], variants, seed, exaggeration, cfg_weight, temperature,
             repetition_penalty, min_p, top_p, out_dir}
     -> {"files": [{"path", "sampleRate", "seed", "item", "variant"}], "elapsedS"}
GET  /health -> {"ok", "loaded", "languages"}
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


class Item(BaseModel):
    text: str = Field(min_length=1, max_length=5000)
    language: str = "es"
    reference: str | None = None  # local audio to clone (best in the same language as the text)
    exaggeration: float | None = Field(None, ge=0, le=2)  # per line (a character's saved delivery); None = request's
    cfg_weight: float | None = Field(None, ge=0, le=1)


class Req(BaseModel):
    items: list[Item] = Field(min_length=1, max_length=64)
    variants: int = Field(1, ge=1, le=8)
    seed: int = 0
    exaggeration: float = Field(0.5, ge=0, le=2)
    cfg_weight: float = Field(0.5, ge=0, le=1)
    temperature: float = Field(0.8, gt=0, le=2)
    repetition_penalty: float = Field(2.0, ge=1, le=3)
    min_p: float = Field(0.05, ge=0, le=1)
    top_p: float = Field(1.0, gt=0, le=1)
    out_dir: str


idle = Idle()
model = None
app = FastAPI()
control(app, idle)


def load():
    global model
    if model is None:
        from chatterbox.mtl_tts import ChatterboxMultilingualTTS

        print("loading Chatterbox Multilingual ...", flush=True)
        model = ChatterboxMultilingualTTS.from_pretrained(device="cuda")
        idle.loaded = True
    return model


@app.get("/health")
def health():
    from chatterbox.mtl_tts import SUPPORTED_LANGUAGES

    return {"ok": True, "loaded": model is not None, "languages": sorted(SUPPORTED_LANGUAGES)}


@app.post("/speak")
def speak(r: Req):
    import torch
    from chatterbox.mtl_tts import SUPPORTED_LANGUAGES

    for it in r.items:
        if it.language not in SUPPORTED_LANGUAGES:
            raise HTTPException(400, f"unsupported language {it.language!r}; use one of {sorted(SUPPORTED_LANGUAGES)}")
    with idle.busy:
        idle.touch()
        t0 = time.time()
        try:
            m = load()
            out = Path(r.out_dir)
            out.mkdir(parents=True, exist_ok=True)
            files = []
            for i, it in enumerate(r.items):
                for v in range(r.variants):
                    seed = r.seed + i * r.variants + v
                    torch.manual_seed(seed)
                    torch.cuda.manual_seed_all(seed)
                    w = m.generate(it.text, language_id=it.language, audio_prompt_path=it.reference,
                                   exaggeration=r.exaggeration if it.exaggeration is None else it.exaggeration,
                                   cfg_weight=r.cfg_weight if it.cfg_weight is None else it.cfg_weight,
                                   temperature=r.temperature,
                                   repetition_penalty=r.repetition_penalty, min_p=r.min_p, top_p=r.top_p)
                    path = out / f"raw_{i:02d}_{v:02d}.wav"
                    sf.write(path, w.squeeze(0).float().cpu().numpy(), m.sr, subtype="FLOAT")
                    files.append({"path": str(path), "sampleRate": m.sr, "seed": seed, "item": i, "variant": v})
        except Exception as ex:
            raise HTTPException(500, f"chatterbox: {ex}")
        finally:
            idle.touch()
        return {"files": files, "elapsedS": round(time.time() - t0, 1)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8775)
    ap.add_argument("--host", default="127.0.0.1", help="0.0.0.0 inside a container")
    a = ap.parse_args()
    uvicorn.run(app, host=a.host, port=a.port)
