#!/usr/bin/env python3
"""MOSS-TTS worker (speech). Runs in its own container (workers/tts/Dockerfile). (torch cu130, transformers 5.0.0,
torchcodec; MOSS-TTS pins transformers 5 while moss2 needs 4.57).

Models (Apache-2.0, OpenMOSS; remote code from their HF repos, the same files as ~/MOSS-TTS):
  tts    OpenMOSS-Team/MOSS-TTS-Local-Transformer-v1.5  4B, 48 kHz stereo, 31 languages, voice cloning,
         [pause X.Ys] tags, duration control (12.5 tokens per second)
  voice  OpenMOSS-Team/MOSS-VoiceGenerator               1.7B, a voice from a text description (no reference)

POST /speak  {items: [{text, language, reference, tokens}], variants, seed, audio_temperature, audio_top_p,
              audio_top_k, audio_repetition_penalty, max_new_tokens, out_dir}
POST /design {items: [{text, instruction}], variants, seed, audio_temperature, ..., out_dir}
     -> {"files": [{"path", "sampleRate", "seed", "item", "variant"}], "elapsedS"}
GET  /health -> {"ok", "loaded", "models", "languages"}
Sampling defaults are each model card's recommendation. Every take gets its own seed (seed + take index).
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

MODELS = {"tts": "OpenMOSS-Team/MOSS-TTS-Local-Transformer-v1.5", "voice": "OpenMOSS-Team/MOSS-VoiceGenerator"}
# model card recommendations: (audio_temperature, audio_top_p, audio_top_k, audio_repetition_penalty)
SAMPLING = {"tts": (1.7, 0.8, 25, 1.0), "voice": (1.5, 0.6, 50, 1.1)}
SEED_ATTEMPTS = 4  # reseeds per take before the request fails
LANGUAGES = {
    "zh": "Chinese", "yue": "Cantonese", "en": "English", "ar": "Arabic", "cs": "Czech", "da": "Danish",
    "nl": "Dutch", "fi": "Finnish", "fr": "French", "de": "German", "el": "Greek", "he": "Hebrew", "hi": "Hindi",
    "hu": "Hungarian", "it": "Italian", "ja": "Japanese", "ko": "Korean", "mk": "Macedonian", "ms": "Malay",
    "fa": "Persian", "pl": "Polish", "pt": "Portuguese", "ro": "Romanian", "ru": "Russian", "es": "Spanish",
    "sw": "Swahili", "sv": "Swedish", "tl": "Tagalog", "th": "Thai", "tr": "Turkish", "vi": "Vietnamese",
}


class Item(BaseModel):
    text: str = Field(min_length=1, max_length=5000)
    language: str | None = None   # code (es) or name (Spanish)
    reference: str | None = None  # local audio path to clone
    tokens: int | None = Field(None, ge=1, le=4096)  # target length, 12.5 per second
    instruction: str | None = None  # /design: the voice description


class Req(BaseModel):
    items: list[Item] = Field(min_length=1, max_length=64)
    variants: int = Field(1, ge=1, le=8)
    seed: int = 0
    audio_temperature: float | None = None
    audio_top_p: float | None = None
    audio_top_k: int | None = None
    audio_repetition_penalty: float | None = None
    max_new_tokens: int = Field(4096, ge=16, le=8192)
    out_dir: str


idle = Idle()
loaded: dict[str, tuple] = {}  # kind -> (processor, model)
app = FastAPI()
control(app, idle)


def load(kind: str):
    if kind not in loaded:
        import torch
        from transformers import AutoModel, AutoProcessor

        torch.backends.cuda.enable_cudnn_sdp(False)  # broken cuDNN SDPA on some CUDA/torch combos (model card)
        name = MODELS[kind]
        print(f"loading {name} ...", flush=True)
        kw = {"normalize_inputs": True} if kind == "voice" else {}
        proc = AutoProcessor.from_pretrained(name, trust_remote_code=True, **kw)
        proc.audio_tokenizer = proc.audio_tokenizer.to("cuda")
        model = AutoModel.from_pretrained(name, trust_remote_code=True, attn_implementation="sdpa",
                                          torch_dtype=torch.bfloat16).to("cuda").eval()
        loaded[kind] = (proc, model)
        idle.loaded = True
    return loaded[kind]


def language_name(lang: str | None) -> str | None:
    if not lang:
        return None
    if lang.lower() in LANGUAGES:
        return LANGUAGES[lang.lower()]
    names = {v.lower(): v for v in LANGUAGES.values()}
    if lang.lower() in names:
        return names[lang.lower()]
    raise HTTPException(400, f"unsupported language {lang!r}; use one of {sorted(LANGUAGES)}")


def render(kind: str, r: Req) -> dict:
    import torch

    with idle.busy:
        idle.touch()
        t0 = time.time()
        try:
            proc, model = load(kind)
            temp, top_p, top_k, rep = SAMPLING[kind]
            out = Path(r.out_dir)
            out.mkdir(parents=True, exist_ok=True)
            sr = proc.model_config.sampling_rate
            files = []
            for i, it in enumerate(r.items):
                if kind == "tts":
                    msg = proc.build_user_message(
                        text=it.text, language=language_name(it.language),
                        **({"reference": [it.reference]} if it.reference else {}),
                        **({"tokens": it.tokens} if it.tokens else {}))
                else:
                    msg = proc.build_user_message(text=it.text, instruction=it.instruction or "")
                batch = proc([[msg]], mode="generation")
                for v in range(r.variants):
                    # some seeds decode to no audio (IndexError / split_with_sizes): reseed this take only
                    for attempt in range(SEED_ATTEMPTS):
                        seed = r.seed + i * r.variants + v + attempt * 100003
                        torch.manual_seed(seed)
                        torch.cuda.manual_seed_all(seed)
                        try:
                            with torch.no_grad():
                                outputs = model.generate(
                                    input_ids=batch["input_ids"].to("cuda"),
                                    attention_mask=batch["attention_mask"].to("cuda"),
                                    max_new_tokens=r.max_new_tokens,
                                    **({"do_sample": True} if kind == "tts" else {}),  # VoiceGenerator samples itself
                                    audio_temperature=r.audio_temperature if r.audio_temperature is not None else temp,
                                    audio_top_p=r.audio_top_p if r.audio_top_p is not None else top_p,
                                    audio_top_k=r.audio_top_k if r.audio_top_k is not None else top_k,
                                    audio_repetition_penalty=r.audio_repetition_penalty if r.audio_repetition_penalty
                                    is not None else rep)
                            msgs = [m for m in proc.decode(outputs) if m is not None]
                            audio = msgs[0].audio_codes_list[0].float().cpu()
                            break
                        except torch.cuda.OutOfMemoryError:
                            raise
                        except (IndexError, RuntimeError, ValueError) as ex:
                            print(f"item {i + 1} take {v + 1} seed {seed}: {ex!r}, reseeding", flush=True)
                            if attempt == SEED_ATTEMPTS - 1:
                                raise RuntimeError(f"no audio for item {i + 1} after {SEED_ATTEMPTS} seeds: {ex}")
                    audio = audio.unsqueeze(0) if audio.dim() == 1 else audio  # voice: mono 1-D; tts: [2, n]
                    path = out / f"raw_{i:02d}_{v:02d}.wav"
                    sf.write(path, audio.numpy().T, sr, subtype="FLOAT")
                    files.append({"path": str(path), "sampleRate": sr, "seed": seed, "item": i, "variant": v})
        except HTTPException:
            raise
        except Exception as ex:
            raise HTTPException(500, f"moss-tts: {ex}")
        finally:
            idle.touch()
        return {"files": files, "elapsedS": round(time.time() - t0, 1)}


@app.get("/health")
def health():
    return {"ok": True, "loaded": bool(loaded), "models": {k: k in loaded for k in MODELS},
            "languages": LANGUAGES}


@app.post("/speak")
def speak(r: Req):
    return render("tts", r)


@app.post("/design")
def design(r: Req):
    return render("voice", r)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8773)
    ap.add_argument("--host", default="127.0.0.1", help="0.0.0.0 inside a container")
    a = ap.parse_args()
    uvicorn.run(app, host=a.host, port=a.port)
