#!/usr/bin/env python3
"""ACE-Step 1.5 worker (music). Runs in its own container (workers/ace/Dockerfile).

POST /generate {dit, lm, lm_backend, lora, lora_scale, params: {GenerationParams fields},
                config: {GenerationConfig fields}, seeds: [int], out_dir}
     -> {"files": [{"path", "sampleRate", "seed", "variant"}], "lmMetadata", "timeCosts", "elapsedS"}
POST /lm/create     {lm, query, instrumental, vocal_language, temperature, top_k, top_p, repetition_penalty}
POST /lm/format     {lm, caption, lyrics, user_metadata, temperature, top_k, top_p, repetition_penalty}
POST /lm/understand {dit, lm, audio, temperature, top_k, top_p, repetition_penalty}
     -> the CreateSampleResult / FormatSampleResult / UnderstandResult fields (caption, lyrics, bpm, keyscale...)
GET  /health  -> {"ok", "loaded", "dit", "lm", "lora", "dits", "lms", "tasks", "languages"}
`params` / `config` take any field of acestep.inference.GenerationParams / GenerationConfig (unknown keys
are a 400), so every ACE-Step option reaches the model. The DiT, LM and LoRA are loaded on first use and
reloaded only when a request names another one (DiT/LM: ~1 min). lm = null runs the DiT alone.
API: ACE-Step-1.5/docs/en/INFERENCE.md; same setup as gen_music.AceStep.
"""
from __future__ import annotations

import argparse
import dataclasses
import os
import time
from pathlib import Path

import soundfile as sf
import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from worker_common import Idle, control

ROOT = os.environ.get("ACESTEP_ROOT", str(Path.home() / "ACE-Step-1.5"))
os.environ.setdefault("ACESTEP_PROJECT_ROOT", ROOT)
# the GB10's unified memory reads as ~3 GB "free VRAM" once loaded, so ACE-Step would VAE-decode in small
# tiles with audible seams; 512 is its own large-GPU size (see gen_music.py)
os.environ.setdefault("ACESTEP_VAE_DECODE_CHUNK_SIZE", "512")
CKPT = Path(os.environ.get("ACESTEP_CHECKPOINTS_DIR", Path(ROOT) / "checkpoints"))
BATCH = 4  # variants per generate_music call


class Req(BaseModel):
    dit: str = "acestep-v15-xl-sft"
    lm: str | None = "acestep-5Hz-lm-1.7B"
    lm_backend: str = "vllm"
    lora: str | None = None  # adapter directory (peft) or None
    lora_scale: float = 1.0
    params: dict = {}
    config: dict = {}
    seeds: list[int]
    out_dir: str


class LmReq(BaseModel):
    lm: str = "acestep-5Hz-lm-1.7B"
    lm_backend: str = "vllm"
    dit: str = "acestep-v15-xl-sft"  # /lm/understand needs the DiT's VAE to turn audio into codes
    query: str = ""
    instrumental: bool = False
    vocal_language: str | None = None
    caption: str = ""
    lyrics: str = ""
    user_metadata: dict | None = None
    audio: str | None = None
    temperature: float = 0.85
    top_k: int | None = None
    top_p: float | None = None
    repetition_penalty: float = 1.0


idle = Idle()
state = {"dit": None, "lm": None, "dit_name": None, "lm_name": None, "lora": None, "lora_scale": None}
app = FastAPI()
control(app, idle)


def downloaded(prefix: str) -> list[str]:
    return sorted(p.name for p in CKPT.iterdir() if p.is_dir() and p.name.startswith(prefix)) if CKPT.is_dir() else []


def ok(msg: str, what: str) -> None:
    if not str(msg).startswith(("✅", "⚠")):
        raise RuntimeError(f"{what}: {msg}")


def unified_free_vram_gb(device_index: int = 0) -> float:
    """Free memory for CUDA on a unified-memory GPU (GB10): the system's MemAvailable (page cache is reclaimable)
    plus the torch allocator's cached-but-unused blocks. ACE-Step's own version uses cudaMemGetInfo, which on the
    GB10 reports only MemFree: with ~70 GB of page cache it said 3.7 GB free with 118 GB available, and its
    pre-flight check refused every 210 s track after the first few (2026-10-26, 12 jobs failed)."""
    import torch

    with open("/proc/meminfo") as fh:
        avail = next(int(line.split()[1]) * 1024 for line in fh if line.startswith("MemAvailable:"))
    cache = max(0, torch.cuda.memory_reserved(device_index) - torch.cuda.memory_allocated(device_index))
    return (avail + cache) / 2**30


def patch_unified_memory() -> None:
    import importlib

    import torch

    if not getattr(torch.cuda.get_device_properties(0), "is_integrated", False):
        return
    for mod in ("acestep.gpu_config", "acestep.core.generation.handler.generate_music",
                "acestep.core.generation.handler.generate_music_decode",
                "acestep.core.generation.handler.memory_utils"):
        importlib.import_module(mod).get_effective_free_vram_gb = unified_free_vram_gb
    print(f"unified memory GPU: free VRAM = MemAvailable ({unified_free_vram_gb():.1f} GB now)", flush=True)


def load_dit(dit: str):
    if state["dit"] is None:
        patch_unified_memory()
    if state["dit_name"] != dit:
        from acestep.handler import AceStepHandler

        print(f"loading DiT {dit} ...", flush=True)
        h = state["dit"] or AceStepHandler()
        state.update(dit_name=None, lora=None, lora_scale=None)  # a reload drops the adapter
        status, good = h.initialize_service(project_root=ROOT, config_path=dit, device="cuda")
        if not good:
            raise RuntimeError(f"DiT {dit}: {status}")
        state["dit"], state["dit_name"] = h, dit
    idle.loaded = True
    return state["dit"]


def load_lm(lm: str, lm_backend: str):
    if state["lm_name"] != lm:
        from acestep.llm_inference import LLMHandler
        from acestep.model_downloader import ensure_lm_model

        good, msg = ensure_lm_model(lm, CKPT)
        if not good:
            raise RuntimeError(f"LM {lm}: {msg}")
        print(f"loading LM {lm} ...", flush=True)
        h = state["lm"] or LLMHandler()
        state["lm_name"] = None
        # nano-vllm falls back to the PyTorch backend by itself if it cannot start on this GPU
        status, good = h.initialize(checkpoint_dir=str(CKPT), lm_model_path=lm, backend=lm_backend, device="cuda")
        if not good:
            raise RuntimeError(f"LM {lm}: {status}")
        state["lm"], state["lm_name"] = h, lm
    idle.loaded = True
    return state["lm"]


def apply_lora(dit, lora: str | None, scale: float) -> None:
    if state["lora"] != lora:
        if state["lora"]:
            ok(dit.unload_lora(), "unload LoRA")
            state.update(lora=None, lora_scale=None)
        if lora:
            print(f"loading LoRA {lora} ...", flush=True)
            ok(dit.load_lora(lora), f"LoRA {lora}")
            ok(dit.set_use_lora(True), "enable LoRA")
            state["lora"] = lora
    if lora and state["lora_scale"] != scale:
        ok(dit.set_lora_scale(scale), "LoRA scale")
        state["lora_scale"] = scale


def check_fields(cls, d: dict, what: str) -> None:
    unknown = set(d) - {f.name for f in dataclasses.fields(cls)}
    if unknown:
        raise HTTPException(400, f"unknown {what} field(s): {', '.join(sorted(unknown))}")


@app.get("/health")
def health():
    from acestep.constants import TASK_TYPES, TASK_TYPES_TURBO, VALID_LANGUAGES

    return {"ok": True, "loaded": state["dit_name"] is not None, "dit": state["dit_name"], "lm": state["lm_name"],
            "lora": state["lora"], "loraScale": state["lora_scale"],
            "dits": downloaded("acestep-v15"), "lms": downloaded("acestep-5Hz-lm"), "tasks": TASK_TYPES,
            "tasksTurbo": TASK_TYPES_TURBO, "languages": VALID_LANGUAGES}


@app.post("/generate")
def generate(r: Req):
    from acestep.inference import GenerationConfig, GenerationParams, generate_music

    check_fields(GenerationParams, r.params, "params")
    check_fields(GenerationConfig, r.config, "config")
    with idle.busy:
        idle.touch()
        t0 = time.time()
        try:
            dit = load_dit(r.dit)
            lm = load_lm(r.lm, r.lm_backend) if r.lm else None
            apply_lora(dit, r.lora, r.lora_scale)
            params = GenerationParams(**{**r.params, "thinking": bool(lm) and r.params.get("thinking", True)})
            out = Path(r.out_dir)
            out.mkdir(parents=True, exist_ok=True)
            files, lm_meta, costs, todo = [], [], [], list(r.seeds)
            while todo:
                chunk = todo[:BATCH]
                config = GenerationConfig(**{"allow_lm_batch": True, **r.config, "batch_size": len(chunk),
                                             "use_random_seed": False, "seeds": chunk, "audio_format": "wav"})
                res = generate_music(dit, lm, params, config, save_dir=None)
                if not res.success:
                    raise RuntimeError(res.error or res.status_message)
                done = res.audios[:len(chunk)]  # its memory guard may shrink the batch: call again for the rest
                if not done:
                    raise RuntimeError("ACE-Step returned no audio")
                for a, seed in zip(done, chunk):
                    v = len(files)
                    path = out / f"raw_{v:02d}.wav"
                    sf.write(path, a["tensor"].float().cpu().numpy().T, a["sample_rate"], subtype="FLOAT")
                    files.append({"path": str(path), "sampleRate": a["sample_rate"], "seed": seed, "variant": v})
                lm_meta.append(res.extra_outputs.get("lm_metadata"))
                costs.append(res.extra_outputs.get("time_costs"))
                todo = todo[len(done):]
        except HTTPException:
            raise
        except Exception as ex:
            raise HTTPException(500, f"ace-step: {ex}")
        finally:
            idle.touch()
        return {"files": files, "lmMetadata": jsonable(lm_meta), "timeCosts": jsonable(costs),
                "elapsedS": round(time.time() - t0, 1)}


def lm_call(fn):
    with idle.busy:
        idle.touch()
        try:
            res = fn()
        except Exception as ex:
            raise HTTPException(500, f"ace-step LM: {ex}")
        finally:
            idle.touch()
    d = jsonable(dataclasses.asdict(res))
    if not d.get("success", True):
        raise HTTPException(500, f"ace-step LM: {d.get('error') or d.get('status_message')}")
    return d


def sampling(r: LmReq) -> dict:
    return {"temperature": r.temperature, "top_k": r.top_k, "top_p": r.top_p,
            "repetition_penalty": r.repetition_penalty}


@app.post("/lm/create")
def lm_create(r: LmReq):
    from acestep.inference import create_sample

    return lm_call(lambda: create_sample(load_lm(r.lm, r.lm_backend), r.query, instrumental=r.instrumental,
                                         vocal_language=r.vocal_language, **sampling(r)))


@app.post("/lm/format")
def lm_format(r: LmReq):
    from acestep.inference import format_sample

    return lm_call(lambda: format_sample(load_lm(r.lm, r.lm_backend), r.caption, r.lyrics,
                                         user_metadata=r.user_metadata, **sampling(r)))


@app.post("/lm/understand")
def lm_understand(r: LmReq):
    from acestep.inference import understand_music

    def run():
        codes = load_dit(r.dit).convert_src_audio_to_codes(r.audio)
        if not codes or codes.startswith("❌"):
            raise RuntimeError(codes or "no audio codes")
        return understand_music(load_lm(r.lm, r.lm_backend), codes, **sampling(r))

    return lm_call(run)


def jsonable(x):
    if isinstance(x, dict):
        return {str(k): jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    if isinstance(x, (str, int, float, bool)) or x is None:
        return x
    return str(x)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8772)
    ap.add_argument("--host", default="127.0.0.1", help="0.0.0.0 inside a container")
    a = ap.parse_args()
    uvicorn.run(app, host=a.host, port=a.port)
