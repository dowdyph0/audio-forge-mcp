#!/usr/bin/env python3
"""
SFX batch for the DGX Spark (run by hand on the Spark): sound-catalog.json -> <out>/**.ogg + manifest.json

Commercial-safe only: every backend here has Apache-2.0 / MIT weights AND code (see README, LICENSES).

Pipeline per catalog id (source == "generate"):
  1. generate `variants * OVERSAMPLE` raw candidates with the id's backend
     (--backend > entry.backend > catalog.styleBackends[style] > moss2)
  2. score each against its prompt with CLAP (optional, --no-clap to skip) and keep the best `variants`
  3. ffmpeg: trim silence, channel count, 48 kHz, cap at the max duration, optional per-style post effect
     (catalog.stylePost, e.g. the magic reverb), loudness to the catalog target, fades (one-shots) or a
     crossfaded seamless loop (loop=true), ogg vorbis q6
  4. write <out>/{category}/{id}/{id}__vNN.ogg and update <out>/manifest.json

Resumable: an id whose final files already exist is skipped (use --force to redo it).
Each backend is loaded once per run, lazily, and freed before the next one is loaded (Spark memory).
A backend whose package is not importable in the current Python env is skipped with a warning, so the
same command can be run once per venv (moss v1 and moss2 need different transformers pins).

Usage:
  python3 sfx_batch.py --catalog sound-catalog.json --out ~/sfx/audio --priority P0
  python3 sfx_batch.py ... --ids combat.cast.holy,ability.cleric.sanctuary      # a few ids
  python3 sfx_batch.py ... --match 'cleric|holy' --ab moss2,moss                  # A/B by ear
  python3 sfx_batch.py ... --dry-run                                              # selection + backends only
  python3 sfx_batch.py ... --manifest-only                                        # rebuild manifest.json

--ab b1,b2[,b3]: renders every selected id with each backend into <out>/_ab/<backend>/<id>_vN.ogg
(no manifest, no final placement), so the user can listen and set `backend` per style or per id.

Needs: ffmpeg + ffprobe on PATH; soundfile + numpy; laion_clap (CLAP scoring); the backend package(s)
(install steps in each backend's docstring and in README.md).
NEVER `git add` the output folder (the user's no-assets-on-GitHub rule).
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import random
import re
import shutil
import subprocess
import sys
from pathlib import Path

OVERSAMPLE = 3          # candidates generated per kept variant
SR = 48000
LOOP_XFADE_S = 0.5      # crossfade length used to close a loop
# integrated loudness needs one 400 ms block: shorter clips (footsteps) are measured padded with silence,
# otherwise they read -70 LUFS and the game would boost them by ~50 dB from the manifest
PAD_SHORT = "apad=whole_dur=0.4"
PEAK_MARGIN_DB = 0.3    # headroom under the true-peak target for the vorbis encode
RETRIES = 2             # extra generation rounds for an id whose candidates all failed post-processing
DEFAULT_BACKEND = "moss2"


# ----------------------------------------------------------------------------- backends
class Backend:
    """generate(prompt, negative, seconds, seed, n) -> list of (waveform[ch, samples] float32 numpy, sample_rate)"""

    def generate(self, prompt: str, negative: str, seconds: float, seed: int, n: int):
        raise NotImplementedError

    BATCH = 1  # candidates the main loop tries to gather (across ids) per generate_many() call

    def generate_many(self, requests: list[tuple]) -> list[list]:
        """requests: [(prompt, negative, seconds, seed, n)] -> one generate() result per request.
        Backends that can mix prompts and durations in one forward override this."""
        return [self.generate(*r) for r in requests]

    def free(self) -> None:
        """Drop the model and release GPU memory before the next backend is loaded."""
        torch = getattr(self, "torch", None)
        for k in list(vars(self)):
            if k != "torch":
                setattr(self, k, None)
        gc.collect()
        if torch is not None and torch.cuda.is_available():
            torch.cuda.empty_cache()


class Moss2Backend(Backend):
    """OpenMOSS-Team/MOSS-SoundEffect-v2.0 (default; Apache-2.0 weights + code; DiT + flow matching, 48 kHz mono,
    up to 30 s). Official API: MOSS-TTS/moss_soundeffect_v2 (pipeline_moss_soundeffect.py, infer_from_pipeline.py).
    Install on the Spark, in its OWN env (it pins transformers==4.57.1; moss v1 pins 5.0.0), from the local
    MOSS-TTS clone on branch dgx-spark (cu130 aarch64 wheels, bf16 DiT weights, per-prompt durations):
      uv venv --python 3.12 .venv-moss2
      VIRTUAL_ENV=.venv-moss2 uv pip install --index-strategy unsafe-best-match \
        --extra-index-url https://download.pytorch.org/whl/cu130 -e "MOSS-TTS/moss_soundeffect_v2[torch-cu130]"
    No laion_clap here: CLAP scoring is optional and switches itself off when it is not importable.
    torch.compile works on the GB10; the first batch compiles for ~1-2 min.
    Supports negative_prompt, cfg_scale, sigma_shift, num_inference_steps and seed (card defaults below)."""

    MODEL = "OpenMOSS-Team/MOSS-SoundEffect-v2.0"
    # card default is 100; 50 measured on the Spark: same loudness, waveform corr ~0.99 vs 100, half the time
    STEPS = 50
    CFG = 4.0
    SIGMA_SHIFT = 5.0
    MAX_S = 30.0
    # prompts per pipeline call, mixed across ids (per-prompt duration + negative). The DiT always denoises
    # a 30 s latent, so a clip costs the same whatever its length; on the Spark (GB10) batch 4 halves the
    # per-clip time vs batch 1 (benchmarked with MOSS-TTS branch dgx-spark).
    BATCH = 4
    # audio returned per clip, at least: the model ignores very short duration hints (a 0.5 s footstep comes back
    # as a walk with the first step anywhere in the first second), and the latent is 30 s anyway, so a longer
    # crop is free; postprocess() trims the leading silence and caps at the catalog's max duration
    MIN_RETURN_S = 4.0

    def __init__(self):
        import torch
        from moss_soundeffect_v2 import MossSoundEffectPipeline

        self.torch = torch
        self.pipe = MossSoundEffectPipeline.from_pretrained(self.MODEL, torch_dtype=torch.bfloat16, device="cuda")
        self.sr = self.pipe.sample_rate

    def generate(self, prompt, negative, seconds, seed, n):
        return self.generate_many([(prompt, negative, seconds, seed, n)])[0]

    def generate_many(self, requests):
        # flatten every candidate of every request, run them BATCH at a time, regroup per request
        items = []
        for r, (prompt, negative, seconds, seed, n) in enumerate(requests):
            seconds = max(0.5, min(self.MAX_S, seconds))
            items += [(r, prompt, negative or "", seconds, seed)] * n
        out = [[] for _ in requests]
        for start in range(0, len(items), self.BATCH):
            chunk = items[start:start + self.BATCH]
            audio = self.pipe(  # duration hint = the requested length, returned audio = at least MIN_RETURN_S
                prompt=[f"{it[1].strip()} duration: {round(it[3], 1):.1f}s" for it in chunk],
                append_duration_suffix=False,
                negative_prompt=[it[2] for it in chunk],
                seconds=[max(it[3], self.MIN_RETURN_S) for it in chunk],
                num_inference_steps=self.STEPS,
                cfg_scale=self.CFG,
                sigma_shift=self.SIGMA_SHIFT,
                seed=chunk[0][4] + start,
            )  # (B, C, T), cropped to the longest item
            for (r, _, _, seconds, _), a in zip(chunk, audio.detach().float().cpu().numpy()):
                out[r].append((a[:, :int(max(seconds, self.MIN_RETURN_S) * self.sr)], self.sr))
        return out


class MossBackend(Backend):
    """OpenMOSS-Team/MOSS-SoundEffect v1 (alternative; Apache-2.0). Install on the Spark (Python 3.12, transformers 5),
    in its own env:
      git clone https://github.com/OpenMOSS/MOSS-TTS.git && cd MOSS-TTS
      pip install --extra-index-url https://download.pytorch.org/whl/cu128 -e ".[torch-runtime]"   # pins transformers==5.0.0
      pip install soundfile laion_clap
    No negative prompt in this model: `negative` is ignored. Duration via the `tokens` hint (1 s = 12.5)."""

    MODEL = "OpenMOSS-Team/MOSS-SoundEffect"
    TOKENS_PER_S = 12.5
    BATCH = 4  # conversations per generate() call
    # recommended decoding from the model card; dropped if this generate() does not accept them
    SAMPLING = {"audio_temperature": 1.5, "audio_top_p": 0.6, "audio_top_k": 50,
                "audio_repetition_penalty": 1.2}

    def __init__(self):
        import importlib.util

        import torch
        from transformers import AutoModel, AutoProcessor

        torch.backends.cuda.enable_cudnn_sdp(False)  # broken cuDNN SDPA backend (model card)
        torch.backends.cuda.enable_flash_sdp(True)
        torch.backends.cuda.enable_mem_efficient_sdp(True)
        torch.backends.cuda.enable_math_sdp(True)
        self.torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.bfloat16 if self.device == "cuda" else torch.float32
        attn = "eager"
        if self.device == "cuda":
            attn = "sdpa"
            if importlib.util.find_spec("flash_attn") and torch.cuda.get_device_capability()[0] >= 8:
                attn = "flash_attention_2"
        print(f"moss: device={self.device} attn={attn}")
        try:
            self.proc = AutoProcessor.from_pretrained(self.MODEL, trust_remote_code=True)
        except TypeError as e:  # transformers > 5.0.0 forwards `revision` into the MOSS processor __init__
            print(f"moss: AutoProcessor failed ({e}); loading MossTTSDelayProcessor directly")
            from transformers.dynamic_module_utils import get_class_from_dynamic_module

            cls = get_class_from_dynamic_module("processing_moss_tts.MossTTSDelayProcessor", self.MODEL)
            self.proc = cls.from_pretrained(self.MODEL, trust_remote_code=True)
        self.proc.audio_tokenizer = self.proc.audio_tokenizer.to(self.device)
        self.model = AutoModel.from_pretrained(
            self.MODEL, trust_remote_code=True, attn_implementation=attn, torch_dtype=dtype
        ).to(self.device)
        self.model.eval()
        self.sr = self.proc.model_config.sampling_rate
        self.sampling = dict(self.SAMPLING)

    def _generate(self, ids, mask, max_new):
        try:
            return self.model.generate(input_ids=ids, attention_mask=mask, max_new_tokens=max_new,
                                       **self.sampling)
        except (TypeError, ValueError) as e:
            if not self.sampling:
                raise
            print(f"moss: generate() rejected the sampling kwargs ({e}); using model defaults")
            self.sampling = {}
            return self.model.generate(input_ids=ids, attention_mask=mask, max_new_tokens=max_new)

    def generate(self, prompt, negative, seconds, seed, n):
        torch = self.torch
        tokens = max(4, round(seconds * self.TOKENS_PER_S))
        max_new = min(4096, int(tokens * 1.5) + 64)  # stop runaway clips; ffmpeg caps length later
        out = []
        with torch.no_grad():
            for start in range(0, n, self.BATCH):
                torch.manual_seed(seed + start)
                k = min(self.BATCH, n - start)
                convs = [[self.proc.build_user_message(ambient_sound=prompt, tokens=tokens)]
                         for _ in range(k)]
                batch = self.proc(convs, mode="generation")
                outputs = self._generate(batch["input_ids"].to(self.device),
                                         batch["attention_mask"].to(self.device), max_new)
                for message in self.proc.decode(outputs):
                    a = message.audio_codes_list[0].float().cpu().numpy()
                    out.append((a[None] if a.ndim == 1 else a, self.sr))
        return out


class AceStepBackend(Backend):
    """ACE-Step 1.5 (music model; MIT weights ACE-Step/Ace-Step1.5 + MIT code ace-step/ACE-Step-1.5). Used for
    tonal / choir / holy textures (A/B against moss2 on style magic) and the `music` style.
    Official Python API: docs/en/INFERENCE.md (AceStepHandler + generate_music). DiT only: the 5Hz LM is not
    loaded (thinking=False, all use_cot_* False, llm_handler=None). Turbo DiT: 8 steps, shift=3.0 (docs);
    turbo ignores guidance_scale. No negative prompt for the DiT: `negative` is ignored.
    ACE-Step needs duration >= 10 s: short SFX are generated at 10 s and trimmed/capped by ffmpeg.
    Install on the Spark (its own env):
      curl -LsSf https://astral.sh/uv/install.sh | sh
      git clone https://github.com/ACE-Step/ACE-Step-1.5.git && cd ACE-Step-1.5 && uv sync
      uv pip install soundfile laion_clap
      export ACESTEP_ROOT=$PWD        # or pass --acestep-root; checkpoints download on first run
    Run sfx_batch.py with that env's python (ACE-Step-1.5/.venv/bin/python)."""

    CONFIG = "acestep-v15-turbo"
    STEPS = 8
    SHIFT = 3.0
    MIN_S = 10.0
    BATCH = 4
    root: str | None = None

    def __init__(self):
        import torch
        from acestep.handler import AceStepHandler
        from acestep.inference import GenerationConfig, GenerationParams, generate_music

        self.torch = torch
        self.Params, self.Config, self.run = GenerationParams, GenerationConfig, generate_music
        root = self.root or os.environ.get("ACESTEP_ROOT")
        if not root:
            raise RuntimeError("acestep: set --acestep-root or ACESTEP_ROOT to the ACE-Step-1.5 clone")
        self.dit = AceStepHandler()
        status, ok = self.dit.initialize_service(project_root=root, config_path=self.CONFIG, device="cuda")
        if not ok:
            raise RuntimeError(f"acestep: initialize_service failed: {status}")

    def generate(self, prompt, negative, seconds, seed, n):
        out = []
        for start in range(0, n, self.BATCH):
            k = min(self.BATCH, n - start)
            params = self.Params(
                task_type="text2music", caption=prompt[:512], lyrics="[Instrumental]", instrumental=True,
                duration=max(self.MIN_S, seconds), inference_steps=self.STEPS, shift=self.SHIFT,
                thinking=False, use_cot_metas=False, use_cot_caption=False, use_cot_language=False,
            )
            config = self.Config(batch_size=k, use_random_seed=False,
                                 seeds=[seed + start + j for j in range(k)])
            res = self.run(self.dit, None, params, config, save_dir=None)
            if not res.success:
                raise RuntimeError(f"acestep: {res.error}")
            for a in res.audios:
                out.append((a["tensor"].float().cpu().numpy(), a["sample_rate"]))  # [channels, samples]
        return out


class EzAudioBackend(Backend):
    """EzAudio (optional; MIT weights OpenSound/EzAudio + MIT code haidog-yaqub/EzAudio; text encoder
    google/flan-t5-xl Apache-2.0). 24 kHz mono; ffmpeg resamples to 48 kHz. No negative prompt in its API.
    Official API: api/ezaudio.py (EzAudio(model_name='s3_xl').generate_audio(text, length, guidance_scale,
    guidance_rescale, ddim_steps, eta, random_seed)). Its checkpoint paths are relative to the repo, so the
    model is loaded with cwd = the clone (--ezaudio-root or EZAUDIO_ROOT).
    Install on the Spark (its own env):
      git clone https://github.com/haidog-yaqub/EzAudio.git && cd EzAudio && pip install -r requirements.txt
      pip install soundfile laion_clap
      export EZAUDIO_ROOT=$PWD"""

    MODEL = "s3_xl"
    STEPS = 100
    CFG = 5
    CFG_RESCALE = 0.75
    root: str | None = None

    def __init__(self):
        import torch

        root = self.root or os.environ.get("EZAUDIO_ROOT")
        if not root:
            raise RuntimeError("ezaudio: set --ezaudio-root or EZAUDIO_ROOT to the EzAudio clone")
        root = str(Path(root).expanduser().resolve())
        sys.path.insert(0, root)
        cwd = os.getcwd()
        os.chdir(root)
        try:
            from api.ezaudio import EzAudio

            self.model = EzAudio(model_name=self.MODEL, device="cuda")
        finally:
            os.chdir(cwd)
        self.torch = torch

    def generate(self, prompt, negative, seconds, seed, n):
        import math

        out = []
        for j in range(n):
            sr, a = self.model.generate_audio(prompt, length=max(1, math.ceil(seconds)), guidance_scale=self.CFG,
                                              guidance_rescale=self.CFG_RESCALE, ddim_steps=self.STEPS,
                                              random_seed=seed + j)
            out.append((a[None].astype("float32"), sr))
        return out


BACKENDS = {"moss2": Moss2Backend, "moss": MossBackend, "acestep": AceStepBackend, "ezaudio": EzAudioBackend}


class BackendPool:
    """Lazy-loads one backend at a time; switching frees the previous one first."""

    def __init__(self):
        self.name: str | None = None
        self.backend: Backend | None = None
        self.failed: set[str] = set()

    def get(self, name: str) -> Backend | None:
        if name == self.name:
            return self.backend
        if name in self.failed:
            return None
        self.release()
        print(f"loading backend {name} ...")
        try:
            self.backend = BACKENDS[name]()
        except ImportError as e:
            print(f"WARNING: backend {name} not importable in this env ({e}); its ids are skipped. "
                  f"Run again with the python of the env where {name} is installed.", file=sys.stderr)
            self.failed.add(name)
            return None
        self.name = name
        return self.backend

    def release(self) -> None:
        if self.backend is not None:
            print(f"freeing backend {self.name}")
            self.backend.free()
        self.backend, self.name = None, None
        gc.collect()


# ----------------------------------------------------------------------------- CLAP scoring
class ClapScorer:
    """LAION-CLAP (code CC0-1.0, checkpoint lukewys/laion_clap CC0-1.0)."""

    def __init__(self):
        import laion_clap  # ImportError -> main() runs without scoring

        self.model = laion_clap.CLAP_Module(enable_fusion=False)
        self.model.load_ckpt()  # default checkpoint

    def score(self, prompt: str, wav_paths: list[Path]) -> list[float]:
        import numpy as np

        a = self.model.get_audio_embedding_from_filelist(x=[str(p) for p in wav_paths], use_tensor=False)
        t = self.model.get_text_embedding([prompt, prompt], use_tensor=False)[0:1]
        a = a / np.linalg.norm(a, axis=1, keepdims=True)
        t = t / np.linalg.norm(t, axis=1, keepdims=True)
        return (a @ t.T).ravel().tolist()


# ----------------------------------------------------------------------------- ffmpeg
def run(cmd: list[str]) -> str:
    p = subprocess.run(cmd, capture_output=True, text=True)
    if p.returncode != 0:
        raise RuntimeError(f"{' '.join(cmd[:4])}...: {p.stderr[-800:]}")
    return p.stderr


def probe_duration(path: Path) -> float:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)],
        capture_output=True, text=True,
    ).stdout.strip()
    try:
        return float(out)
    except ValueError:  # "N/A" / empty: e.g. a silent candidate trimmed to nothing
        return 0.0


def measure_loudness(path: Path) -> tuple[float, float]:
    """(integrated LUFS, true peak dBTP) of a file, from ffmpeg's loudnorm analysis."""
    err = run(["ffmpeg", "-hide_banner", "-nostats", "-i", str(path), "-af", f"{PAD_SHORT},loudnorm=print_format=json",
               "-f", "null", "-"])
    m = json.loads(err[err.rfind("{"):])
    return float(m["input_i"]), float(m["input_tp"])


def loudness_filter(path: Path, target_lufs: float, true_peak: float) -> str:
    """Static (linear) gain to `target_lufs`, lowered if needed so the true peak stays at `true_peak`.
    Two-pass on purpose: single-pass loudnorm runs in dynamic mode with a 3 s window and misses the target
    by up to ~14 dB on 1-3 s clips. No limiter: ffmpeg's alimiter costs far more loudness than the peak
    reduction it buys, so very peaky one-shots simply end up somewhat under the target."""
    lufs, tp = measure_loudness(path)
    if lufs == float("-inf"):  # shorter than one 400 ms gating block or silent: normalise by peak
        return f"volume={true_peak - PEAK_MARGIN_DB - tp:.2f}dB"
    gain = min(target_lufs - lufs, true_peak - PEAK_MARGIN_DB - tp)
    return f"volume={gain:.2f}dB"


def measure_lufs(path: Path) -> float:
    err = run(["ffmpeg", "-hide_banner", "-nostats", "-i", str(path), "-af", f"{PAD_SHORT},ebur128", "-f", "null", "-"])
    m = re.findall(r"I:\s+(-?[\d.]+) LUFS", err)
    return float(m[-1]) if m else float("nan")


def reverb_graph(rv: dict, ch: int, loop: bool) -> str:
    """Convolution reverb, data-driven from catalog.stylePost[style].reverb:
    impulse = white noise * exp(-6.91 t / lengthS) (-60 dB at lengthS), low-passed at lowpassHz, delayed by
    predelayMs; output = dry * input + wet * convolved. One-shots are padded by lengthS so the tail survives;
    loops are not padded (the loop crossfade blends the tail into the head)."""
    length = float(rv.get("lengthS", 2.0))
    wet, dry = float(rv.get("wet", 0.3)), float(rv.get("dry", 1.0))
    lp = float(rv.get("lowpassHz", 6000))
    pre = int(rv.get("predelayMs", 0))
    pad = "" if loop else f"apad=pad_dur={length:.3f},"
    layout = "mono" if ch == 1 else "stereo"
    return (
        f"[0:a]{pad}aformat=sample_rates={SR}:channel_layouts={layout},asplit=2[d][w];"
        f"aevalsrc='(random(0)*2-1)*exp(-6.91*t/{length:.3f})':s={SR}:d={length:.3f},"
        f"lowpass=f={lp:.0f},aformat=sample_rates={SR}:channel_layouts={layout}[ir];"
        f"[w][ir]afir[c];[c]adelay={pre}:all=1[wet];"
        f"[d][wet]amix=inputs=2:weights='{dry} {wet}':normalize=0:duration=first"
    )


def postprocess(raw: Path, dst: Path, e: dict, target_lufs: float, true_peak: float, post: dict | None) -> None:
    ch = e["channels"]
    lo, hi = e["durationS"]
    tmp = dst.with_suffix(".tmp.wav")
    trim = (
        "silenceremove=start_periods=1:start_threshold=-50dB:start_silence=0.005,"
        "areverse,silenceremove=start_periods=1:start_threshold=-55dB:start_silence=0.02,areverse"
    )
    # 1) trim + resample + channel count + cap at the max duration; entry.highpassHz removes the inaudible
    # sub-bass rumble some generations carry, which would otherwise set the peak-capped gain
    af = trim if not e["loop"] else "anull"
    if e.get("highpassHz"):
        af = f"highpass=f={e['highpassHz']}:poles=2,{af}"
    run(["ffmpeg", "-y", "-hide_banner", "-i", str(raw), "-af", af,
         "-ac", str(ch), "-ar", str(SR), "-t", f"{hi:.3f}", str(tmp)])
    dur = probe_duration(tmp)
    if dur < lo * 0.6:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"too short after trim ({dur:.2f}s < {lo}s)")
    # 1b) optional per-style post effect (after the trim, before loop/fades/encode)
    if post and post.get("reverb"):
        rev = dst.with_suffix(".rev.wav")
        run(["ffmpeg", "-y", "-hide_banner", "-i", str(tmp), "-filter_complex",
             reverb_graph(post["reverb"], ch, e["loop"]), "-ac", str(ch), "-ar", str(SR), str(rev)])
        tmp.unlink(missing_ok=True)
        tmp = rev
        dur = probe_duration(tmp)
    if e["loop"]:
        # 2a) seamless loop: crossfade the last LOOP_XFADE_S into the head, drop the tail
        x = min(LOOP_XFADE_S, dur / 4)
        body = dst.with_suffix(".body.wav")
        run(["ffmpeg", "-y", "-hide_banner", "-i", str(tmp), "-filter_complex",
             f"[0]atrim=0:{dur - x:.4f},asetpts=N/SR/TB[a];"
             f"[0]atrim={dur - x:.4f},asetpts=N/SR/TB[t];"
             f"[a]atrim=0:{x:.4f},asetpts=N/SR/TB[h];"
             f"[a]atrim={x:.4f},asetpts=N/SR/TB[rest];"
             f"[t][h]acrossfade=d={x:.4f}:c1=tri:c2=tri[head];"
             f"[head][rest]concat=n=2:v=0:a=1", str(body)])
        tmp.unlink(missing_ok=True)
        tmp = body
    else:
        # 2b) fades before measuring loudness: the generated audio often starts with a click in its first
        # ms that the fade-in removes, and that must not set the peak-limited gain.
        # entry.fadeOutS: a longer fade-out, e.g. for music cut to a length shorter than what was rendered
        d2 = probe_duration(tmp)
        fo = min(e.get("fadeOutS", 0.02), d2 / 2)
        faded = dst.with_suffix(".fade.wav")
        run(["ffmpeg", "-y", "-hide_banner", "-i", str(tmp), "-af",
             f"afade=t=in:d=0.005,afade=t=out:st={max(0.0, d2 - fo):.4f}:d={fo:.4f}", str(faded)])
        tmp.unlink(missing_ok=True)
        tmp = faded
    # 3) loudness (measured, then static gain) + ogg
    run(["ffmpeg", "-y", "-hide_banner", "-i", str(tmp), "-af",
         loudness_filter(tmp, target_lufs, true_peak),
         "-ar", str(SR), "-ac", str(ch), "-c:a", "libvorbis", "-q:a", "6", str(dst)])
    tmp.unlink(missing_ok=True)


# ----------------------------------------------------------------------------- manifest
def sha1(path: Path) -> str:
    return hashlib.sha1(path.read_bytes()).hexdigest()


def write_manifest(out: Path, catalog: dict) -> int:
    ids = {e["id"]: e for e in catalog["sounds"]}
    manifest: dict[str, list] = {}
    for f in sorted(out.rglob("*__v[0-9][0-9].ogg")):
        if "_ab" in f.relative_to(out).parts:
            continue
        sid = f.name.rsplit("__v", 1)[0]
        if sid not in ids:
            continue
        manifest.setdefault(sid, []).append({
            "file": f.relative_to(out).as_posix(),
            "durationS": round(probe_duration(f), 3),
            "lufs": round(measure_lufs(f), 1),
            "sha1": sha1(f),
        })
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1, ensure_ascii=False))
    return sum(len(v) for v in manifest.values())


# ----------------------------------------------------------------------------- selection
def resolve_backend(e: dict, cat: dict, override: str | None) -> str:
    if override:
        return override
    return e.get("backend") or cat.get("styleBackends", {}).get(e["style"]) or DEFAULT_BACKEND


def full_prompt(e: dict, cat: dict) -> str:
    style = cat.get("styles", {}).get(e["style"], "")
    return f"{e['prompt']}, {style}" if style else e["prompt"]


def select(cat: dict, a) -> list[dict]:
    rx = re.compile(a.match) if a.match else None
    ids = {s for s in (a.ids or "").split(",") if s} | set(a.only or [])
    return [e for e in cat["sounds"]
            if e.get("source", "generate") == "generate"
            and e["priority"] in a.priority
            and (not a.category or e["category"] in a.category)
            and (not ids or e["id"] in ids)
            and (not rx or rx.search(e["id"]))]


def plan_id(e, cat, want: list[Path], seed_base: int, oversample: int, attempt: int = 0) -> list[tuple]:
    """The backend requests for one id, [(prompt, negative, seconds, seed, n_candidates)]: one request, or one
    per entry.layers[] (each layer generated alone with layerStyles[style], then mixed by mix_layers())."""
    lo, hi = e["durationS"]
    seconds = hi + (LOOP_XFADE_S if e["loop"] else 0.3)  # headroom for the trim / crossfade
    # keyed on the first missing file too, so resuming an id does not replay the noise of its existing variants
    seed = seed_base + int(hashlib.md5(want[0].name.encode()).hexdigest()[:6], 16) + attempt * 7919
    n, negative = len(want) * oversample, e.get("negativePrompt", "")
    if not e.get("layers"):
        return [(full_prompt(e, cat), negative, seconds, seed, n)]
    style = cat.get("layerStyles", {}).get(e["style"], "")
    return [(f"{layer['prompt']}, {style}" if style else layer["prompt"], negative, seconds, seed + 104729 * k, n)
            for k, layer in enumerate(e["layers"])]


def mix_layers(e, per_layer: list[list]) -> list:
    """per_layer[k] = the candidates of layer k -> candidate j = sum over layers of their candidate j, each at its
    gainDb and offsetS; scaled down only if the sum would clip (postprocess sets the final loudness)."""
    import numpy as np

    out = []
    for takes in zip(*per_layer):
        sr = takes[0][1]
        parts = [(w, layer.get("gainDb", 0.0), int(layer.get("offsetS", 0.0) * sr))
                 for (w, _), layer in zip(takes, e["layers"])]
        mixed = np.zeros((max(w.shape[0] for w, _, _ in parts), max(w.shape[1] + o for w, _, o in parts)),
                         dtype=np.float32)
        for w, g, o in parts:
            mixed[:, o:o + w.shape[1]] += w * 10 ** (g / 20)
        peak = float(np.abs(mixed).max())
        out.append((mixed * (0.9 / peak) if peak > 0.9 else mixed, sr))
    return out


def finish_id(e, cat, generated, clap, work: Path, want: list[Path], seed: int, post) -> int:
    """Score the generated candidates of one id, keep the best len(want) and post-process them into `want`."""
    import soundfile as sf

    out_cfg = cat["output"]
    cdir = work / e["id"]
    shutil.rmtree(cdir, ignore_errors=True)
    cdir.mkdir(parents=True)
    raws = []
    for j, (wav, sr) in enumerate(generated):
        p = cdir / f"c{j:02d}.wav"
        sf.write(p, wav.T, sr)
        raws.append(p)
    if clap is not None:
        scores = clap.score(e["prompt"], raws)
        ranked = [p for _, p in sorted(zip(scores, raws), key=lambda t: -t[0])]
    else:
        ranked = raws[:]
        random.Random(seed).shuffle(ranked)
    target = out_cfg["loudness"].get(e["bus"], -16)
    made = 0
    for dst in want:
        dst.parent.mkdir(parents=True, exist_ok=True)
        while ranked:
            raw = ranked.pop(0)
            try:
                postprocess(raw, dst, e, target, out_cfg["loudness"]["truePeakDb"], post)
                made += 1
                break
            except RuntimeError as err:
                print(f"  skip candidate {raw.name}: {err}", file=sys.stderr)
    shutil.rmtree(cdir, ignore_errors=True)
    return made


# ----------------------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser(description="Sound catalog batch for the DGX Spark (commercial-safe backends only).")
    ap.add_argument("--catalog", default=Path(__file__).with_name("sound-catalog.json"), type=Path)
    ap.add_argument("--out", type=Path, help="output folder (later rsync'd to dungeon-gen/public/audio)")
    ap.add_argument("--priority", nargs="+", default=["P0"])
    ap.add_argument("--category", nargs="*", help="only these categories")
    ap.add_argument("--only", nargs="*", help="only these ids (space separated; same as --ids)")
    ap.add_argument("--ids", help="only these ids, comma separated: a,b,c")
    ap.add_argument("--match", help="only ids matching this regex (re.search)")
    ap.add_argument("--backend", choices=sorted(BACKENDS),
                    help="override every entry's backend (default: entry.backend > styleBackends[style] > moss2)")
    ap.add_argument("--ab", help="comma list of backends, e.g. moss2,moss[,acestep]: render each id with each one "
                                 "into <out>/_ab/<backend>/<id>_vN.ogg (no manifest, no final placement)")
    ap.add_argument("--moss2-steps", type=int, default=Moss2Backend.STEPS,
                    help=f"moss2 diffusion steps (default {Moss2Backend.STEPS}; model card uses 100)")
    ap.add_argument("--acestep-root", help="ACE-Step-1.5 clone (or env ACESTEP_ROOT)")
    ap.add_argument("--ezaudio-root", help="EzAudio clone (or env EZAUDIO_ROOT)")
    ap.add_argument("--no-clap", action="store_true", help="skip CLAP scoring (automatic if laion_clap is missing)")
    ap.add_argument("--oversample", type=int, help=f"candidates generated per kept variant "
                                                   f"(default {OVERSAMPLE} with CLAP, 1 without: no scorer to pick)")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--manifest-only", action="store_true")
    ap.add_argument("--dry-run", action="store_true", help="list the selection and backends; load no model")
    ap.add_argument("--seed", type=int, default=1234)
    a = ap.parse_args()

    cat = json.loads(a.catalog.read_text())
    ab = [b.strip() for b in a.ab.split(",") if b.strip()] if a.ab else []
    bad = [b for b in ab if b not in BACKENDS]
    if bad:
        ap.error(f"--ab: unknown backend(s) {bad}; choose from {sorted(BACKENDS)}")
    if not a.out and not a.dry_run:
        ap.error("--out is required (except with --dry-run)")
    AceStepBackend.root = a.acestep_root
    Moss2Backend.STEPS = a.moss2_steps
    EzAudioBackend.root = a.ezaudio_root
    if a.manifest_only:
        a.out.mkdir(parents=True, exist_ok=True)
        print("manifest:", write_manifest(a.out, cat), "files")
        return

    todo = select(cat, a)
    posts = cat.get("stylePost", {})
    if ab:
        jobs = [(b, e) for b in ab for e in todo]
    else:
        jobs = sorted(((resolve_backend(e, cat, a.backend), e) for e in todo), key=lambda j: j[0])
    by_backend: dict[str, int] = {}
    for b, _ in jobs:
        by_backend[b] = by_backend.get(b, 0) + 1
    print(f"{len(todo)} ids, {sum(e['variants'] for e in todo)} files per backend; jobs by backend: {by_backend}"
          + (" [A/B mode]" if ab else ""))
    if a.dry_run:
        for b, e in jobs:
            post = "+reverb" if posts.get(e["style"], {}).get("reverb") else ""
            post += f"+{len(e['layers'])}L" if e.get("layers") else ""
            print(f"  {b:8s} {e['priority']} {e['style']:8s}{post:8s} {e['id']}  ({e['variants']}x {e['durationS']}s)")
        return

    a.out.mkdir(parents=True, exist_ok=True)
    clap = None
    if not a.no_clap:
        try:
            clap = ClapScorer()
        except ImportError as err:
            print(f"WARNING: laion_clap not importable in this env ({err}); running without CLAP scoring "
                  f"(same as --no-clap)", file=sys.stderr)
    oversample = a.oversample if a.oversample is not None else (OVERSAMPLE if clap else 1)
    print(f"CLAP scoring: {'on' if clap else 'off'}; candidates per kept variant: {oversample}")
    pool = BackendPool()
    work = a.out / "_candidates"
    done = 0
    todo_jobs = []  # (index, backend name, entry, wanted files, attempt) still to render
    for i, (b, e) in enumerate(jobs, 1):
        if ab:
            d = a.out / "_ab" / b
            want_all = [d / f"{e['id']}_v{k}.ogg" for k in range(1, e["variants"] + 1)]
        else:
            d = a.out / e["category"] / e["id"]
            want_all = [d / f"{e['id']}__v{k:02d}.ogg" for k in range(1, e["variants"] + 1)]
        want = want_all if a.force else [p for p in want_all if not p.exists()]
        if want:
            todo_jobs.append((i, b, e, want, 0))
    while todo_jobs:
        # one group = consecutive ids of the same backend, enough candidates to fill one backend batch
        b = todo_jobs[0][1]
        backend = pool.get(b)
        if backend is None:
            todo_jobs = [j for j in todo_jobs if j[1] != b]
            continue
        group, n = [], 0
        while todo_jobs and todo_jobs[0][1] == b and (not group or n < backend.BATCH):
            job = todo_jobs.pop(0)
            plans = plan_id(job[2], cat, job[3], a.seed, oversample, job[4])
            group.append((job, plans))
            n += sum(p[4] for p in plans)
        generated = backend.generate_many([p for _, plans in group for p in plans])
        for (i, _, e, want, attempt), plans in group:
            cands = [generated.pop(0) for _ in plans]
            cands = mix_layers(e, cands) if e.get("layers") else cands[0]
            made = finish_id(e, cat, cands, clap, work, want, plans[0][3], posts.get(e["style"]))
            done += made
            print(f"[{i}/{len(jobs)}] {b} {e['id']}: {made}/{len(want)}", flush=True)
            missing = [p for p in want if not p.exists()]
            if missing and attempt < RETRIES:  # e.g. silent candidates: retry with a new seed
                todo_jobs.insert(0, (i, b, e, missing, attempt + 1))
    pool.release()
    shutil.rmtree(work, ignore_errors=True)
    if pool.failed:
        print(f"skipped backends (not installed in this env): {sorted(pool.failed)}", file=sys.stderr)
    if ab:
        print(f"A/B: {done} files in {a.out / '_ab'}; listen, then set `backend` per style (styleBackends) or per id")
        return
    print("manifest:", write_manifest(a.out, cat), "files")


if __name__ == "__main__":
    main()
