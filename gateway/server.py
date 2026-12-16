#!/usr/bin/env python3
"""Audio MCP gateway: sound effects (MOSS-SoundEffect v2) + music (ACE-Step 1.5) over MCP streamable HTTP.
Runs as the `gateway` service of docker-compose.yml, next to one container per worker.

  /mcp                     MCP endpoint
  /files/<job>/<file>      download a result
  /health                  gateway + workers (up / model loaded)
  /test/sfx, /test/music   plain-HTTP smoke tests: render one short clip and return the audio
No auth here: put a reverse proxy with auth in front to expose it.

Each model runs in its own container as an HTTP worker (workers/<name>/worker.py), because
moss2 and ACE-Step pin different torch/transformers. Generation is a job: the tool waits up to
wait_seconds and returns the job (status, download URLs); get_job waits for it again. One job per model
renders at a time, the rest queue. Results: OUT/<job>/<name>_NN.<format> + job.json.
Editing tools (process_audio, mix_audio, concat_audio) run ffmpeg here and finish within the call (dsp.py).
Audio inputs everywhere are refs: '<job_id>/<file>' of a result or upload, its /files/ URL, or any http(s) URL.
"""
from __future__ import annotations

import asyncio
import base64
import json
import os
import random
import re
import shutil
import signal
import subprocess
import sys
import time
import uuid
from pathlib import Path
from typing import Annotated, Any, Literal

import httpx
import numpy as np
import uvicorn
from mcp.server.fastmcp import FastMCP
from mcp.server.transport_security import TransportSecuritySettings
from mcp.types import AudioContent, ImageContent, TextContent
from pydantic import BaseModel, Field
from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse, Response

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import sfx_batch as sb  # noqa: E402  ffmpeg helpers (stdlib-only module imports)
import dsp  # noqa: E402
import forensics  # noqa: E402

PORT = int(os.environ.get("AUDIO_MCP_PORT", "8770"))
PUBLIC_URL = os.environ.get("AUDIO_MCP_PUBLIC_URL", f"http://localhost:{PORT}").rstrip("/")
# Host headers accepted on /mcp (the SDK's DNS-rebinding check): the public one + extras, comma separated
HOSTS = [re.sub(r"^https?://", "", PUBLIC_URL),
         *filter(None, os.environ.get("AUDIO_MCP_HOSTS", "").split(","))]
OUT = Path(os.environ.get("AUDIO_MCP_OUT", HERE.parent / "data" / "out")).expanduser()
HOST = os.environ.get("AUDIO_MCP_HOST", "127.0.0.1")  # 0.0.0.0 inside a container
LORA_DIR = Path(os.environ.get("ACESTEP_LORA_DIR", HERE.parent / "data" / "loras")).expanduser()
MOSS_URL = os.environ.get("AUDIO_MCP_MOSS", "http://127.0.0.1:8771")
ACE_URL = os.environ.get("AUDIO_MCP_ACE", "http://127.0.0.1:8772")
TTS_URL = os.environ.get("AUDIO_MCP_TTS", "http://127.0.0.1:8773")
QUALITY_URL = os.environ.get("AUDIO_MCP_QUALITY", "http://127.0.0.1:8774")
CHATTERBOX_URL = os.environ.get("AUDIO_MCP_CHATTERBOX", "http://127.0.0.1:8775")
WORKERS = {"moss2": MOSS_URL, "ace-step": ACE_URL, "moss-tts": TTS_URL, "quality": QUALITY_URL,
           "chatterbox": CHATTERBOX_URL}
KEEP_DAYS = float(os.environ.get("AUDIO_MCP_KEEP_DAYS", "30"))  # results older than this are deleted
INLINE_MAX = 12 * 2**20  # bytes of audio download_audio returns inline (base64)
LORAS: dict[str, dict] = json.loads((HERE / "loras.json").read_text())
GUIDE = (HERE / "guide.md").read_text()
# which forensic artifact measures separate real recordings from generated ones, and the real-recording thresholds
# (calibrate_forensics.py); absent = forensic checks off
CAL_FILE = HERE / "forensics_calibration.json"
FORENSIC_CAL = json.loads(CAL_FILE.read_text())["kinds"] if CAL_FILE.exists() else {}
FORENSIC_TEXT = {
    # generator frame rates: MOSS-SoundEffect 50 Hz, ACE-Step 25 Hz (its 2nd harmonic is 50), MOSS tokenizers 12.5
    "codecBuzz50": "codec frame buzz / phasing at 50 Hz", "codecBuzz25": "codec frame buzz / phasing at 25 Hz",
    "codecBuzz12_5": "codec frame buzz at 12.5 Hz",
    "modPeakMid": "periodic codec buzz / phasing in 2-4 kHz", "modPeakHigh": "periodic codec buzz in 4-8 kHz",
    "modPeakAir": "periodic codec shimmer in 8-16 kHz", "holesPct": "spectral holes / swirly high band",
    "riseMs": "smeared transients (slow attacks)", "preEchoDb": "pre-echo before the attacks",
    "tailGateDb": "gated / chopped tail", "tailFlatness": "noisy, sizzling tail",
    "hfCoherence": "phasey, decorrelated stereo highs",
}
# learned detectors (train_detector.py --matched --set sfx|music|speech), {kind: {"audible", "all"}}: "audible" =
# what listeners perceive,
# "all" = also the inaudible > 16 kHz fingerprint (is it detectable as AI). Absent file = off.
DETECTOR_FILE = HERE / "ai_detector.joblib"
# a detector decides the verdict only if it separated matched real/generated pairs well (2026-10-26: sfx 0.90,
# music 0.94 decide; speech 0.78 from 71 pairs is reported only - Whisper and DNSMOS decide for speech)
MIN_GATE_AUC = 0.85
# the strongest verdict a detector may give: MOSS-TTS speech scores above 99 % of real voices whatever the voice or
# seed (voice library build, 2026-10-27), so for speech it can only flag, or no take would ever pass the gate
DETECTOR_MAX = {"sfx": "reject", "music": "reject", "speech": "borderline"}
DETECTORS = None
if DETECTOR_FILE.exists():
    import joblib

    DETECTORS = joblib.load(DETECTOR_FILE)


def detector_scores(kind: str, x2: np.ndarray, sr: int) -> dict:
    """{'audible': {'probability', 'worseThanPctOfReal', ...}, 'all': {...}} when `kind` has a detector, else {}."""
    if not DETECTORS or kind not in DETECTORS:
        return {}
    from train_detector import detector_features  # speech: 16 kHz band + prosody, as in training

    fv = detector_features(x2, sr, kind)
    out = {}
    for name, d in DETECTORS[kind].items():
        p = float(d["model"].predict_proba(np.array([[fv.get(n, np.nan) for n in d["features"]]]))[0, 1])
        real = np.asarray(d["realScores"])
        out[name] = {"probability": round(p, 3), "worseThanPctOfReal": round(100 * float((real < p).mean()), 1),
                     "detectorAuc": d["auc"]}
    return out


# moss2 prompt tags against its dull top end. "strong" = an earlier hand-picked tag set (chosen by ear);
# measured 2026-10-26 on 64 content-matched FSD50K prompts they overshoot (3.3x the real sound's spectral
# centroid); "mild" came closest to real (2.3x) and scored least AI-like, with about as few dull takes (9 vs 8 %).
HIFI_TAGS = {
    "strong": (", high fidelity 48 kHz studio recording, crisp, detailed transients, full bandwidth, sharp and present",
               "muffled, dull, lo-fi, low quality, low bitrate, telephone, band-limited, underwater"),
    "mild": (", clean high quality recording", "muffled, lo-fi, low quality, telephone"),
    "off": ("", ""),
}
Hifi = Annotated[Literal["mild", "strong", "off"], Field(description="tags against the model's dull top end: mild "
                 "(default, closest to real recordings), strong (brighter, can turn harsh), off (often muffled)")]

Format = Literal["ogg", "mp3", "opus", "flac", "wav"]


# ----------------------------------------------------------------------------- jobs
# Reliability rules (2026-10-26, after a teammate's 18-job burst): every job must end. A job keeps its request in
# job.json, so a gateway restart resumes it; a worker failure (5xx, crash, hang, CUDA/memory error) restarts that
# worker for a clean CUDA state, frees idle models when memory is the problem, and retries; only a 4xx (bad
# parameters) or MAX_ATTEMPTS failures end a job as failed.
JOBS: dict[str, dict] = {}
LOCKS = {k: asyncio.Semaphore(1) for k in WORKERS}
KINDS = ("moss2", "ace-step", "moss-tts", "chatterbox")  # job kinds that queue on a GPU worker
ACTIVE = ("queued", "running", "retrying")
TASKS: dict[str, asyncio.Task] = {}  # job id -> its run_job task (cancel_job cancels it)
MAX_ATTEMPTS = 3
EXPIRE_EVERY_S = 6 * 3600  # how often the retention check runs while the gateway is up
BACKOFF_S = (5, 20, 60)
# longest a worker may take to answer one request before it counts as hung (big batches included)
TIMEOUT_S = {"moss2": 1800, "ace-step": 5400, "moss-tts": 5400, "quality": 900, "chatterbox": 5400}
if os.environ.get("AUDIO_MCP_TIMEOUT_S"):  # one value for all, for tests
    TIMEOUT_S = dict.fromkeys(TIMEOUT_S, float(os.environ["AUDIO_MCP_TIMEOUT_S"]))
PIDS: dict[str, int] = {}  # last known worker pid, to kill one too frozen to answer /control/restart
MEMORY_RX = re.compile(r"out of memory|VRAM|CUDA|CUBLAS|cuDNN|illegal memory|alloc", re.I)


class Permanent(Exception):
    """The request itself is wrong (4xx): retrying cannot help."""


def save(job: dict) -> None:
    d = OUT / job["id"]
    d.mkdir(parents=True, exist_ok=True)
    tmp = d / "job.json.tmp"
    tmp.write_text(json.dumps(job, indent=1))
    tmp.replace(d / "job.json")  # atomic: a crash never leaves half a job.json


def expire() -> int:
    """Retention: delete the audio of finished jobs older than KEEP_DAYS (and inputs that old), with the same fences
    as delete_files (never active jobs, their inputs, open files). Runs at start and every EXPIRE_EVERY_S."""
    cutoff = time.time() - KEEP_DAYS * 86400
    busy, opened = busy_paths(), open_paths()
    n = 0
    for f in (OUT / "_inputs").glob("*"):
        if f.stat().st_mtime < cutoff and not fence(f, busy, opened):
            n += delete_audio(f)
    for f in list(OUT.glob("*/job.json")):
        try:
            job = JOBS.get(f.parent.name) or json.loads(f.read_text())
        except ValueError:
            continue
        if job.get("created", 0) >= cutoff or job["status"] in ACTIVE:
            continue
        for a in [*f.parent.iterdir(), *(f.parent / "_raw").glob("*")]:
            if not fence(a, busy, opened):
                n += delete_audio(a)
        if drop_job_dir(f.parent):
            JOBS.pop(f.parent.name, None)
    return n


def load_jobs() -> list[dict]:
    """Load jobs from disk; returns the ones to resume (active when the gateway stopped)."""
    resume = []
    for f in OUT.glob("*/job.json"):
        try:
            job = json.loads(f.read_text())
        except ValueError:
            continue
        if job["status"] in ACTIVE:
            if job.get("request"):
                job.update(status="queued", resumed=job.get("resumed", 0) + 1)
                resume.append(job)
            else:  # an edit job or one from before requests were stored
                job.update(status="failed", error="interrupted by a server restart")
            save(job)
        JOBS[job["id"]] = job
    for job in JOBS.values():  # leftovers of a render the gateway was killed in (run_job removes them otherwise)
        raw = OUT / job["id"] / "_raw"
        if job["status"] not in ACTIVE and raw.is_dir() and not raw.is_symlink():
            for a in raw.iterdir():
                delete_audio(a)
    expire()
    return sorted(resume, key=lambda j: j["created"])


def public(job: dict) -> dict:
    """What the tools return: no local paths, no stored request."""
    j = {k: v for k, v in job.items() if k != "request"}
    j["files"] = [{k: v for k, v in f.items() if k != "path"} for f in job.get("files", [])]
    if job["status"] == "queued":
        ahead = [o for o in JOBS.values() if o["kind"] == job["kind"] and o["status"] in ACTIVE
                 and o["created"] < job["created"]]
        j["queuePosition"] = len(ahead) + 1
    return j


async def wait_for(job_id: str, seconds: float) -> dict:
    end = time.time() + max(0.0, min(seconds, 300.0))
    while JOBS[job_id]["status"] in ACTIVE and time.time() < end:
        await asyncio.sleep(1)
    return public(JOBS[job_id])


def new_job(kind: str, name: str, params: dict, status: str = "queued", inputs=(), request: dict | None = None) -> dict:
    """inputs: local files the job reads; delete_files will not touch them while the job is active.
    request: what to send to the worker ({endpoint, body, outputs}), kept so the job can be resumed."""
    job = {"id": uuid.uuid4().hex, "kind": kind, "status": status, "created": time.time(), "name": name,
           "params": params, "files": [], "error": None, "inputs": [str(p) for p in inputs if p]}
    if request:
        job["request"] = request
    JOBS[job["id"]] = job
    save(job)
    return job


def file_entry(job: dict, dst: Path, **extra) -> dict:
    return {**extra, "file": dst.name, "ref": f"{job['id']}/{dst.name}",
            "url": f"{PUBLIC_URL}/files/{job['id']}/{dst.name}", "durationS": round(sb.probe_duration(dst), 2),
            "bytes": dst.stat().st_size, "lufs": round(sb.measure_lufs(dst), 1), "path": str(dst)}


def spawn(job: dict) -> None:
    t = asyncio.create_task(run_job(job))
    TASKS[job["id"]] = t
    t.add_done_callback(lambda _: TASKS.pop(job["id"], None))


def start(kind: str, body: dict, outputs: list[dict], params: dict, inputs=(), endpoint: str = "/generate",
          gate: str = "off") -> str:
    """outputs: one {name, post} per item of the request (a single generation has one). gate: quality gate level
    ('off' / 'borderline' / 'accept'): takes are assessed, re-rendered with new seeds when none reaches it, and
    returned best first."""
    request = {"endpoint": endpoint, "body": body, "outputs": outputs, **({"gate": gate} if gate != "off" else {})}
    job = new_job(kind, outputs[0]["name"] if len(outputs) == 1 else f"batch_{len(outputs)}", params,
                  inputs=inputs, request=request)
    spawn(job)
    return job["id"]


async def worker_ready(kind: str, wait_s: float = 600) -> None:
    """Until the worker answers /health (Docker restarts a dead one within seconds)."""
    end = time.time() + wait_s
    async with httpx.AsyncClient(timeout=5) as c:
        while True:
            try:
                if (await c.get(f"{WORKERS[kind]}/health")).status_code == 200:
                    PIDS[kind] = (await c.get(f"{WORKERS[kind]}/control/status")).json()["pid"]
                    return
            except (httpx.HTTPError, ValueError, KeyError):
                pass
            if time.time() > end:
                raise TimeoutError(f"{kind} worker not up after {wait_s:.0f}s")
            await asyncio.sleep(2)


async def restart_worker(kind: str) -> None:
    """Ask the worker to exit; one too frozen to answer is killed by pid (same host only). Its supervisor (Docker's
    restart policy) starts it again."""
    async with httpx.AsyncClient(timeout=5) as c:
        try:
            await c.post(f"{WORKERS[kind]}/control/restart")
        except httpx.HTTPError:
            pid = PIDS.pop(kind, None)
            try:  # only a process that is still one of our workers (a pid can be reused)
                ours = pid and "_worker.py" in Path(f"/proc/{pid}/cmdline").read_bytes().decode(errors="ignore")
            except OSError:
                ours = False
            if ours:
                try:
                    os.kill(pid, signal.SIGKILL)
                    print(f"  killed frozen {kind} worker (pid {pid})", flush=True)
                except ProcessLookupError:
                    pass  # already dead: Docker is restarting it
    await asyncio.sleep(3)


async def free_idle_models(but: str) -> list[str]:
    """Restart (= unload) the other workers that hold a model but are not rendering."""
    freed = []
    async with httpx.AsyncClient(timeout=5) as c:
        for k, u in WORKERS.items():
            if k == but:
                continue
            try:
                st = (await c.get(f"{u}/control/status")).json()
                if st.get("loaded") and not st.get("busy"):
                    await c.post(f"{u}/control/restart")
                    freed.append(k)
            except (httpx.HTTPError, ValueError):
                pass
    return freed


async def call_worker(kind: str, path: str, body: dict, job: dict | None = None) -> dict:
    """POST to a worker with the reliability rules above. The caller holds LOCKS[kind]."""
    last = ""
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            await worker_ready(kind)
            if job is not None:
                job.update(status="running", attempt=attempt, started=job.get("started") or time.time())
                save(job)
            async with httpx.AsyncClient(timeout=httpx.Timeout(TIMEOUT_S[kind], connect=10)) as c:
                r = await c.post(WORKERS[kind] + path, json=body)
            if r.status_code == 200:
                return r.json()
            if 400 <= r.status_code < 500:
                raise Permanent(f"{kind} {r.status_code}: {r.text[:1500]}")
            last = f"{kind} {r.status_code}: {r.text[:1500]}"
            # a model error can be tied to the seed (MOSS-VoiceGenerator: seed 968455178 fails every time with a
            # split_with_sizes error, 1 and 2 work), so the retry renders with other seeds
            body = reseed(body, 7919 * attempt)
        except Permanent:
            raise
        except httpx.TimeoutException:
            last = f"{kind}: no answer within {TIMEOUT_S[kind]} s (hung)"
        except (httpx.HTTPError, OSError) as ex:  # connection refused/reset: the worker died or is restarting
            last = f"{kind}: {type(ex).__name__}: {ex}"
        if attempt == MAX_ATTEMPTS:
            break
        if job is not None:
            job.setdefault("errors", []).append(last)
            job.update(status="retrying", attempt=attempt)
            save(job)
        print(f"[retry {attempt}/{MAX_ATTEMPTS - 1}] {kind}{path}: {last[:300]}", flush=True)
        await restart_worker(kind)
        if MEMORY_RX.search(last):
            freed = await free_idle_models(kind)
            if freed:
                print(f"  freed idle models: {freed}", flush=True)
        await asyncio.sleep(BACKOFF_S[attempt - 1])
    raise RuntimeError(f"failed after {MAX_ATTEMPTS} attempts: {last}")


def reseed(body: dict, by: int) -> dict:
    b = dict(body)
    if "seed" in b:
        b["seed"] = (b["seed"] + by) % 2**31
    if "seeds" in b:
        b["seeds"] = [(s + by) % 2**31 for s in b["seeds"]]
    return b


VERDICT_RANK = {"accept": 0, "borderline": 1, "reject": 2}
GATE_ROUNDS = 2  # extra renders with new seeds when every take fails the gate


def take_key(q: dict) -> tuple:
    """Best take first: verdict, then audible AI artifacts, then production polish."""
    aud = (q.get("audibleArtifacts") or {}).get("worseThanPctOfReal", 50.0)
    return VERDICT_RANK.get(q.get("verdict"), 2), aud, -q.get("aesthetics", {}).get("PQ", 0)


async def gate_files(job: dict, files: list[dict]) -> None:
    """Assess each take (in place: file['quality'])."""
    kind = KIND_OF_JOB.get(job["kind"], "general")
    items = job["request"]["body"].get("items") or []
    for f in files:
        text = items[f["item"] - 1].get("text") if kind == "speech" and items else None
        try:
            q = await assess_path(Path(f["path"]), kind, expected_text=text)
            f["quality"] = {k: q[k] for k in ("verdict", "problems") if k in q} | {
                "audibleArtifactsPct": (q.get("audibleArtifacts") or {}).get("worseThanPctOfReal"),
                "PQ": q["aesthetics"]["PQ"], "_key": list(take_key(q))}
        except Exception as ex:  # noqa: BLE001  a gate failure must not lose the take
            f["quality"] = {"verdict": "unknown", "problems": [f"assessment failed: {ex}"], "_key": [1, 50.0, 0]}


async def run_job(job: dict) -> None:
    req, kind = job["request"], job["kind"]
    d = OUT / job["id"]
    raw_dir = d / "_raw"
    try:
        body = req["body"]
        for render in range(2 + (GATE_ROUNDS if req.get("gate") else 0)):  # re-render with new seeds when every
            # take fails post-processing (e.g. silent) or, with a quality gate, when none passes it
            shutil.rmtree(raw_dir, ignore_errors=True)
            async with LOCKS[kind]:
                try:
                    res = await call_worker(kind, req["endpoint"], {**body, "out_dir": str(raw_dir)}, job)
                except asyncio.CancelledError:
                    if job.get("cancelRequested"):  # the worker is still rendering it: stop it, while this job
                        await restart_worker(kind)  # still holds the lock, so the next job gets a fresh worker
                    raise
            job["worker"] = {k: v for k, v in res.items() if k != "files"}
            files, errors = [], []
            for f in res["files"]:
                item = f.get("item", 0)
                out = req["outputs"][item]
                rnd = f"_r{job['gateRound'] + 1}" if job.get("gateRound") else ""  # quality-gate re-render
                dst = d / f"{out['name']}{rnd}_{f['variant'] + 1:02d}.{out['post']['format']}"
                try:
                    await asyncio.to_thread(dsp.process, Path(f["path"]), dst, out["post"])
                except Exception as ex:  # one bad take (e.g. silent) must not sink the others
                    errors.append(f"{dst.name}: {ex}")
                    continue
                files.append(file_entry(job, dst, item=item + 1, name=out["name"], variant=f["variant"] + 1,
                                        seed=f["seed"]))
            gate = req.get("gate")
            if files and gate:
                await gate_files(job, files)
                kept = job.get("_gated", []) + files
                job["_gated"] = kept
                ok = [f for f in kept if VERDICT_RANK.get(f["quality"]["verdict"], 1) <= VERDICT_RANK[gate]]
                if not ok and job.get("gateRound", 0) < GATE_ROUNDS:
                    job["gateRound"] = job.get("gateRound", 0) + 1
                    job.setdefault("errors", []).append(f"quality gate: no take reached '{gate}', re-rendering "
                                                        f"(round {job['gateRound']}/{GATE_ROUNDS})")
                    body = reseed(body, 1000 * (job["gateRound"] + 1))
                    save(job)
                    continue
                files = sorted(kept, key=lambda f: f["quality"]["_key"])
                for f in files:
                    f["quality"].pop("_key", None)
                job.pop("_gated", None)
                job["gatePassed"] = bool(ok)
            if files:
                job.update(status="done", files=files, warnings=errors or None, error=None)
                return
            job.setdefault("errors", []).append("; ".join(errors) or "no output")
            body = reseed(body, 1000)
        raise RuntimeError("every take failed post-processing twice: " + job["errors"][-1])
    except Exception as ex:
        job.update(status="failed", error=str(ex))
    except asyncio.CancelledError:
        if not job.get("cancelRequested"):  # gateway shutdown: stays active in job.json and resumes on restart
            raise
        kept = sorted(job.pop("_gated", []), key=lambda f: f["quality"].pop("_key", None) or [])
        job.update(status="cancelled", files=kept, error="cancelled by the user")  # earlier gate rounds are kept
    finally:
        shutil.rmtree(raw_dir, ignore_errors=True)
        if job["status"] not in ACTIVE:  # on shutdown job.json stays as it was (resumed later)
            job["finished"] = time.time()
            job["elapsedS"] = round(job["finished"] - job.get("started", job["created"]), 1)
            save(job)


async def edit_job(kind: str, name: str, params: dict, fmt: str, fn, inputs=()) -> dict:
    """Synchronous ffmpeg job (process/mix/concat): fn(dst) writes the file."""
    job = new_job(kind, name, params, status="running", inputs=inputs)
    dst = OUT / job["id"] / f"{name}.{fmt}"
    try:
        await asyncio.to_thread(fn, dst)
        job.update(status="done", files=[file_entry(job, dst, item=1, name=name, variant=1)])
    except Exception as ex:
        job.update(status="failed", error=str(ex))
    job["finished"] = time.time()
    save(job)
    return public(job)


def slug(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", s.lower())[:40].strip("_") or "audio"


def seeds(seed: int | None, n: int) -> list[int]:
    if seed is None or seed < 0:
        return [random.randrange(2**31) for _ in range(n)]
    return [(seed + i) % 2**31 for i in range(n)]


async def resolve(ref: str | None) -> Path | None:
    """'<job_id>/<file>' or its /files/ URL -> the local file; another http(s) URL -> downloaded copy."""
    if not ref:
        return None
    m = REF_RX.fullmatch(ref.strip())
    if m:
        p = OUT / m[1] / m[2]
        if not p.is_file() or m[2] == "job.json":
            raise ValueError(f"no such file: {ref}")
        return p
    if re.match(r"https?://", ref):
        d = OUT / "_inputs"
        d.mkdir(parents=True, exist_ok=True)
        p = d / f"{uuid.uuid4().hex[:8]}_{slug(Path(ref.split('?')[0]).stem)}{Path(ref.split('?')[0]).suffix[:6]}"
        async with httpx.AsyncClient(timeout=300, follow_redirects=True) as c:
            r = await c.get(ref)
            r.raise_for_status()
        p.write_bytes(r.content)
        return p
    raise ValueError("audio refs are '<job_id>/<file>' (a result or upload_audio), or an http(s) URL")


# ----------------------------------------------------------------------------- safe deletion
AUDIO_EXT = {".ogg", ".mp3", ".opus", ".flac", ".wav", ".aif", ".aiff", ".m4a", ".aac"}
REF_RX = re.compile(r"(?:.*/files/)?([0-9a-f]{32})/([\w.\-]+)")
READING: dict[Path, int] = {}  # files a tool is reading right now (analyze, describe)


def reading_done(p: Path) -> None:
    READING[p] -= 1
    if READING[p] <= 0:
        READING.pop(p)


def under_out(p: Path) -> Path | None:
    """The real path of p if it is a regular file (not a symlink) strictly inside OUT, else None."""
    try:
        if p.is_symlink() or not p.is_file():
            return None
        r = p.resolve(strict=True)
    except OSError:
        return None
    root = OUT.resolve()
    return r if r != root and r.is_relative_to(root) and r.parent != root else None


def open_paths() -> set[str]:
    """Every file any process of this user has open right now (/proc/*/fd), e.g. a download being streamed."""
    out = set()
    for fd in Path("/proc").glob("[0-9]*/fd/*"):
        try:
            out.add(os.readlink(fd))
        except OSError:
            pass
    return out


def busy_paths() -> set[Path]:
    """Files of queued/running jobs and the inputs they read."""
    busy = {p.resolve() for p in READING}
    for j in JOBS.values():
        if j["status"] in ACTIVE:
            d = OUT / j["id"]
            busy |= {f.resolve() for f in d.rglob("*")} if d.is_dir() else set()
            busy |= {Path(i).resolve() for i in j.get("inputs", [])}
    return busy


def fence(p: Path, busy: set[Path], opened: set[str]) -> str | None:
    """Why p must not be deleted, or None."""
    r = under_out(p)
    if r is None:
        return "not a regular file inside the output folder"
    if r.suffix.lower() not in AUDIO_EXT:
        return "not an audio file"
    if r in busy:
        return "in use by a queued/running job"
    if str(r) in opened:
        return "open by a process (download or render in progress)"
    return None


def delete_audio(p: Path) -> bool:
    """Unlink p only if it is an audio file inside OUT (last line of defence for every deletion here)."""
    r = under_out(p)
    if r is None or r.suffix.lower() not in AUDIO_EXT:
        return False
    r.unlink()
    return True


def drop_job_dir(d: Path) -> bool:
    """Remove a job folder once only its job.json (and empty _raw) is left; anything else keeps it."""
    if d.is_symlink() or not d.is_dir() or d.resolve().parent != OUT.resolve() \
            or not re.fullmatch(r"[0-9a-f]{32}", d.name):
        return False
    raw = d / "_raw"
    if raw.is_dir() and not raw.is_symlink() and not any(raw.iterdir()):
        raw.rmdir()
    left = [f.name for f in d.iterdir()]
    if left not in ([], ["job.json"]):
        return False
    if left:
        (d / "job.json").unlink()
    d.rmdir()
    return True


def lora_path(name: str | None, dit: str) -> tuple[str | None, dict]:
    if not name or name.lower() == "none":
        return None, {}
    info = LORAS.get(name)
    p = Path(info["path"] if info else name).expanduser()
    if not info and not p.is_absolute():
        p = LORA_DIR / name
    if not (p / "adapter_config.json").is_file():
        raise ValueError(f"unknown LoRA {name!r}: use one of {sorted(LORAS)} or a peft adapter dir "
                         f"(relative to $ACESTEP_LORA_DIR)")
    base = (info or {}).get("base") or Path(json.loads((p / "adapter_config.json").read_text())
                                            .get("base_model_name_or_path", "")).name
    if base and base != dit:
        raise ValueError(f"LoRA {name!r} was trained on {base}; set dit_model={base!r}")
    return str(p), info or {}


async def ace_lm(path: str, body: dict) -> dict:
    async with LOCKS["ace-step"]:
        d = await call_worker("ace-step", path, body)
    return {k: d.get(k) for k in ("caption", "lyrics", "bpm", "keyscale", "timesignature", "duration", "language",
                                  "instrumental", "status_message") if k in d}


# ----------------------------------------------------------------------------- MCP
mcp = FastMCP(
    "audio",
    instructions=(
        "Professional audio generation on a DGX Spark. Sound effects: generate_sound_effect / "
        "generate_sound_effects_batch (MOSS-SoundEffect v2, up to 30 s, 48 kHz). Music: generate_music (ACE-Step "
        "1.5, 10-600 s, instrumental or sung, LoRA styles, cover/repaint edits); write_song / refine_song_prompt / "
        "describe_music use its songwriting LM. Speech: generate_speech / generate_speech_batch (Chatterbox by "
        "default, 23 languages; MOSS-TTS as engine='moss' for exact pauses / target length). The speech models take "
        "NO style instructions: the voice (timbre, accent, character) comes only from the reference voice. So when "
        "the user describes a character voice ('a gravelly old pirate captain, Spanish from Spain, says: ¡Arr, hola "
        "marinero!'), split it: the voice description, in English, goes to design_voice(description, language) -> "
        "save_voice(best ref, name) once; then every line is generate_speech(text, language, voice=name, "
        "exaggeration 0.7-1.0 for shouting/theatrical). Reuse a saved voice (list_voices) instead of designing a new one "
        "for each line; same character = same voice, and one voice can serve several characters. A voice is one "
        "portable .wav: keep it in the project with curl -o <file> on download_voice's url; bring a local one "
        "back with curl -T file '<server>/voices/<name>.wav'; any other local audio input: curl --data-binary "
        "@file '<server>/files?filename=x.wav' -> ref (no base64 through the model unless there is no shell); save_voice also stores the voice's default exaggeration / cfg_weight. Quality gate: assess_quality "
        "(is it canned/AI-sounding? verdict + reasons for sfx, music and speech). Post-production without regenerating: process_audio (cut, EQ, "
        "compressor, reverb, pitch/tempo, loops on bars, loudness, 24-bit), mix_audio (layers), concat_audio, "
        "analyze_audio (loudness, peaks, spectrum, loop seam, spectrogram). disk_usage / delete_files free space "
        "(dry run first). Read get_prompting_guide first. "
        "Generation is asynchronous: tools wait up to wait_seconds and return the job; if it is still queued/"
        "running call get_job(job_id); cancel_job stops queued/running jobs (all_queued empties a queue). Files carry a 'ref' (use it as input to other tools) and a download url. "
        "RULES TO AVOID LOOPS: generation tools already assess every take and re-render up to 2 extra rounds "
        "themselves (quality_gate); files come back best first - use files[0]. Do not call a generation tool again "
        "just to chase an 'accept': at most 1-2 more tries per asset, and only to fix a concrete problem (wrong "
        "words, distortion, wrong content) by changing the text/prompt or settings. 'AI artifacts' for speech is "
        "informational: every current open TTS scores above 99 % (measured on MOSS and Chatterbox) and "
        "regenerating will not change it; ACE-Step music is usually 'borderline' for the same reason - use it."),
    host=HOST, port=PORT, stateless_http=True, json_response=True,
    max_request_body_size=64 * 2**20,  # upload_audio
    transport_security=TransportSecuritySettings(
        enable_dns_rebinding_protection=True,
        allowed_hosts=[*HOSTS, f"127.0.0.1:{PORT}", f"localhost:{PORT}"],
        allowed_origins=[*(f"https://{h}" for h in HOSTS), f"http://127.0.0.1:{PORT}", f"http://localhost:{PORT}"]),
)

# shared parameter types
Fmt = Annotated[Format, Field(description="ogg (game runtime), mp3/opus (web), wav/flac (masters)")]
Bits = Annotated[Literal[16, 24, 32], Field(description="bit depth for wav/flac (32 = float wav; flac max 24)")]
Lufs = Annotated[float | None, Field(ge=-70, le=0, description="static gain to this integrated loudness, capped at "
                                                               "true_peak_db; null = leave the level alone")]
TruePeak = Annotated[float, Field(ge=-20, le=0, description="true-peak ceiling in dBTP for the loudness gain")]
Trim = Annotated[bool, Field(description="cut leading/trailing silence")]
LoopX = Annotated[float, Field(ge=0, le=30, description="seconds of tail crossfaded into the head for a seamless "
                                                        "loop (0 = not a loop: fades instead)")]
FadeIn = Annotated[float, Field(ge=0, le=30, description="fade-in seconds (ignored for loops)")]
FadeOut = Annotated[float, Field(ge=0, le=60, description="fade-out seconds (ignored for loops)")]
Highpass = Annotated[float | None, Field(ge=10, le=2000, description="highpass in Hz (30 removes inaudible "
                                                                     "sub-bass rumble), null = off")]
Rate = Annotated[int, Field(ge=8000, le=96000, description="output sample rate (opus is always 48000)")]
Wait = Annotated[float, Field(ge=0, le=300, description="seconds to wait for the job before returning it")]
Name = Annotated[str | None, Field(description="base file name (default: from the prompt)")]
Ref = Annotated[str, Field(description="audio: '<job_id>/<file>' (a result's ref or upload_audio) or an http(s) URL")]
Gate = Annotated[Literal["off", "borderline", "accept"], Field(description="quality gate: every take is assessed "
                 "(assess_quality: canned/AI artifacts, fidelity, speech accuracy) and re-rendered with new seeds "
                 "(up to 2 more rounds) when none reaches this level; files come back best first with their "
                 "verdict. 'off' = faster, no assessment")]


def sfx_post(fmt, lufs, tp, trim, max_s, loop_x, fi, fo, hp, rate, ch, bits) -> dict:
    # a loop keeps its edges (no silence trim) and is rendered loop_x longer: the crossfade eats that much
    return {"format": fmt, "loudness_lufs": lufs, "true_peak_db": tp, "trim_silence": trim and not loop_x,
            "max_seconds": max_s + loop_x if loop_x else max_s,
            "loop_crossfade_s": loop_x, "fade_in_s": fi, "fade_out_s": fo, "highpass_hz": hp, "sample_rate": rate,
            "channels": ch, "bit_depth": bits}


@mcp.tool()
async def generate_sound_effect(
    prompt: Annotated[str, Field(description="source + action + material + space + perspective, in English, e.g. "
                                             "'heavy oak door creaking open slowly, iron hinges, stone hall reverb'")],
    duration_s: Annotated[float, Field(ge=0.5, le=30, description="target length in seconds (model max 30)")] = 5.0,
    negative_prompt: Annotated[str, Field(description="what must not be heard (CFG negative), e.g. 'music, "
                                                      "speech, modern machinery'")] = "",
    hifi: Hifi = "mild",
    variants: Annotated[int, Field(ge=1, le=16, description="how many different takes (rendered 4 per batch)")] = 1,
    seed: Annotated[int | None, Field(description="seed (null/-1 = random); same seed + prompt + variants "
                                                  "reproduces the takes")] = None,
    steps: Annotated[int, Field(ge=1, le=200, description="diffusion steps (card 100; 50 sounds the same, 2x "
                                                          "faster)")] = 50,
    cfg_scale: Annotated[float, Field(ge=0, le=20, description="classifier-free guidance: prompt adherence")] = 4.0,
    sigma_shift: Annotated[float, Field(ge=0.1, le=20, description="flow-matching timestep shift")] = 5.0,
    duration_hint: Annotated[bool, Field(description="append ' duration: Xs' to the prompt (training "
                                                     "convention); off = prompt verbatim")] = True,
    format: Fmt = "ogg",
    bit_depth: Bits = 16,
    loudness_lufs: Lufs = -16.0,
    true_peak_db: TruePeak = -1.0,
    trim_silence: Trim = True,
    loop_crossfade_s: LoopX = 0.0,
    fade_in_s: FadeIn = 0.005,
    fade_out_s: FadeOut = 0.02,
    highpass_hz: Highpass = None,
    channels: Annotated[Literal[1, 2], Field(description="1 = mono (model output), 2 = dual-mono stereo")] = 1,
    sample_rate: Rate = 48000,
    name: Name = None,
    quality_gate: Gate = "borderline",
    wait_seconds: Wait = 60,
) -> dict:
    """Sound effects with MOSS-SoundEffect v2 (48 kHz, up to 30 s). Takes ~10-30 s once loaded (first call after idle
    ~1-2 min). Files come back best first with a quality verdict: use files[0]; variants=2-4 gives the gate more to
    choose from at almost no extra cost (4 render in one pass).
    Prompt: one sound event, English, concrete: source + action + material + space + perspective ("heavy oak door
    slams shut, iron latch, stone hall reverb, close"). Compound sounds (impact + debris + tail): generate layers and
    mix_audio them. Words that HURT: crisp, sharp, bright, detailed transients, hi-fi, studio, 48 kHz (the model
    over-brightens into harsh hiss: measured 3.3x brighter than the real sound with such tags; hifi="mild" already
    adds the right amount); lo-fi, muffled, telephone, old recording (renders literally dull). Loops: ambiences
    20-30 s with loop_crossfade_s 1-3."""
    item = {"prompt": prompt + HIFI_TAGS[hifi][0],
            "negative_prompt": ", ".join(x for x in (negative_prompt, HIFI_TAGS[hifi][1]) if x),
            "seconds": min(30.0, duration_s + loop_crossfade_s), "variants": variants, "duration_hint": duration_hint}
    s = seed if seed is not None and seed >= 0 else random.randrange(2**31)
    body = {"items": [item], "steps": steps, "cfg_scale": cfg_scale, "sigma_shift": sigma_shift, "seed": s}
    post = sfx_post(format, loudness_lufs, true_peak_db, trim_silence, duration_s, loop_crossfade_s, fade_in_s,
                    fade_out_s, highpass_hz, sample_rate, channels, bit_depth)
    job_id = start("moss2", body, [{"name": slug(name or prompt), "post": post}],
                   {**item, "steps": steps, "cfg_scale": cfg_scale, "sigma_shift": sigma_shift, "seed": s},
                   gate=quality_gate)
    return await wait_for(job_id, wait_seconds)


class SfxItem(BaseModel):
    prompt: str = Field(description="what it should sound like (English)")
    name: str | None = Field(None, description="file base name, e.g. 'door_open' (default: from the prompt)")
    duration_s: float = Field(3.0, ge=0.5, le=30)
    negative_prompt: str = ""
    variants: int = Field(1, ge=1, le=16)
    loop_crossfade_s: float = Field(0.0, ge=0, le=30, description=">0 = seamless loop (ambiences)")
    loudness_lufs: float | None = Field(-16.0, ge=-70, le=0, description="e.g. -16 sfx, -24 ambience")
    highpass_hz: float | None = Field(None, ge=10, le=2000)
    channels: Literal[1, 2] = 1


@mcp.tool()
async def generate_sound_effects_batch(
    items: Annotated[list[SfxItem], Field(min_length=1, max_length=64, description="one entry per sound; the "
                                          "model renders 4 clips per pass mixed across entries")],
    hifi: Hifi = "mild",
    seed: Annotated[int | None, Field(description="base seed (null = random)")] = None,
    steps: Annotated[int, Field(ge=1, le=200)] = 50,
    cfg_scale: Annotated[float, Field(ge=0, le=20)] = 4.0,
    sigma_shift: Annotated[float, Field(ge=0.1, le=20)] = 5.0,
    format: Fmt = "ogg",
    bit_depth: Bits = 16,
    true_peak_db: TruePeak = -1.0,
    trim_silence: Trim = True,
    sample_rate: Rate = 48000,
    quality_gate: Gate = "borderline",
    wait_seconds: Wait = 120,
) -> dict:
    """A whole sound list in one job (e.g. a game's effects): per entry prompt, name, length, variants, loop and
    loudness; the model renders 4 clips per pass across entries, so this is much faster than one call per sound.
    Same prompt rules as generate_sound_effect (one event per prompt, no crisp/sharp/hi-fi/lo-fi words). Files are
    named <name>_NN, carry their item number, and each item's takes come back best first."""
    s = seed if seed is not None and seed >= 0 else random.randrange(2**31)
    body = {"items": [{"prompt": it.prompt + HIFI_TAGS[hifi][0],
                       "negative_prompt": ", ".join(x for x in (it.negative_prompt, HIFI_TAGS[hifi][1]) if x),
                       "seconds": min(30.0, it.duration_s + it.loop_crossfade_s), "variants": it.variants}
                      for it in items],
            "steps": steps, "cfg_scale": cfg_scale, "sigma_shift": sigma_shift, "seed": s}
    names, outputs = set(), []
    for i, it in enumerate(items):
        n = slug(it.name or it.prompt)
        n = n if n not in names else f"{n}_{i + 1}"
        names.add(n)
        outputs.append({"name": n, "post": sfx_post(format, it.loudness_lufs, true_peak_db, trim_silence,
                                                     it.duration_s, it.loop_crossfade_s, 0.005, 0.02,
                                                     it.highpass_hz, sample_rate, it.channels, bit_depth)})
    job_id = start("moss2", body, outputs, {**body, "names": [o["name"] for o in outputs]}, gate=quality_gate)
    return await wait_for(job_id, wait_seconds)


@mcp.tool()
async def generate_music(
    caption: Annotated[str, Field(max_length=512, description="genre + instruments + mood + production, English, "
                                  "e.g. 'dark fantasy dungeon synth, mellotron choir, slow harpsichord melody, deep "
                                  "hall reverb'. Never 'no X' (use lm_negative_prompt)")] = "",
    lyrics: Annotated[str, Field(max_length=4096, description="lyrics with section tags ([Intro] [Verse] "
                                 "[Chorus] [Bridge] [Outro]...), or '[Instrumental]'")] = "[Instrumental]",
    instrumental: Annotated[bool | None, Field(description="force instrumental (null = instrumental when lyrics "
                                                           "are empty or '[Instrumental]')")] = None,
    vocal_language: Annotated[str, Field(description="lyrics language code (en, es, ja...; see get_options) or "
                                                     "'unknown'")] = "unknown",
    duration_s: Annotated[float | None, Field(ge=10, le=600, description="length in seconds (null = the model "
                                                                         "decides)")] = 60.0,
    bpm: Annotated[int | None, Field(ge=30, le=300, description="tempo (null = auto)")] = None,
    keyscale: Annotated[str, Field(description="key, e.g. 'D minor', 'F# major' (empty = auto)")] = "",
    timesignature: Annotated[Literal["", "2", "3", "4", "6"], Field(description="beats per bar: 2=2/4, 3=3/4, "
                             "4=4/4, 6=6/8 (empty = auto)")] = "",
    variants: Annotated[int, Field(ge=1, le=8, description="how many takes (one seed each)")] = 1,
    seed: Annotated[int | None, Field(description="seed of the first take, next takes seed+1... (null = "
                                                  "random)")] = None,
    lora: Annotated[str | None, Field(description="style LoRA: a name from get_options (e.g. "
                                                  "'dark_dungeon_atmos', xl-sft only) or null")] = None,
    lora_scale: Annotated[float, Field(ge=0, le=1, description="LoRA strength (0.5 = blend, 1 = full)")] = 1.0,
    add_trigger: Annotated[bool, Field(description="prepend the LoRA's trigger word to the caption if "
                                                   "missing")] = True,
    task_type: Annotated[Literal["text2music", "cover", "cover-nofsq", "repaint", "extract", "lego", "complete"],
                         Field(description="text2music = new piece; cover = restyle src_audio; repaint = redo "
                               "repainting_start..end of src_audio; extract/lego/complete = stem tasks (base "
                               "models only)")] = "text2music",
    src_audio: Annotated[str | None, Field(description="source audio ref for cover/repaint/extract/lego/"
                                                       "complete")] = None,
    reference_audio: Annotated[str | None, Field(description="style reference audio ref")] = None,
    repainting_start: Annotated[float, Field(description="repaint/lego: region start (s)")] = 0.0,
    repainting_end: Annotated[float, Field(description="repaint/lego: region end (s), -1 = to the end")] = -1,
    audio_cover_strength: Annotated[float, Field(ge=0, le=1, description="cover: 0.3-0.5 big change, 0.7-0.9 "
                                                                         "subtle")] = 1.0,
    cover_noise_strength: Annotated[float, Field(ge=0, le=1, description="cover: 0 = from pure noise, 1 = "
                                                                         "closest to src_audio")] = 0.0,
    dit_model: Annotated[str, Field(description="acestep-v15-xl-sft (best, 50 steps + CFG) or acestep-v15-turbo "
                                                "(fast, 8 steps). Switching reloads it (~1 min)")] = "acestep-v15-xl-sft",
    lm_model: Annotated[str, Field(description="planning LM (acestep-5Hz-lm-1.7B / -4B) or 'none' for DiT only")]
    = "acestep-5Hz-lm-1.7B",
    thinking: Annotated[bool, Field(description="let the LM plan structure/melody codes before the DiT")] = True,
    inference_steps: Annotated[int | None, Field(ge=1, le=200, description="null = 8 turbo / 50 otherwise")] = None,
    guidance_scale: Annotated[float, Field(ge=0, le=30, description="CFG (non-turbo)")] = 7.0,
    shift: Annotated[float, Field(gt=0, le=10, description="timestep shift")] = 3.0,
    infer_method: Annotated[Literal["ode", "sde"], Field()] = "ode",
    sampler_mode: Annotated[Literal["euler", "heun"], Field()] = "euler",
    use_adg: Annotated[bool, Field(description="adaptive dual guidance (base models)")] = False,
    cfg_interval_start: Annotated[float, Field(ge=0, le=1)] = 0.0,
    cfg_interval_end: Annotated[float, Field(ge=0, le=1)] = 1.0,
    lm_temperature: Annotated[float, Field(ge=0, le=2)] = 0.85,
    lm_cfg_scale: Annotated[float, Field(ge=0, le=10)] = 2.0,
    lm_top_k: Annotated[int, Field(ge=0, description="0 = off")] = 0,
    lm_top_p: Annotated[float, Field(gt=0, le=1)] = 0.9,
    lm_negative_prompt: Annotated[str, Field(description="what to steer away from, e.g. 'vocals, drum kit, EDM, "
                                                         "lo-fi, hiss'")] = "NO USER INPUT",
    use_cot_metas: Annotated[bool | None, Field(description="LM fills bpm/key/time signature/duration (null = "
                                                            "only when one of them is missing)")] = None,
    use_cot_caption: Annotated[bool, Field(description="LM rewrites the caption")] = False,
    use_cot_language: Annotated[bool, Field(description="LM detects the vocal language")] = True,
    advanced: Annotated[dict[str, Any] | None, Field(description="any other ACE-Step GenerationParams field "
                        "verbatim, e.g. {'timesteps': [...], 'dcw_enabled': true, 'repaint_mode': 'aggressive', "
                        "'retake_variance': 0.2, 'audio_codes': '...', 'flow_edit_morph': true}")] = None,
    loop_bars: Annotated[bool, Field(description="seamless game loop cut on whole bars (needs bpm; time signature "
                                                 "default 4). Uses loop_crossfade_s, 2 s if 0")] = False,
    format: Fmt = "mp3",
    bit_depth: Bits = 16,
    loudness_lufs: Lufs = -18.0,
    true_peak_db: TruePeak = -1.0,
    trim_silence: Trim = False,
    loop_crossfade_s: LoopX = 0.0,
    fade_in_s: FadeIn = 0.0,
    fade_out_s: FadeOut = 1.0,
    highpass_hz: Highpass = None,
    sample_rate: Rate = 48000,
    name: Name = None,
    quality_gate: Gate = "borderline",
    wait_seconds: Wait = 60,
) -> dict:
    """Music with ACE-Step 1.5 (stereo 48 kHz, 10-600 s, instrumental or sung, LoRA styles, cover/repaint edits).
    ~15 s per minute of music once loaded (first call ~1 min more). Files come back best first: use files[0].
    Its takes are usually 'borderline' on AI artifacts: that is normal for this model, use them.
    Caption: genre + instruments + mood + production ("dark tavern folk, fiddle, hurdy-gurdy, warm, clean mix").
    Words that HURT: lo-fi, cassette, vinyl, tape (rendered as hiss and a muddy mix); "no X" / "without X" (the
    encoder reads it as X: put unwanted things in lm_negative_prompt). Give bpm / keyscale / timesignature when you
    know them; loop_bars=true for game loops. Lyrics carry the structure ([Verse], [Chorus]...)."""
    lm = None if lm_model.lower() in ("", "none", "off") else lm_model
    lp, linfo = lora_path(lora, dit_model)
    if lp and add_trigger and linfo.get("trigger") and linfo["trigger"] not in caption:
        caption = f"{linfo['trigger']}, {caption}".strip(", ")
    instr = instrumental if instrumental is not None else lyrics.strip().lower() in ("", "[instrumental]")
    if loop_bars and not bpm:
        raise ValueError("loop_bars needs bpm")
    loop_x = (loop_crossfade_s or 2.0) if loop_bars else loop_crossfade_s
    render_s = min(600.0, duration_s + loop_x) if duration_s and loop_x else duration_s
    src, ref = await resolve(src_audio), await resolve(reference_audio)
    params = {
        "task_type": task_type, "caption": caption, "lyrics": lyrics or "[Instrumental]", "instrumental": instr,
        "vocal_language": "unknown" if instr else vocal_language, "bpm": bpm, "keyscale": keyscale,
        "timesignature": timesignature, "duration": render_s or -1.0,
        "src_audio": str(src) if src else None, "reference_audio": str(ref) if ref else None,
        "repainting_start": repainting_start, "repainting_end": repainting_end,
        "audio_cover_strength": audio_cover_strength, "cover_noise_strength": cover_noise_strength,
        "inference_steps": inference_steps or (8 if "turbo" in dit_model else 50),
        "guidance_scale": guidance_scale, "shift": shift, "infer_method": infer_method,
        "sampler_mode": sampler_mode, "use_adg": use_adg, "cfg_interval_start": cfg_interval_start,
        "cfg_interval_end": cfg_interval_end, "thinking": thinking and lm is not None,
        "lm_temperature": lm_temperature, "lm_cfg_scale": lm_cfg_scale, "lm_top_k": lm_top_k, "lm_top_p": lm_top_p,
        "lm_negative_prompt": lm_negative_prompt,
        "use_cot_metas": use_cot_metas if use_cot_metas is not None else not (bpm and keyscale and timesignature),
        "use_cot_caption": use_cot_caption, "use_cot_language": use_cot_language,
        **(advanced or {}),
    }
    sd = seeds(seed, variants)
    body = {"dit": dit_model, "lm": lm, "lora": lp, "lora_scale": lora_scale, "params": params, "seeds": sd}
    post = {"format": format, "bit_depth": bit_depth, "loudness_lufs": loudness_lufs, "true_peak_db": true_peak_db,
            "trim_silence": trim_silence, "loop_crossfade_s": loop_x, "fade_in_s": fade_in_s,
            "fade_out_s": fade_out_s, "highpass_hz": highpass_hz, "sample_rate": sample_rate,
            "bar_s": 60.0 / bpm * int(timesignature or 4) if loop_bars else None}
    shown = {**params, "dit_model": dit_model, "lm_model": lm, "lora": lora, "lora_scale": lora_scale, "seeds": sd,
             "src_audio": src_audio, "reference_audio": reference_audio, "loop_bars": loop_bars}
    job_id = start("ace-step", body, [{"name": slug(name or caption or task_type), "post": post}], shown,
                   inputs=(src, ref), gate=quality_gate)
    return await wait_for(job_id, wait_seconds)


LmModel = Annotated[str, Field(description="songwriting LM: acestep-5Hz-lm-1.7B or acestep-5Hz-lm-4B")]
Temp = Annotated[float, Field(ge=0, le=2, description="creativity")]


@mcp.tool()
async def write_song(
    description: Annotated[str, Field(description="the idea in ENGLISH (other languages give garbage), e.g. 'a "
                                                  "pirate sea shanty about a cursed treasure, drunken sailors choir'")],
    instrumental: bool = False,
    vocal_language: Annotated[str | None, Field(description="lyrics language (en, es...); without it the LM picks "
                                                            "one at random")] = "en",
    lm_model: LmModel = "acestep-5Hz-lm-1.7B",
    temperature: Temp = 0.85,
    top_k: int | None = None,
    top_p: float | None = None,
    repetition_penalty: float = 1.0,
) -> dict:
    """ACE-Step's songwriter LM: turns a short idea into a full brief (caption, structured lyrics, bpm, key, time
    signature, duration, language) ready to pass to generate_music. Its lyrics are serviceable, not great:
    review and rewrite them (or write your own) before generating."""
    r = await ace_lm("/lm/create", {"lm": lm_model, "query": description, "instrumental": instrumental,
                                    "vocal_language": vocal_language, "temperature": temperature, "top_k": top_k,
                                    "top_p": top_p, "repetition_penalty": repetition_penalty})
    return {**r, "generate_music_args": music_args(r)}


@mcp.tool()
async def refine_song_prompt(
    caption: str,
    lyrics: str = "[Instrumental]",
    bpm: int | None = None,
    keyscale: str = "",
    timesignature: str = "",
    duration_s: float | None = None,
    vocal_language: str = "",
    lm_model: LmModel = "acestep-5Hz-lm-1.7B",
    temperature: Temp = 0.85,
    top_k: int | None = None,
    top_p: float | None = None,
    repetition_penalty: float = 1.0,
) -> dict:
    """ACE-Step's LM polishes your caption + lyrics into the form the model understands best and fills the missing
    metadata (the values you give are kept as constraints)."""
    meta = {k: v for k, v in {"bpm": bpm, "keyscale": keyscale, "timesignature": timesignature,
                              "duration": duration_s, "language": vocal_language}.items() if v}
    r = await ace_lm("/lm/format", {"lm": lm_model, "caption": caption, "lyrics": lyrics, "user_metadata": meta or None,
                                    "temperature": temperature, "top_k": top_k, "top_p": top_p,
                                    "repetition_penalty": repetition_penalty})
    return {**r, "generate_music_args": music_args(r)}


@mcp.tool()
async def describe_music(
    audio: Ref,
    lm_model: LmModel = "acestep-5Hz-lm-1.7B",
    temperature: Temp = 0.7,
) -> dict:
    """Listen to a track (a result, an upload or a URL) and describe it the way ACE-Step would prompt it: caption,
    lyrics, bpm, key, time signature, duration, language. Approximate: the key is usually right, genre/instruments
    roughly, bpm can be far off (verify it). Use it as a starting point to imitate a reference."""
    p = await resolve(audio)
    READING[p] = READING.get(p, 0) + 1
    try:
        r = await ace_lm("/lm/understand", {"lm": lm_model, "audio": str(p), "temperature": temperature})
    finally:
        reading_done(p)
    return {**r, "generate_music_args": music_args(r)}


def music_args(r: dict) -> dict:
    ts = str(r.get("timesignature") or "").split("/")[0]
    return {k: v for k, v in {
        "caption": r.get("caption"), "lyrics": r.get("lyrics"), "bpm": r.get("bpm"), "keyscale": r.get("keyscale"),
        "timesignature": ts if ts in ("2", "3", "4", "6") else None,
        "duration_s": min(600, max(10, r["duration"])) if r.get("duration") else None,
        "vocal_language": r.get("language")}.items() if v not in (None, "")}


class Compressor(BaseModel):
    threshold_db: float = Field(-18, ge=-60, le=0)
    ratio: float = Field(3, ge=1, le=20)
    attack_ms: float = Field(10, ge=0.01, le=2000)
    release_ms: float = Field(120, ge=0.01, le=9000)
    makeup_db: float = Field(0, ge=0, le=36)
    knee_db: float = Field(2.8, ge=1, le=8)


class Reverb(BaseModel):
    length_s: float = Field(2.0, ge=0.1, le=10, description="decay time (-60 dB)")
    wet: float = Field(0.3, ge=0, le=2)
    dry: float = Field(1.0, ge=0, le=2)
    predelay_ms: int = Field(20, ge=0, le=500)
    lowpass_hz: float = Field(6000, ge=500, le=20000, description="darkness of the tail")


@mcp.tool()
async def process_audio(
    audio: Ref,
    start_s: Annotated[float | None, Field(ge=0, description="cut: keep from here")] = None,
    end_s: Annotated[float | None, Field(gt=0, description="cut: keep until here")] = None,
    reverse: bool = False,
    highpass_hz: Annotated[float | None, Field(ge=10, le=5000)] = None,
    lowpass_hz: Annotated[float | None, Field(ge=200, le=24000)] = None,
    eq_low_db: Annotated[float | None, Field(ge=-24, le=24, description="low shelf gain")] = None,
    eq_low_hz: Annotated[float, Field(ge=20, le=500)] = 120,
    eq_mid_db: Annotated[float | None, Field(ge=-24, le=24, description="peaking band gain")] = None,
    eq_mid_hz: Annotated[float, Field(ge=100, le=10000)] = 1000,
    eq_mid_q: Annotated[float, Field(ge=0.1, le=10)] = 1.0,
    eq_high_db: Annotated[float | None, Field(ge=-24, le=24, description="high shelf gain (air/brightness)")] = None,
    eq_high_hz: Annotated[float, Field(ge=1000, le=20000)] = 8000,
    pitch_semitones: Annotated[float | None, Field(ge=-24, le=24, description="pitch shift keeping the "
                                                                              "length")] = None,
    tempo: Annotated[float | None, Field(ge=0.25, le=4, description="speed factor keeping the pitch (1.1 = 10% "
                                                                    "faster)")] = None,
    compressor: Annotated[Compressor | None, Field(description="dynamics: louder perceived level for peaky "
                                                               "one-shots, glue for mixes")] = None,
    gain_db: Annotated[float | None, Field(ge=-60, le=40)] = None,
    reverb: Annotated[Reverb | None, Field(description="algorithmic convolution reverb (space, tail)")] = None,
    trim_silence: bool = False,
    loop_crossfade_s: LoopX = 0.0,
    loop_bpm: Annotated[float | None, Field(ge=30, le=300, description="with loop_crossfade_s: cut the loop on "
                                                                       "whole bars of this tempo")] = None,
    loop_beats_per_bar: Annotated[int, Field(ge=1, le=12)] = 4,
    fade_in_s: FadeIn = 0.0,
    fade_out_s: FadeOut = 0.0,
    max_seconds: Annotated[float | None, Field(gt=0)] = None,
    loudness_lufs: Lufs = None,
    true_peak_db: TruePeak = -1.0,
    channels: Annotated[Literal[1, 2] | None, Field(description="null = keep")] = None,
    sample_rate: Annotated[int | None, Field(ge=8000, le=96000, description="null = keep")] = None,
    format: Fmt = "wav",
    bit_depth: Bits = 24,
    name: Name = None,
) -> dict:
    """Post-production on an existing file without regenerating it: cut, reverse, filters, 3-band EQ, pitch/tempo
    (rubberband), compressor, gain, reverb, silence trim, seamless loop (optionally on whole bars), fades,
    loudness normalisation (static gain capped at a true peak), resample, channels, format and bit depth.
    Stages run in that order. Returns a new file (ref + url); the source is untouched."""
    src = await resolve(audio)
    p = {"start_s": start_s, "end_s": end_s, "reverse": reverse, "highpass_hz": highpass_hz, "lowpass_hz": lowpass_hz,
         "eq_low_db": eq_low_db, "eq_low_hz": eq_low_hz, "eq_mid_db": eq_mid_db, "eq_mid_hz": eq_mid_hz,
         "eq_mid_q": eq_mid_q, "eq_high_db": eq_high_db, "eq_high_hz": eq_high_hz,
         "pitch_semitones": pitch_semitones, "tempo": tempo,
         "compressor": compressor.model_dump() if compressor else None, "gain_db": gain_db,
         "reverb": reverb.model_dump() if reverb else None, "trim_silence": trim_silence,
         "loop_crossfade_s": loop_crossfade_s,
         "bar_s": 60.0 / loop_bpm * loop_beats_per_bar if loop_bpm and loop_crossfade_s else None,
         "fade_in_s": fade_in_s, "fade_out_s": fade_out_s, "max_seconds": max_seconds,
         "loudness_lufs": loudness_lufs, "true_peak_db": true_peak_db, "channels": channels,
         "sample_rate": sample_rate, "format": format, "bit_depth": bit_depth}
    nm = slug(name or f"{src.stem}_edit")
    return await edit_job("edit", nm, {"source": audio, **p}, format, lambda dst: dsp.process(src, dst, p),
                          inputs=[src])


class Layer(BaseModel):
    audio: str = Field(description="ref of the layer ('<job_id>/<file>' or URL)")
    gain_db: float = Field(0.0, ge=-60, le=24)
    offset_s: float = Field(0.0, ge=0, le=600, description="start time in the mix")
    pan: float = Field(0.0, ge=-1, le=1, description="-1 left, 0 centre, 1 right")


@mcp.tool()
async def mix_audio(
    layers: Annotated[list[Layer], Field(min_length=1, max_length=32)],
    loudness_lufs: Lufs = None,
    true_peak_db: TruePeak = -1.0,
    fade_in_s: FadeIn = 0.0,
    fade_out_s: FadeOut = 0.0,
    loop_crossfade_s: LoopX = 0.0,
    channels: Annotated[Literal[1, 2], Field()] = 2,
    format: Fmt = "wav",
    bit_depth: Bits = 24,
    name: Name = None,
) -> dict:
    """Layer several files into one (sound design: impact + debris + tail; music + ambience bed): per-layer gain,
    start offset and constant-power pan, summed without normalisation, then loudness/fades/format."""
    paths = [await resolve(ly.audio) for ly in layers]
    nm = slug(name or "mix")
    p = {"loudness_lufs": loudness_lufs, "true_peak_db": true_peak_db, "fade_in_s": fade_in_s,
         "fade_out_s": fade_out_s, "loop_crossfade_s": loop_crossfade_s, "channels": channels,
         "format": format, "bit_depth": bit_depth}

    def run(dst: Path) -> None:
        tmp = dst.with_suffix(".mix.wav")
        try:
            dsp.mix([{**ly.model_dump(), "path": pth} for ly, pth in zip(layers, paths)], tmp)
            dsp.process(tmp, dst, p)
        finally:
            tmp.unlink(missing_ok=True)

    return await edit_job("mix", nm, {"layers": [ly.model_dump() for ly in layers], **p}, format, run,
                          inputs=paths)


@mcp.tool()
async def concat_audio(
    audios: Annotated[list[str], Field(min_length=2, max_length=64, description="refs in playing order")],
    crossfade_s: Annotated[float, Field(ge=0, le=30, description="overlap between consecutive files (0 = "
                                                                 "splice)")] = 0.0,
    loudness_lufs: Lufs = None,
    true_peak_db: TruePeak = -1.0,
    fade_in_s: FadeIn = 0.0,
    fade_out_s: FadeOut = 0.0,
    format: Fmt = "wav",
    bit_depth: Bits = 24,
    name: Name = None,
) -> dict:
    """Join files one after another (intro + loop + outro, a playlist, a longer piece from repaint passes), with
    an optional equal-power crossfade at each joint. Stereo 48 kHz."""
    paths = [await resolve(a) for a in audios]
    nm = slug(name or "concat")
    p = {"loudness_lufs": loudness_lufs, "true_peak_db": true_peak_db, "fade_in_s": fade_in_s,
         "fade_out_s": fade_out_s, "format": format, "bit_depth": bit_depth}

    def run(dst: Path) -> None:
        tmp = dst.with_suffix(".cat.wav")
        try:
            dsp.concat(paths, crossfade_s, tmp)
            dsp.process(tmp, dst, p)
        finally:
            tmp.unlink(missing_ok=True)

    return await edit_job("concat", nm, {"audios": audios, "crossfade_s": crossfade_s, **p}, format, run,
                          inputs=paths)


@mcp.tool()
async def analyze_audio(
    audio: Ref,
    spectrogram: Annotated[bool, Field(description="also return a spectrogram image")] = False,
):
    """Technical QA of a file: format, duration, integrated loudness (LUFS), loudness range, true peak, sample
    peak, RMS, crest factor, DC offset, clipping, spectral centroid / rolloff / bandwidth, energy above 8 and
    12 kHz (dullness check), sub-30 Hz rumble, leading/trailing silence, loop seam jump, stereo correlation."""
    p = await resolve(audio)
    png = p.parent / f".spec_{uuid.uuid4().hex[:8]}.png" if spectrogram else None
    READING[p] = READING.get(p, 0) + 1
    try:
        res = await asyncio.to_thread(dsp.analyze, p, png)
        out = [TextContent(type="text", text=json.dumps(res, indent=1))]
        if png:
            out.append(ImageContent(type="image", data=base64.b64encode(png.read_bytes()).decode(),
                                    mimeType="image/png"))
        return out
    finally:
        reading_done(p)
        if png:
            png.unlink(missing_ok=True)


# ----------------------------------------------------------------------------- speech
SpeechLang = Annotated[str, Field(description="language code (es, en, fr, de, it, pt, ja, zh... 31 supported, see "
                                              "get_options) - always set it")]


def speech_post(fmt, lufs, tp, ch, rate, bits) -> dict:
    # dialogue chain: gentle compression + full gain to the target + true-peak limiter (TTS output has stray
    # onset pops ~16 dB over the voice that would otherwise hold the whole line 5-8 dB under the target)
    return {"format": fmt, "loudness_lufs": lufs, "true_peak_db": tp, "trim_silence": True, "fade_in_s": 0.005,
            "fade_out_s": 0.03, "channels": ch, "sample_rate": rate, "bit_depth": bits, "limiter": True,
            "compressor": {"threshold_db": -24, "ratio": 3, "attack_ms": 5, "release_ms": 80}}


# built-in voices (build_voices.py): synthetic VoiceGenerator voices, the best-scoring one per language and gender
VOICES_DIR = Path(os.environ.get("AUDIO_MCP_VOICES", HERE / "voices")).expanduser()
if VOICES_DIR != HERE / "voices" and not (VOICES_DIR / "voices.json").exists():  # first start: seed the library
    shutil.copytree(HERE / "voices", VOICES_DIR, dirs_exist_ok=True)
VOICES_FILE = VOICES_DIR / "voices.json"
VOICES: dict[str, dict] = json.loads(VOICES_FILE.read_text()) if VOICES_FILE.exists() else {}


def voice_ref(voice: str | None, language: str, gender: str, engine: str = "moss") -> str | None:
    """A built-in voice name (es_female...), a ref/URL as given, or, when none is given, the built-in voice for
    the language and gender (falling back to English, then to the model's own default voice). Chatterbox gets the
    voice speaking the target language (voices/<name>_ref.wav) when there is one: it carries the reference's
    accent over."""
    def path(name: str) -> str:
        v = VOICES[name]
        f = v.get("chatterboxRef") if engine == "chatterbox" and v.get("chatterboxRef") else v["file"]
        return str(VOICES_DIR / f)

    if voice and voice in VOICES:
        return path(voice)
    if voice:
        return voice
    for name in (f"{language}_{gender}", f"en_{gender}"):
        if name in VOICES:
            return path(name)
    return None


class SpeechLine(BaseModel):
    text: str = Field(min_length=1, max_length=5000, description="what is said; [pause 0.8s] inserts a pause")
    name: str | None = Field(None, description="file base name, e.g. 'captain_greeting'")
    language: str = Field("es", description="language code")
    gender: Literal["female", "male"] = Field("female", description="built-in voice used when `voice` is empty")
    voice: str | None = Field(None, description="built-in voice name (es_female, en_male... see get_options), or a "
                                                "ref / URL of a recording to clone; empty = built-in voice for the "
                                                "language and gender")
    duration_s: float | None = Field(None, ge=0.5, le=300, description="target length (null = natural)")
    exaggeration: float | None = Field(None, ge=0, le=2, description="chatterbox, this line only (null = the "
                                                                     "call's value, else the voice's saved one)")
    cfg_weight: float | None = Field(None, ge=0, le=1, description="chatterbox, this line only")


def delivery(ln: "SpeechLine", key: str, call: float | None) -> float:
    """Line value, else the call's, else the saved voice's (save_voice), else 0.5."""
    v = getattr(ln, key)
    if v is None:
        v = call
    if v is None:
        v = (VOICES.get(ln.voice or "") or {}).get(key)
    return 0.5 if v is None else v


async def speech_job(lines: list[SpeechLine], variants, seed, audio_temperature, audio_top_p, audio_top_k,
                     audio_repetition_penalty, post: dict, wait_seconds, gate: str = "off", engine: str = "chatterbox",
                     exaggeration: float | None = None, cfg_weight: float | None = None) -> dict:
    refs = []
    for ln in lines:
        v = voice_ref(ln.voice, ln.language, ln.gender, engine)
        refs.append(Path(v) if v and Path(v).is_file() and VOICES_DIR in Path(v).parents else await resolve(v))
    s = seed if seed is not None and seed >= 0 else random.randrange(2**31)
    body = {"items": [{"text": ln.text, "language": ln.language, "reference": str(r) if r else None,
                       "tokens": round(ln.duration_s * 12.5) if ln.duration_s else None}
                      for ln, r in zip(lines, refs)],
            "variants": variants, "seed": s, "audio_temperature": audio_temperature, "audio_top_p": audio_top_p,
            "audio_top_k": audio_top_k, "audio_repetition_penalty": audio_repetition_penalty}
    if engine == "chatterbox":  # its own sampling knobs; no duration control
        body = {"items": [{**{k: it[k] for k in ("text", "language", "reference")},
                           "exaggeration": delivery(ln, "exaggeration", exaggeration),
                           "cfg_weight": delivery(ln, "cfg_weight", cfg_weight)}
                          for it, ln in zip(body["items"], lines)],
                "variants": variants, "seed": s}
    names, outputs = set(), []
    for i, ln in enumerate(lines):
        n = slug(ln.name or ln.text)
        n = n if n not in names else f"{n}_{i + 1}"
        names.add(n)
        outputs.append({"name": n, "post": post})
    job_id = start("chatterbox" if engine == "chatterbox" else "moss-tts", body, outputs,
                   {**body, "engine": engine, "lines": [ln.model_dump() for ln in lines]},
                   inputs=refs, endpoint="/speak", gate=gate)
    return await wait_for(job_id, wait_seconds)


@mcp.tool()
async def generate_speech(
    text: Annotated[str, Field(min_length=1, max_length=5000, description="what is said, with punctuation (it "
                               "drives prosody); '[pause 1.2s]' inserts an exact pause")],
    language: SpeechLang = "es",
    gender: Annotated[Literal["female", "male"], Field(description="built-in voice used when `voice` is "
                                                                   "empty")] = "female",
    voice: Annotated[str | None, Field(description="optional: a library voice name (built-in es_female, en_male... "
                                                   "or one saved with save_voice, e.g. a character; see get_options), "
                                                   "or a recording to clone (3-15 s: design_voice result, "
                                                   "upload_audio ref or URL). Empty = the built-in voice for the "
                                                   "language and gender, always the same one")] = None,
    duration_s: Annotated[float | None, Field(ge=0.5, le=300, description="target length (null = natural "
                                                                           "pace)")] = None,
    variants: Annotated[int, Field(ge=1, le=8, description="takes (each its own seed); pick the best with "
                                                           "assess_quality")] = 1,
    seed: Annotated[int | None, Field(description="seed of the first take (null = random)")] = None,
    audio_temperature: Annotated[float | None, Field(ge=0.1, le=3, description="prosody variety (card 1.7; "
                                                                               "lower = steadier)")] = None,
    audio_top_p: Annotated[float | None, Field(gt=0, le=1, description="card 0.8")] = None,
    audio_top_k: Annotated[int | None, Field(ge=1, le=1024, description="card 25")] = None,
    audio_repetition_penalty: Annotated[float | None, Field(ge=0.5, le=2, description="card 1.0")] = None,
    format: Fmt = "wav",
    bit_depth: Bits = 24,
    loudness_lufs: Lufs = -16.0,
    true_peak_db: TruePeak = -1.0,
    channels: Annotated[Literal[1, 2] | None, Field(description="1 = mono (dialogue), null = model output (48 kHz "
                                                                "stereo)")] = 1,
    sample_rate: Rate = 48000,
    name: Name = None,
    engine: Annotated[Literal["chatterbox", "moss"], Field(description="chatterbox (default: best-rated open model "
                      "for natural speech, MIT, 23 languages, 24 kHz) or moss (MOSS-TTS v1.5, 48 kHz, 31 languages, "
                      "pauses and duration control)")] = "chatterbox",
    exaggeration: Annotated[float | None, Field(ge=0, le=2, description="chatterbox: emotion intensity (0.5 "
                            "neutral, 0.7+ expressive). null = the voice's saved value (save_voice), else 0.5")] = None,
    cfg_weight: Annotated[float | None, Field(ge=0, le=1, description="chatterbox: pacing / adherence (lower = "
                          "slower, more deliberate). null = the voice's saved value, else 0.5")] = None,
    quality_gate: Gate = "borderline",
    wait_seconds: Wait = 60,
) -> dict:
    """Text to speech: give the text and the language, a built-in voice is used (always the same one per language
    and gender). Engine chatterbox (default, most natural) or moss (exact pauses, target length). Returns the job;
    files come back best first with their quality verdict - use files[0].
    Retry only for a real problem in files[0]: 'character error rate' high (wrong / skipped words: rephrase,
    spell out numbers) or 'DNSMOS' low (distorted). Never regenerate because of 'audible AI artifacts': every
    open TTS scores ~99 % there and another take will score the same."""
    post = speech_post(format, loudness_lufs, true_peak_db, channels, sample_rate, bit_depth)
    line = SpeechLine(text=text, name=name, language=language, gender=gender, voice=voice, duration_s=duration_s)
    return await speech_job([line], variants, seed, audio_temperature, audio_top_p, audio_top_k,
                            audio_repetition_penalty, post, wait_seconds, quality_gate, engine, exaggeration,
                            cfg_weight)


@mcp.tool()
async def generate_speech_batch(
    lines: Annotated[list[SpeechLine], Field(min_length=1, max_length=64, description="dialogue lines, each with "
                                             "its own text, language, voice and name")],
    variants: Annotated[int, Field(ge=1, le=8)] = 1,
    seed: Annotated[int | None, Field()] = None,
    audio_temperature: Annotated[float | None, Field(ge=0.1, le=3)] = None,
    audio_top_p: Annotated[float | None, Field(gt=0, le=1)] = None,
    audio_top_k: Annotated[int | None, Field(ge=1, le=1024)] = None,
    audio_repetition_penalty: Annotated[float | None, Field(ge=0.5, le=2)] = None,
    format: Fmt = "ogg",
    bit_depth: Bits = 16,
    loudness_lufs: Lufs = -16.0,
    true_peak_db: TruePeak = -1.0,
    channels: Annotated[Literal[1, 2] | None, Field()] = 1,
    sample_rate: Rate = 48000,
    engine: Annotated[Literal["chatterbox", "moss"], Field(description="chatterbox (default: best-rated open model "
                      "for natural speech, MIT, 23 languages, 24 kHz) or moss (MOSS-TTS v1.5, 48 kHz, 31 languages, "
                      "pauses and duration control)")] = "chatterbox",
    exaggeration: Annotated[float | None, Field(ge=0, le=2, description="chatterbox: emotion intensity (0.5 "
                            "neutral, 0.7+ expressive). null = the voice's saved value (save_voice), else 0.5")] = None,
    cfg_weight: Annotated[float | None, Field(ge=0, le=1, description="chatterbox: pacing / adherence (lower = "
                          "slower, more deliberate). null = the voice's saved value, else 0.5")] = None,
    quality_gate: Gate = "borderline",
    wait_seconds: Wait = 120,
) -> dict:
    """Many speech lines in one job (dialogue, a script): per line text, language, gender or voice, file name.
    Same engines, voices and rules as generate_speech (retry a line only for wrong words or distortion, never for
    'AI artifacts'). For a long text, one line per sentence or short paragraph, then concat_audio."""
    post = speech_post(format, loudness_lufs, true_peak_db, channels, sample_rate, bit_depth)
    return await speech_job(lines, variants, seed, audio_temperature, audio_top_p, audio_top_k,
                            audio_repetition_penalty, post, wait_seconds, quality_gate, engine, exaggeration,
                            cfg_weight)


# design_voice sample per language: the reference's language and accent carry over into every cloned line, so the
# sample must be in the language the character speaks (es = Castilian: vosotros forms)
VOICE_SAMPLES = {
    "es": "Escuchadme bien, porque solo lo diré una vez. El mar da, y el mar quita, y esta noche tiene hambre.",
    "en": "Listen well, for I will say this only once. The sea gives, and the sea takes away, and tonight it is "
          "hungry.",
    "fr": "Écoutez-moi bien, car je ne le dirai qu'une fois. La mer donne, la mer reprend, et ce soir elle a faim.",
    "de": "Hört gut zu, denn ich sage es nur einmal. Das Meer gibt, und das Meer nimmt, und heute Nacht hat es "
          "Hunger.",
    "it": "Ascoltatemi bene, perché lo dirò una volta sola. Il mare dà, il mare toglie, e stanotte ha fame.",
    "pt": "Ouçam bem, porque só vou dizer isto uma vez. O mar dá, e o mar tira, e esta noite tem fome.",
}


@mcp.tool()
async def design_voice(
    description: Annotated[str, Field(description="the voice IN ENGLISH (translate the user's words): gender, "
                                      "age, timbre, emotion, pace, accent, e.g. 'old weathered pirate captain, "
                                      "deep gravelly male voice, slow and menacing, slight rasp, Castilian Spanish "
                                      "accent from Spain'. Only the voice: the words it will say go to "
                                      "generate_speech later")],
    language: Annotated[str, Field(description="language the character will speak (es = Spanish from Spain): "
                                               "the sample is spoken in it, so its accent carries over")] = "es",
    sample_text: Annotated[str | None, Field(description="optional own sample, in `language`, 8-15 s of speech, "
                                             "in the character's register (e.g. vosotros forms for Spain). Empty "
                                             "= a built-in sample for the language")] = None,
    variants: Annotated[int, Field(ge=1, le=8, description="candidate voices to choose from")] = 4,
    seed: Annotated[int | None, Field()] = None,
    audio_temperature: Annotated[float | None, Field(ge=0.1, le=3, description="card 1.5")] = None,
    name: Name = None,
    wait_seconds: Wait = 120,
) -> dict:
    """Step 1 of a character voice: create candidate voices from a description (MOSS-VoiceGenerator, Apache-2.0;
    synthetic, no real person, free to use in a product). Candidates come back best first (intelligibility and
    clarity measured; the accent can only be judged by ear, so let the user listen when they can). Step 2:
    save_voice(files[0].ref or the one the user picked, name) keeps it permanently. Step 3: generate_speech(text,
    language, voice=name) says any line with it (Chatterbox clones timbre AND accent from this sample).
    Results expire after the retention period: save the voice you keep."""
    if not sample_text:
        sample_text = VOICE_SAMPLES.get(language.lower(), VOICE_SAMPLES["en"])
    s = seed if seed is not None and seed >= 0 else random.randrange(2**31)
    body = {"items": [{"text": sample_text, "instruction": description}], "variants": variants, "seed": s,
            "audio_temperature": audio_temperature}
    post = {"format": "wav", "bit_depth": 24, "loudness_lufs": -18.0, "true_peak_db": -1.0, "trim_silence": True,
            "fade_in_s": 0.005, "fade_out_s": 0.03, "channels": 1, "sample_rate": 48000}
    job_id = start("moss-tts", body, [{"name": slug(name or f"voice_{description}"), "post": post}],
                   {"description": description, "language": language, **body}, endpoint="/design", gate="borderline")
    return await wait_for(job_id, wait_seconds)


VOICE_NAME_RX = re.compile(r"[a-z][a-z0-9_]{1,39}")


def save_voices() -> None:
    tmp = VOICES_FILE.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(VOICES, indent=1, ensure_ascii=False))
    tmp.replace(VOICES_FILE)


VOICE_TAG = "audioMcpVoice"  # a saved voice is one portable wav: the sample + its settings in the comment tag


def voice_meta(p: Path) -> dict:
    """Settings embedded in a voice file by save_voice ({} for a plain recording)."""
    try:
        tags = json.loads(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format_tags", "-of", "json",
                                          str(p)], capture_output=True, text=True, timeout=30).stdout)
        meta = json.loads(tags["format"]["tags"].get("comment") or tags["format"]["tags"].get("COMMENT"))
        return meta if isinstance(meta, dict) and meta.get(VOICE_TAG) else {}
    except (ValueError, KeyError, TypeError, OSError, subprocess.SubprocessError):
        return {}


def voice_public(name: str) -> dict:
    v = VOICES[name]
    return {"voice": name, "builtIn": "candidate" in v, **{k: v.get(k) for k in (
        "language", "gender", "description", "exaggeration", "cfg_weight") if v.get(k) is not None},
        "url": f"{PUBLIC_URL}/voices/{name}.wav"}


@mcp.tool()
async def save_voice(
    name: Annotated[str, Field(description="lowercase name to use as `voice` later, e.g. 'pirata_patapalo1'")],
    audio: Annotated[str | None, Field(description="the voice: a design_voice candidate ref, an upload_audio ref "
                                                   "or a URL")] = None,
    data_base64: Annotated[str | None, Field(description="or the file itself (base64), e.g. a voice .wav "
                                                         "downloaded earlier with download_voice")] = None,
    language: Annotated[str | None, Field(description="language the sample is spoken in (default: from the "
                                                      "file, else es)")] = None,
    gender: Annotated[Literal["female", "male"] | None, Field()] = None,
    description: Annotated[str | None, Field(description="what the voice is (character, timbre, accent)")] = None,
    exaggeration: Annotated[float | None, Field(ge=0, le=2, description="this voice's default delivery intensity "
                                                                        "(0.5 neutral, 0.8 pirate shouting)")] = None,
    cfg_weight: Annotated[float | None, Field(ge=0, le=1, description="this voice's default pacing (0.3-0.4 "
                                                                      "slower, deliberate)")] = None,
    overwrite: Annotated[bool, Field(description="replace a saved voice of the same name")] = False,
) -> dict:
    """Keep a voice (a 'voice style') permanently in the server's voice library. A local file (e.g. a voice .wav
    kept in the game's repo): agents with a shell skip this tool and upload + save in one step with plain HTTP, no
    base64 through the model: curl -T voices/pirata.wav "<server>/voices/pirata.wav?description=...". data_base64
    is only for clients without a shell. Then then anyone calls
    generate_speech(..., voice=name), for one character or several. The voice is stored as ONE portable .wav (the
    5-15 s sample + language, description and default delivery inside its metadata): download_voice returns it,
    and saving that file again (upload ref, URL or data_base64) restores the voice with its settings, on this server or
    another one. Source: a design_voice candidate, or a real recording of clean speech in the character's language
    (only with the speaker's permission). Results expire; library voices do not. Built-in voices cannot be
    replaced."""
    if not VOICE_NAME_RX.fullmatch(name):
        raise ValueError("name: lowercase letters, digits and _, 2-40 chars, starting with a letter")
    if (audio is None) == (data_base64 is None):
        raise ValueError("give the voice as `audio` (ref / URL) or as `data_base64`, one of them")
    old = VOICES.get(name)
    if old and ("candidate" in old or not overwrite):
        raise ValueError(f"voice {name!r} exists" + (" (built-in)" if "candidate" in old else
                                                     "; pass overwrite=true to replace it"))
    if data_base64 is not None:
        up = await upload_audio(data_base64, f"{name}.wav")
        audio = up["ref"]
    src = await resolve(audio)
    meta = voice_meta(src)  # a voice file from download_voice brings its settings
    given = {"language": language, "gender": gender, "description": description, "exaggeration": exaggeration,
             "cfg_weight": cfg_weight}
    info = {k: v for k, v in {**{k: meta.get(k) for k in given}, **{k: v for k, v in given.items() if v is not None}
                              }.items() if v is not None}
    info.setdefault("language", "es")
    dst = VOICES_DIR / f"{name}.wav"
    tmp = dst.with_suffix(".tmp.wav")
    await asyncio.to_thread(dsp.process, src, tmp, {"format": "wav", "bit_depth": 24, "channels": 1,
                                                    "sample_rate": 48000, "trim_silence": True})
    dur = sb.probe_duration(tmp)
    if not 3 <= dur <= 30:
        tmp.unlink()
        raise ValueError(f"the sample is {dur:.1f} s; a cloning reference needs 3-30 s (best 8-15 s)")
    tag = json.dumps({VOICE_TAG: 1, "name": name, **info}, ensure_ascii=False)
    await asyncio.to_thread(subprocess.run, ["ffmpeg", "-v", "error", "-y", "-i", str(tmp), "-c", "copy",
                                             "-metadata", f"comment={tag}", str(dst)], check=True, timeout=60)
    tmp.unlink()
    VOICES[name] = {"file": dst.name, "chatterboxRef": dst.name, **info, "source": audio, "custom": True,
                    "saved": time.strftime("%Y-%m-%d %H:%M")}
    save_voices()
    return {**voice_public(name), "durationS": round(dur, 1),
            "use": f"generate_speech(text=..., language='{info['language']}', voice='{name}')"}


@mcp.tool()
async def list_voices() -> dict:
    """The voice library: built-in voices (one per language and gender) and saved character voices, with their
    language, description, default delivery and a download url. Use the name as `voice` in generate_speech."""
    return {"voices": [voice_public(n) for n in sorted(VOICES, key=lambda n: ("candidate" in VOICES[n], n))]}


@mcp.tool()
async def download_voice(name: str, inline: Annotated[bool, Field(description="also return the file inline "
                         "(base64, ~1.5 MB of context): only for a client without a shell or HTTP access")] = False):
    """One library voice as a portable .wav (sample + settings in its metadata). Agents with a shell: download the
    `url` with curl into the project (curl -o voices/<name>.wav <url>), no file through the model. Restore it later
    with curl -T <file> "<server>/voices/<name>.wav" (see save_voice)."""
    if name not in VOICES:
        raise ValueError(f"unknown voice {name!r}; see list_voices")
    p = VOICES_DIR / VOICES[name]["file"]
    out = [TextContent(type="text", text=json.dumps({**voice_public(name), "bytes": p.stat().st_size,
                                                     "download": f"curl -o {name}.wav {PUBLIC_URL}/voices/{name}.wav"}))]
    if inline:
        out.append(AudioContent(type="audio", data=base64.b64encode(p.read_bytes()).decode(), mimeType="audio/wav"))
    return out


@mcp.tool()
async def delete_voice(name: str) -> dict:
    """Remove a saved voice from the library (built-in voices cannot be removed). Download it first to keep it."""
    v = VOICES.get(name)
    if not v:
        raise ValueError(f"unknown voice {name!r}")
    if "candidate" in v:
        raise ValueError(f"{name!r} is a built-in voice")
    f = VOICES_DIR / v["file"]
    if f.is_file() and not f.is_symlink() and f.parent == VOICES_DIR and f.suffix == ".wav":
        f.unlink()
    VOICES.pop(name)
    save_voices()
    return {"deleted": name}


# ----------------------------------------------------------------------------- quality
# Calibration 2026-10-26 on this server's output: Audiobox resamples to 16 kHz, so PQ is blind to the dull top end
# that makes AI audio sound canned (lowpass 7 kHz / 32 kbps MP3 barely moved it, generated music outscored real
# music). It stays as a coarse polish score with low thresholds. The top-end check below is what separates the generated
# effects the user heard as "16 kHz" (A, median 0.1 % energy above 8 kHz) from the accepted ones (B, 1.0 %):
# 38/40 pairs. (reject below, borderline below)
PQ = {"speech": (4.5, 5.5), "music": (4.5, 5.5), "sfx": (4.0, 5.0), "general": (4.0, 5.0)}
# Only for effects: real music and speech often have no top end at all (FSD50K matched sets: median energy above
# 8 kHz 0.04 % in music, 0.26 % in speech), so for them only a phone-like bandwidth is flagged (BANDWIDTH).
AIR = {"sfx": (0.3, 0.8), "general": (0.3, 0.8)}  # % energy > 8 kHz: (reject below, borderline below)
BANDWIDTH = {"sfx": (11000, 15000), "general": (11000, 15000), "music": (6000, 9000), "speech": (6000, 9000)}
KIND_OF_JOB = {"moss2": "sfx", "ace-step": "music", "moss-tts": "speech", "chatterbox": "speech"}


def artifact_percentiles(kind: str, f: dict | None) -> dict:
    """Each calibrated measure as 'more artifact than N % of real recordings' (interpolated on the stored real
    percentiles 1/5/50/95/99): comparable across takes, to keep the cleanest one."""
    out = {}
    for name, c in (FORENSIC_CAL.get(kind) or {}).items():
        v = (f or {}).get(name)
        if not c.get("use") or v is None:
            continue
        pct = float(np.interp(v, c["real"], [1, 5, 50, 95, 99]))
        out[name] = {"value": v, "worseThanPctOfReal": round(pct if c["genHigher"] else 100 - pct, 1),
                     "auc": c["auc"]}
    return out


def verdict(kind: str, a: dict, q: dict, f: dict | None = None) -> tuple[str, list[str], list[str]]:
    """accept / borderline / reject, the problems found and the checks passed, from the DSP analysis `a`, the
    model scores `q` and the forensic measures `f` (only those calibrated as separating real from generated)."""
    bad, warn, ok = [], [], []

    def grade(value, lo, hi, text):
        (bad if value < lo else warn if value < hi else ok).append(text)

    pq = q["aesthetics"]["PQ"]
    lo, hi = PQ[kind]
    grade(pq, lo, hi, f"production polish {pq}/10 (Audiobox PQ, judged at 16 kHz: < {lo} poor, >= {hi} fine)")
    air = a.get("energyAbove8kHzPct") or 0.0
    if a["sampleRate"] >= 32000 and kind in AIR:
        lo, hi = AIR[kind]
        grade(air, lo, hi, f"top end {air}% of the energy above 8 kHz (< {lo}% muffled / 'canned 16 kHz' sound, "
                           f">= {hi}% open and present)")
    bw = a.get("bandwidthHz") or 0
    if a["sampleRate"] >= 44100:
        lo, hi = BANDWIDTH[kind]
        grade(bw, lo, hi, f"bandwidth {bw} Hz (< {lo // 1000} kHz muffled/'phone', < {hi // 1000} kHz a bit dull)")
    if a.get("clippedSamples"):
        bad.append(f"{a['clippedSamples']} clipped samples")
    if (a.get("truePeakDbtp") or -99) > -0.1:
        warn.append(f"true peak {a['truePeakDbtp']} dBTP (inter-sample overs after encoding)")
    if abs(a.get("dcOffset") or 0) > 0.01:
        warn.append(f"DC offset {a['dcOffset']}")
    if kind == "sfx" and a.get("leadingSilenceS", 0) > 0.3:
        warn.append(f"{a['leadingSilenceS']} s of silence before the sound (late trigger)")
    for name, c in (FORENSIC_CAL.get(kind) or {}).items():
        v = (f or {}).get(name)
        if not c.get("use") or v is None:
            continue
        beyond = (lambda t: v > t) if c["genHigher"] else (lambda t: v < t)
        hz = f.get(f"{name}Hz")
        text = (f"{FORENSIC_TEXT.get(name, name)}: {v}{f' at {hz} Hz' if hz else ''} (real recordings: median "
                f"{c['real'][2]}, 95% within {c['real'][3] if c['genHigher'] else c['real'][1]}; "
                f"separates real/AI with AUC {c['auc']})")
        (bad if beyond(c["reject"]) else warn if beyond(c["borderline"]) else ok).append(text)
    if d := q.get("dnsmos"):
        ovrl, sig = d.get("ovrl_mos", 5), d.get("sig_mos", 5)
        grade(ovrl, 2.9, 3.3, f"speech overall {ovrl}/5 (DNSMOS OVRL: < 2.9 artificial/distorted, >= 3.3 natural)")
        grade(sig, 3.0, 3.3, f"voice signal {sig}/5 (DNSMOS SIG: low = robotic / metallic / buzzy)")
    if s := q.get("asr"):
        if s.get("cer") is not None:
            cer = s["cer"]
            grade(-cer, -0.15, -0.05, f"character error rate {round(cer * 100, 1)}% vs the expected text "
                                      f"(Whisper; > 5% = words wrong, skipped or invented)")
        if (a.get("maxBurstDb") or 0) > 14:
            warn.append(f"pop / burst {a['maxBurstDb']} dB over the voice at {a['maxBurstAtS']} s (TTS glitch?)")
        cps = s.get("charsPerSecond", 14)
        if cps > 24 or cps < 7:
            warn.append(f"speaking rate {cps} chars/s (natural ~10-20)")
    return ("reject" if bad else "borderline" if warn else "accept"), bad + warn, ok


@mcp.tool()
async def assess_quality(
    audio: Ref,
    kind: Annotated[Literal["auto", "speech", "music", "sfx", "general"], Field(
        description="auto = from the job that made it (moss2 sfx, ace-step music, moss-tts speech), else general")]
    = "auto",
    expected_text: Annotated[str | None, Field(description="speech: the text it should say (enables the word "
                                                           "accuracy check)")] = None,
    language: Annotated[str | None, Field(description="speech language code for the transcription (null = "
                                                      "detect)")] = None,
) -> dict:
    """Does it sound professional or 'canned' (AI-sounding, low fidelity)? Scores any sfx, music or speech with
    Meta Audiobox Aesthetics (production quality / complexity / enjoyment / usefulness, 1-10), plus for speech
    Microsoft DNSMOS (naturalness, distortion) and a Whisper transcription (detected language, error rate vs
    expected_text), plus the DSP checks of analyze_audio (bandwidth, dullness, clipping...) and, for sfx and music,
    forensic AI-artifact measures calibrated against real recordings (codec frame buzz, phasey stereo): `aiArtifacts`
    says how each compares with real audio, the lower the better - use it to rank takes. Returns a verdict
    (accept / borderline / reject) with the problems and the checks passed. Use it to pick the best take and to
    reject bad ones. The first call after idle loads the models (~1 min).
    Reliability by kind: sfx and music AI-artifact detectors decide (AUC 0.90 / 0.94 on held-out matched pairs);
    for speech the AI-artifact score is informational (every open TTS scores ~99 %) and the decision comes from
    the word accuracy (Whisper) and DNSMOS. Treat 'borderline' as usable; regenerate only for concrete problems."""
    p = await resolve(audio)
    m = REF_RX.fullmatch(audio.strip())
    if kind == "auto":
        made_by = (JOBS.get(m[1]) or {}).get("kind", "") if m else ""
        kind = KIND_OF_JOB.get(made_by, "speech" if expected_text else "general")
    return await assess_path(p, kind, expected_text, language)


async def assess_path(p: Path, kind: str, expected_text: str | None = None, language: str | None = None) -> dict:
    """assess_quality on a local file (also the generation quality gate)."""
    READING[p] = READING.get(p, 0) + 1
    try:
        a = await asyncio.to_thread(dsp.analyze, p)
        fm = await asyncio.to_thread(lambda: forensics.measure(*dsp.load(p))) if FORENSIC_CAL.get(kind) else None
        det = await asyncio.to_thread(lambda: detector_scores(kind, *dsp.load(p))) if DETECTORS else {}
        async with LOCKS["quality"]:
            q = await call_worker("quality", "/assess", {"path": str(p), "speech": kind == "speech",
                                                         "expected_text": expected_text, "language": language})
    finally:
        reading_done(p)
    v, problems, passed = verdict(kind, a, q, fm)
    aud = det.get("audible")
    if aud and aud["detectorAuc"] >= MIN_GATE_AUC:  # learned on content-matched pairs, only audible features
        pct = aud["worseThanPctOfReal"]
        text = (f"audible AI artifacts: sounds more artificial than {pct}% of real recordings of the same kind of "
                f"sound (learned detector, AUC {aud['detectorAuc']})")
        if pct >= 99 and DETECTOR_MAX.get(kind, "reject") == "reject":
            problems.append(text)
            v = "reject"
        elif pct >= 95:
            problems.append(text)
            v = "borderline" if v == "accept" else v
        else:
            passed.append(text)
    keep = ("durationS", "sampleRate", "channels", "integratedLufs", "truePeakDbtp", "bandwidthHz",
            "energyAbove8kHzPct", "energyAbove12kHzPct", "spectralCentroidHz", "clippedSamples", "crestFactorDb")
    return {"verdict": v, "kind": kind, "problems": problems, "passed": passed, "aesthetics": q["aesthetics"],
            **({"dnsmos": q["dnsmos"]} if "dnsmos" in q else {}), **({"asr": q["asr"]} if "asr" in q else {}),
            # informational only: English-centric, did not separate real from TTS voices in calibration
            **({"utmosNaturalness": q["utmos"]} if "utmos" in q else {}),
            **({"aiArtifacts": artifact_percentiles(kind, fm)} if fm else {}),
            **({"audibleArtifacts": det["audible"]} if det.get("audible") else {}),
            **({"aiLikeness": det["all"]} if det.get("all") else {}),
            "signal": {k: a.get(k) for k in keep}}


@mcp.tool()
async def get_job(job_id: str, wait_seconds: Wait = 60) -> dict:
    """Status of a job (queued / running / retrying / done / failed / cancelled), waiting up to wait_seconds for it to end.
    Done jobs list files best first with ref, url, durationS, lufs and their quality verdict; queued jobs show
    queuePosition. A failed job already went through 3 attempts: read `error` before retrying."""
    if job_id not in JOBS:
        raise ValueError(f"unknown job {job_id}")
    return await wait_for(job_id, wait_seconds)


@mcp.tool()
async def cancel_job(
    job_ids: Annotated[list[str] | None, Field(description="jobs to cancel")] = None,
    all_queued: Annotated[bool, Field(description="also every job still waiting in a queue (not yet "
                                                  "rendering)")] = False,
    kind: Annotated[Literal["moss2", "ace-step", "moss-tts", "chatterbox"] | None,
                    Field(description="with all_queued: only that model's queue")] = None,
) -> dict:
    """Cancel queued or running generation jobs. A queued job is dropped; a running one is stopped by restarting
    its model worker (the next job in that queue starts on a fresh worker). A cancelled job ends with status
    'cancelled' (takes of earlier quality-gate rounds, if any, are kept in files). Finished jobs are untouched:
    use delete_files to remove their audio."""
    if not (job_ids or all_queued):
        raise ValueError("say what to cancel: job_ids or all_queued")
    ids = list(job_ids or [])
    for jid in ids:
        if jid not in JOBS:
            raise ValueError(f"unknown job {jid}")
    if all_queued:
        ids += [j["id"] for j in JOBS.values() if j["status"] == "queued" and (not kind or j["kind"] == kind)]
    cancelled, skipped = [], []
    for jid in dict.fromkeys(ids):
        job = JOBS[jid]
        if job["status"] not in ACTIVE:
            skipped.append({"job_id": jid, "status": job["status"]})
            continue
        job["cancelRequested"] = True
        t = TASKS.get(jid)
        if t:
            t.cancel()
        else:  # no task (should not happen): end it here so it is not resumed
            job.update(status="cancelled", error="cancelled by the user", finished=time.time())
            save(job)
        cancelled.append(jid)
    await asyncio.gather(*(TASKS[j] for j in cancelled if j in TASKS), return_exceptions=True)
    return {"cancelled": [{"job_id": j, "name": JOBS[j]["name"], "status": JOBS[j]["status"]} for j in cancelled],
            "skipped": skipped}


@mcp.tool()
async def list_jobs(limit: Annotated[int, Field(ge=1, le=200)] = 20,
                    kind: Literal["all", "moss2", "ace-step", "moss-tts", "chatterbox", "edit", "mix", "concat", "upload"] = "all") -> list[dict]:
    """Most recent jobs first: id, kind, status, name, main prompt and file refs."""
    jobs = sorted((j for j in JOBS.values() if kind == "all" or j["kind"] == kind),
                  key=lambda j: j["created"], reverse=True)[:limit]
    return [{"id": j["id"], "kind": j["kind"], "status": j["status"], "name": j["name"],
             "prompt": j["params"].get("prompt") or j["params"].get("caption") or j["params"].get("source"),
             "created": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(j["created"])),
             "refs": [f["ref"] for f in j.get("files", []) if "ref" in f], "error": j.get("error")} for j in jobs]


@mcp.tool()
async def download_audio(audio: Ref):
    """Return one file inline (base64 audio) plus its info. Costs a lot of context tokens: only for a file you must
    listen to or forward yourself; otherwise hand over the `url` (plain HTTPS download). Over 12 MB: url only."""
    p = await resolve(audio)
    info = {"file": p.name, "bytes": p.stat().st_size}
    m = re.fullmatch(r"(?:.*/files/)?([0-9a-f]{32})/([\w.\-]+)", audio.strip())
    if m:
        info["url"] = f"{PUBLIC_URL}/files/{m[1]}/{m[2]}"
    out = [TextContent(type="text", text=json.dumps(info))]
    if p.stat().st_size <= INLINE_MAX:
        mime = dsp.MIME.get(p.suffix[1:].lower(), "application/octet-stream")
        out.append(AudioContent(type="audio", data=base64.b64encode(p.read_bytes()).decode(), mimeType=mime))
    return out


@mcp.tool()
async def upload_audio(data_base64: str, filename: str = "input.wav") -> dict:
    """Upload an audio file (base64) to use as input (src_audio, reference_audio, process/mix/concat/analyze).
    Returns its ref."""
    job = new_job("upload", slug(Path(filename).stem), {"filename": filename}, status="done")
    dst = OUT / job["id"] / f"{slug(Path(filename).stem)}{Path(filename).suffix.lower()[:6] or '.wav'}"
    dst.write_bytes(base64.b64decode(data_base64))
    job["files"] = [{"item": 1, "variant": 1, "file": dst.name, "ref": f"{job['id']}/{dst.name}",
                     "url": f"{PUBLIC_URL}/files/{job['id']}/{dst.name}", "bytes": dst.stat().st_size,
                     "path": str(dst)}]
    save(job)
    return {"ref": job["files"][0]["ref"], "url": job["files"][0]["url"]}


@mcp.tool()
async def disk_usage(top: Annotated[int, Field(ge=1, le=100, description="how many largest / oldest jobs to "
                                                                       "list")] = 10) -> dict:
    """Disk used by generated audio (per kind, downloaded inputs), free space on the disk, the largest and the
    oldest jobs. Results are also deleted automatically after the retention period."""
    def size(d: Path) -> int:
        return sum(f.stat().st_size for f in d.iterdir() if f.is_file() and not f.is_symlink()) if d.is_dir() else 0

    rows = [{"id": j["id"], "kind": j["kind"], "name": j["name"], "status": j["status"], "files": len(j["files"]),
             "bytes": size(OUT / j["id"]), "created": time.strftime("%Y-%m-%d %H:%M", time.localtime(j["created"]))}
            for j in JOBS.values()]
    by_kind: dict[str, dict] = {}
    for r in rows:
        k = by_kind.setdefault(r["kind"], {"jobs": 0, "files": 0, "bytes": 0})
        k["jobs"], k["files"], k["bytes"] = k["jobs"] + 1, k["files"] + r["files"], k["bytes"] + r["bytes"]
    du = shutil.disk_usage(OUT)
    inputs = size(OUT / "_inputs")
    total = sum(r["bytes"] for r in rows) + inputs
    return {"folder": str(OUT), "totalBytes": total, "totalMB": round(total / 2**20, 1), "byKind": by_kind,
            "inputsBytes": inputs, "diskFreeGB": round(du.free / 2**30, 1), "diskTotalGB": round(du.total / 2**30, 1),
            "retentionDays": KEEP_DAYS,
            "largest": sorted(rows, key=lambda r: -r["bytes"])[:top],
            "oldest": [r for r in sorted(rows, key=lambda r: r["created"])][:top]}


@mcp.tool()
async def delete_files(
    refs: Annotated[list[str] | None, Field(description="files to delete: '<job_id>/<file>' refs or /files/ URLs")]
    = None,
    job_ids: Annotated[list[str] | None, Field(description="whole jobs to delete (all their audio)")] = None,
    older_than_days: Annotated[float | None, Field(gt=0, description="every job created before this many days "
                                                                     "ago (and downloaded inputs that old)")] = None,
    kind: Annotated[Literal["moss2", "ace-step", "moss-tts", "chatterbox", "edit", "mix", "concat", "upload"] | None,
                    Field(description="with older_than_days: only jobs of this kind")] = None,
    failed_jobs: Annotated[bool, Field(description="also every failed or cancelled job")] = False,
    dry_run: Annotated[bool, Field(description="true = only list what would be deleted and the space it frees; "
                                               "call again with false to delete")] = True,
) -> dict:
    """Free disk space by deleting generated audio. Safe by construction: only audio files (and the job's own
    job.json) inside the server's output folder, never symlinks or anything outside it, never files of a job that
    is queued/running, files an active job reads, or files a process has open (downloads in progress). Defaults
    to a dry run."""
    if not (refs or job_ids or older_than_days or failed_jobs):
        raise ValueError("say what to delete: refs, job_ids, older_than_days or failed_jobs")
    files: dict[Path, str] = {}  # path -> ref
    whole: set[str] = set()
    for ref in refs or []:
        m = REF_RX.fullmatch(ref.strip())
        if not m:
            raise ValueError(f"not a result ref: {ref}")
        files[OUT / m[1] / m[2]] = f"{m[1]}/{m[2]}"
    now = time.time()
    for j in JOBS.values():
        if (j["id"] in (job_ids or [])
                or (older_than_days and j["created"] < now - older_than_days * 86400 and (not kind or j["kind"] == kind))
                or (failed_jobs and j["status"] in ("failed", "cancelled"))):
            whole.add(j["id"])
    for jid in job_ids or []:
        if not re.fullmatch(r"[0-9a-f]{32}", jid) or jid not in JOBS:
            raise ValueError(f"unknown job {jid}")
    for jid in whole:
        d = OUT / jid
        for f in d.iterdir() if d.is_dir() else []:
            if f.suffix.lower() in AUDIO_EXT:
                files[f] = f"{jid}/{f.name}"
    if older_than_days and not kind:
        for f in (OUT / "_inputs").glob("*"):
            if f.stat().st_mtime < now - older_than_days * 86400:
                files[f] = f"_inputs/{f.name}"

    busy, opened = busy_paths(), open_paths()
    ok, skipped = [], []
    for p, ref in sorted(files.items(), key=lambda kv: kv[1]):
        why = fence(p, busy, opened)
        (skipped.append({"ref": ref, "reason": why}) if why else ok.append((p, ref)))
    freed = sum(p.stat().st_size for p, _ in ok)
    removed_jobs = []
    if not dry_run:
        for p, _ in ok:
            delete_audio(p)
        gone = {p for p, _ in ok}
        for jid in {r.split("/")[0] for _, r in ok} | whole:
            job = JOBS.get(jid)
            if not job or job["status"] in ACTIVE:
                continue
            job["files"] = [f for f in job["files"] if Path(f.get("path", "")) not in gone and
                            (OUT / jid / f["file"]).exists()]
            if not job["files"] and drop_job_dir(OUT / jid):
                JOBS.pop(jid, None)
                removed_jobs.append(jid)
            elif jid in JOBS:
                save(job)
    return {"dryRun": dry_run, "deleted" if not dry_run else "wouldDelete": [r for _, r in ok],
            "freedBytes": freed, "freedMB": round(freed / 2**20, 2), "skipped": skipped,
            **({"jobsRemoved": removed_jobs} if not dry_run else {})}


@mcp.tool()
async def get_options() -> dict:
    """Models on the server, worker state (loaded or not), LoRAs, ACE-Step languages / tasks, formats, limits."""
    async with httpx.AsyncClient(timeout=5) as c:
        workers = {}
        for k, u in WORKERS.items():
            try:
                workers[k] = (await c.get(f"{u}/health")).json()
            except httpx.HTTPError as ex:
                workers[k] = {"ok": False, "error": str(ex)}
    return {
        "workers": workers,
        "loras": {k: {kk: vv for kk, vv in v.items() if kk != "path"} for k, v in LORAS.items()},
        "voices": {k: {kk: vv for kk, vv in v.items() if kk != "file"} for k, v in VOICES.items()},
        "formats": dsp.FORMATS,
        "limits": {"sfxSeconds": [0.5, 30], "musicSeconds": [10, 600], "sfxVariants": 16, "musicVariants": 8,
                   "batchItems": 64},
        "notes": "Models load on first use and unload after 30 min idle. One job per model at a time; others queue. "
                 "extract/lego/complete need an ACE-Step base model, not downloaded here.",
    }


@mcp.tool()
async def get_prompting_guide() -> str:
    """The guide for good results with every model (sound effects, music, speech): prompt wording, words to avoid,
    workflow, rules to avoid retry loops, loudness targets and delivery formats. Read it once per session."""
    return GUIDE


@mcp.resource("guide://audio", mime_type="text/markdown")
def guide_resource() -> str:
    """Prompting and production guide."""
    return GUIDE


# ----------------------------------------------------------------------------- plain HTTP
@mcp.custom_route("/files/{job_id}/{name}", methods=["GET", "HEAD"])
async def files(request: Request) -> Response:
    job_id, name = request.path_params["job_id"], request.path_params["name"]
    if not re.fullmatch(r"[0-9a-f]{32}", job_id) or not re.fullmatch(r"[\w.\-]+", name) or name == "job.json":
        return Response(status_code=404)
    p = OUT / job_id / name
    if not p.is_file():
        return Response(status_code=404)
    return FileResponse(p, filename=name)


# Plain HTTP, one route per kind of thing, the method says the direction (agents with a shell move files with
# curl, never as base64 through the model):
#   GET  /files/<job>/<file>    a result          POST /files?filename=x.wav   upload an input -> {ref, url}
#   GET  /voices                the voice library GET  /voices/<name>.wav      a voice (portable wav)
#   PUT  /voices/<name>.wav     upload AND save a voice (save_voice's settings as query parameters)
# Deleting stays in the MCP tools (delete_files, delete_voice).
async def read_upload(request: Request) -> bytes:
    data = await request.body()
    if not data or len(data) > 64 * 2**20:
        raise ValueError("empty body or over 64 MB")
    return data


@mcp.custom_route("/files", methods=["POST"])
async def upload_http(request: Request) -> Response:
    """curl --data-binary @capitan.wav "https://<host>/files?filename=capitan.wav" -> {"ref", "url"}"""
    filename = request.query_params.get("filename", "input.wav")
    if Path(filename).suffix.lower() not in AUDIO_EXT:
        return JSONResponse({"error": f"not an audio file name: {filename}"}, status_code=400)
    try:
        data = await read_upload(request)
    except ValueError as ex:
        return JSONResponse({"error": str(ex)}, status_code=400)
    return JSONResponse(await upload_audio(base64.b64encode(data).decode(), filename))


@mcp.custom_route("/voices", methods=["GET"])
async def voices_http(request: Request) -> Response:
    return JSONResponse(await list_voices())


@mcp.custom_route("/voices/{name}", methods=["PUT"])
async def voice_put(request: Request) -> Response:
    """curl -T pirata.wav "https://<host>/voices/pirata_patapalo1.wav?description=...&exaggeration=0.8"
    Settings not given come from the file's own metadata (a voice downloaded earlier)."""
    q = request.query_params
    try:
        data = await read_upload(request)
        num = {k: float(q[k]) for k in ("exaggeration", "cfg_weight") if q.get(k)}
        res = await save_voice(name=request.path_params["name"].removesuffix(".wav"),
                               data_base64=base64.b64encode(data).decode(), language=q.get("language"),
                               gender=q.get("gender") or None, description=q.get("description"),
                               overwrite=q.get("overwrite", "").lower() in ("1", "true", "yes"), **num)
    except ValueError as ex:
        return JSONResponse({"error": str(ex)}, status_code=400)
    return JSONResponse(res)


@mcp.custom_route("/voices/{name}", methods=["GET", "HEAD"])
async def voice_file(request: Request) -> Response:
    """A library voice as its portable wav (download_voice's url)."""
    name = request.path_params["name"].removesuffix(".wav")
    if name not in VOICES:
        return Response(status_code=404)
    return FileResponse(VOICES_DIR / VOICES[name]["file"], filename=f"{name}.wav")


@mcp.custom_route("/health", methods=["GET"])
async def health(request: Request) -> Response:
    running = {k: sum(1 for j in JOBS.values() if j["kind"] == k and j["status"] in ("running", "retrying"))
               for k in KINDS}
    queued = {k: sum(1 for j in JOBS.values() if j["kind"] == k and j["status"] == "queued") for k in KINDS}
    workers = {}
    async with httpx.AsyncClient(timeout=3) as c:
        for k, u in WORKERS.items():
            try:
                h = (await c.get(f"{u}/health")).json()
                workers[k] = {"up": True, "loaded": h["loaded"],
                              **({"dit": h["dit"], "lm": h["lm"], "lora": h.get("lora")} if "dit" in h else {})}
            except (httpx.HTTPError, ValueError, KeyError):
                workers[k] = {"up": False}
    return JSONResponse({"ok": all(w["up"] for w in workers.values()), "workers": workers,
                         "running": running, "queued": queued})


async def test_render(job: dict) -> Response:
    if job["status"] in ACTIVE:  # still not done after the tool's 300 s wait
        return JSONResponse({"status": job["status"], "job_id": job["id"]}, status_code=202)
    if job["status"] != "done":
        return JSONResponse({"status": job["status"], "error": job["error"]}, status_code=500)
    f = JOBS[job["id"]]["files"][0]
    return FileResponse(f["path"], filename=f["file"], headers={"X-Job-Id": job["id"],
                        "X-Seed": str(f["seed"]), "X-Elapsed-S": str(job.get("elapsedS"))})


@mcp.custom_route("/test/sfx", methods=["GET"])
async def test_sfx(request: Request) -> Response:
    """Plain-HTTP smoke test: renders one short effect and returns the ogg. ?prompt= &seconds="""
    q = request.query_params
    return await test_render(await generate_sound_effect(
        prompt=q.get("prompt", "a single wooden door knock, dry, close"), duration_s=float(q.get("seconds", 3)),
        name="test_sfx", wait_seconds=300))


@mcp.custom_route("/test/music", methods=["GET"])
async def test_music(request: Request) -> Response:
    """Plain-HTTP smoke test: renders one short track and returns the mp3. ?caption= &seconds="""
    q = request.query_params
    return await test_render(await generate_music(
        caption=q.get("caption", "calm acoustic guitar, warm, instrumental"), duration_s=float(q.get("seconds", 15)),
        name="test_music", wait_seconds=300))


async def expire_loop() -> None:
    while True:
        await asyncio.sleep(EXPIRE_EVERY_S)
        try:
            n = expire()
            if n:
                print(f"retention: deleted {n} files older than {KEEP_DAYS:g} days", flush=True)
        except Exception as ex:  # noqa: BLE001  never let the cleanup take the gateway down
            print(f"retention check failed: {ex}", flush=True)


async def serve() -> None:
    resume = load_jobs()
    cleanup = asyncio.create_task(expire_loop())  # noqa: F841  kept referenced for the gateway's lifetime
    for job in resume:  # in creation order, so the queues keep their order
        print(f"resuming job {job['id']} ({job['kind']} {job['name']})", flush=True)
        spawn(job)
    config = uvicorn.Config(mcp.streamable_http_app(), host=HOST, port=PORT, proxy_headers=True,
                            forwarded_allow_ips=os.environ.get("AUDIO_MCP_TRUSTED_PROXIES", "127.0.0.1"))
    await uvicorn.Server(config).serve()


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    asyncio.run(serve())


if __name__ == "__main__":
    main()
