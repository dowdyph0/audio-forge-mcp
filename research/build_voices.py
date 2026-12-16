#!/usr/bin/env python3
"""Build the built-in voice library (voices/*.wav + voices/voices.json) through a running MCP instance.

Voices are synthetic (MOSS-VoiceGenerator, from a description: no real person's voice is cloned). For each gender,
`--candidates` voices are designed; each one reads a test sentence in every language (cloned by MOSS-TTS) and is
scored by assess_quality (verdict, audible AI artifacts, word accuracy); per language the best candidate becomes
<lang>_<gender>. generate_speech then uses it whenever no voice is given, so a text always comes out in the same,
best-measured voice.
  with the stack up (docker compose up -d):
  uv run --with "mcp[cli]<2" python research/build_voices.py --mcp http://127.0.0.1:8770/mcp --out data/out
"""
from __future__ import annotations

import argparse
import asyncio
import json
import shutil
from pathlib import Path

from mcp import ClientSession
from mcp.client.streamable_http import streamablehttp_client

HERE = Path(__file__).resolve().parent
DESCRIPTIONS = {
    "female": "Warm, clear adult female voice, natural and expressive, medium pitch, calm and confident, "
              "professional studio narration",
    "male": "Warm, clear adult male voice, natural and expressive, medium-low pitch, calm and confident, "
            "professional studio narration",
}
SENTENCES = {
    "es": "Bienvenidos. Hoy os voy a contar una historia que empezó hace mucho tiempo, en un pequeño pueblo junto al mar.",
    "en": "Welcome. Today I'm going to tell you a story that began a long time ago, in a small village by the sea.",
    "de": "Willkommen. Heute erzähle ich euch eine Geschichte, die vor langer Zeit in einem kleinen Dorf am Meer begann.",
    "fr": "Bienvenue. Aujourd'hui, je vais vous raconter une histoire qui a commencé il y a longtemps, dans un petit "
          "village au bord de la mer.",
    "it": "Benvenuti. Oggi vi racconterò una storia che è iniziata tanto tempo fa, in un piccolo villaggio sul mare.",
    "pt": "Bem-vindos. Hoje vou contar-vos uma história que começou há muito tempo, numa pequena aldeia junto ao mar.",
    "pl": "Witajcie. Dziś opowiem wam historię, która zaczęła się dawno temu, w małej wiosce nad morzem.",
    "nl": "Welkom. Vandaag vertel ik jullie een verhaal dat lang geleden begon, in een klein dorp aan zee.",
}
RANK = {"accept": 0, "borderline": 1, "reject": 2}


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mcp", default="http://127.0.0.1:8780/mcp")
    ap.add_argument("--out", type=Path, required=True, help="the test instance's AUDIO_MCP_OUT (to copy the wavs)")
    ap.add_argument("--candidates", type=int, default=4)
    ap.add_argument("--chatterbox-refs", action="store_true", help="only (re)make voices/<name>_ref.wav: each "
                    "built-in voice saying its language's test sentence, the reference Chatterbox clones (it "
                    "carries the reference's accent over, and the designed samples are in English)")
    a = ap.parse_args()
    vdir = HERE.parent / "gateway" / "voices"
    vdir.mkdir(exist_ok=True)
    async with streamablehttp_client(a.mcp, timeout=60, sse_read_timeout=1800) as (r, w, _):
        async with ClientSession(r, w) as s:
            await s.initialize()

            async def call(tool: str, args: dict) -> dict:
                res = await s.call_tool(tool, args)
                if res.isError:
                    raise RuntimeError(f"{tool}: {res.content[0].text[:300]}")
                j = json.loads(res.content[0].text)
                while j.get("status") in ("queued", "running", "retrying"):
                    j = json.loads((await s.call_tool("get_job", {"job_id": j["id"], "wait_seconds": 290}))
                                   .content[0].text)
                return j

            if a.chatterbox_refs:
                lib = json.loads((vdir / "voices.json").read_text())
                for name, v in lib.items():
                    sp = await call("generate_speech", {"text": SENTENCES[v["language"]], "language": v["language"],
                                                        "voice": name, "engine": "moss", "variants": 1, "seed": 9,
                                                        "quality_gate": "off", "wait_seconds": 0})
                    shutil.copy(a.out / sp["files"][0]["ref"], vdir / f"{name}_ref.wav")
                    v["chatterboxRef"] = f"{name}_ref.wav"
                    print(name, sp["files"][0]["durationS"], "s", flush=True)
                (vdir / "voices.json").write_text(json.dumps(lib, indent=1, ensure_ascii=False))
                return
            library = {}
            for gender, desc in DESCRIPTIONS.items():
                v = await call("design_voice", {"description": desc, "variants": a.candidates, "seed": 77,
                                                "name": f"voice_{gender}", "wait_seconds": 0})
                cands = [f["ref"] for f in v["files"]]
                scores = {}  # (cand, lang) -> (key, info)
                for c in cands:
                    for lang, text in SENTENCES.items():
                        sp = await call("generate_speech", {"text": text, "language": lang, "voice": c, "variants": 1,
                                                            "seed": 5, "quality_gate": "off", "wait_seconds": 0})
                        q = await call("assess_quality", {"audio": sp["files"][0]["ref"], "expected_text": text,
                                                          "language": lang})
                        aud = (q.get("audibleArtifacts") or {}).get("worseThanPctOfReal", 100.0)
                        cer = (q.get("asr") or {}).get("cer", 1.0)
                        key = (RANK.get(q["verdict"], 2), round(cer, 2), aud)
                        scores[(c, lang)] = (key, {"verdict": q["verdict"], "cer": cer, "audiblePct": aud,
                                                   "dnsmos": (q.get("dnsmos") or {}).get("ovrl_mos")})
                        print(gender, c.split("/")[-1], lang, key, flush=True)
                for lang in SENTENCES:
                    best = min(cands, key=lambda c: scores[(c, lang)][0])
                    name = f"{lang}_{gender}"
                    src = a.out / best
                    shutil.copy(src, vdir / f"{name}.wav")
                    library[name] = {"file": f"{name}.wav", "language": lang, "gender": gender, "description": desc,
                                     "candidate": best.split("/")[-1], **scores[(best, lang)][1]}
            (vdir / "voices.json").write_text(json.dumps(library, indent=1, ensure_ascii=False))
            print(json.dumps({k: (v["verdict"], v["cer"], v["audiblePct"]) for k, v in library.items()}, indent=1))


if __name__ == "__main__":
    asyncio.run(main())
