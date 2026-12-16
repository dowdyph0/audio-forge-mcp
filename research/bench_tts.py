#!/usr/bin/env python3
"""TTS benchmark: which open, commercially usable TTS sounds least like AI.

  prepare  (uv run --with numpy --with soundfile --with pyarrow --with huggingface_hub)
           picks MLS clips NOT used to train the speech detector (25 per language), writes the real clip, a
           reference clip of the same speaker (another sentence) and its transcript -> <dir>/list.json
  run      (with the model's own venv python) renders every entry with one model, cloning the reference
           -> <dir>/<model>/raw/<id>.wav
Models: moss (MOSS-TTS-Local v1.5, card sampling), moss_t1 (same, audio_temperature 1.0), qwen (Qwen3-TTS-12Hz-1.7B
-Base, Apache-2.0, no pl/nl), chatterbox (Chatterbox Multilingual, MIT). Scored by bench_eval.py.
"""
from __future__ import annotations

import argparse
import io
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

import soundfile as sf

HERE = Path(__file__).resolve().parent
NAMES = {"en": "English", "es": "Spanish", "de": "German", "fr": "French", "it": "Italian", "pt": "Portuguese",
         "pl": "Polish", "nl": "Dutch"}
MLS = {"en": ("parler-tts/mls_eng", "data/test-00000-of-00001.parquet")}
MLS.update({c: ("facebook/multilingual_librispeech", f"{n.lower()}/test-00000-of-00001.parquet")
            for c, n in NAMES.items() if c != "en"})
SUPPORTS = {"qwen": {"en", "es", "de", "fr", "it", "pt"}}


def prepare(d: Path, per_lang: int) -> None:
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    used = set()
    m = Path.home() / "datasets/mls_matched/manifest.jsonl"
    if m.exists():
        used = {json.loads(line)["id"] for line in m.read_text().splitlines()}
    (d / "real").mkdir(parents=True, exist_ok=True)
    (d / "ref").mkdir(exist_ok=True)
    random.seed(23)
    out = []
    for code, (repo, fn) in MLS.items():
        f = hf_hub_download(repo, fn, repo_type="dataset")
        cols = [c for c in ("id", "original_path", "begin_time", "audio", "transcript", "speaker_id", "audio_duration")
                if c in pq.read_schema(f).names]
        rows = pq.read_table(f, columns=cols).to_pylist()
        for r in rows:
            r.setdefault("id", f"en_{Path(r.get('original_path', 'x')).stem}_{int(float(r.get('begin_time', 0)) * 100)}")
        by = defaultdict(list)
        for r in rows:
            by[r["speaker_id"]].append(r)
        cand = [r for r in rows if 4 <= r["audio_duration"] <= 14 and r["id"] not in used and len(by[r["speaker_id"]]) > 1]
        random.shuffle(cand)
        for r in cand[:per_lang]:
            ref = random.choice([x for x in by[r["speaker_id"]] if x["id"] != r["id"] and 4 <= x["audio_duration"] <= 14]
                                or [x for x in by[r["speaker_id"]] if x["id"] != r["id"]])
            for x, sub in ((r, "real"), (ref, "ref")):
                a, sr = sf.read(io.BytesIO(x["audio"]["bytes"]), dtype="float32")
                sf.write(d / sub / f"{r['id']}.wav", a, sr)
            out.append({"id": r["id"], "lang": code, "speaker": r["speaker_id"], "text": r["transcript"],
                        "ref_text": ref["transcript"]})
        print(code, len([o for o in out if o["lang"] == code]), flush=True)
    (d / "list.json").write_text(json.dumps(out, ensure_ascii=False, indent=0))


def run(d: Path, model: str) -> None:
    items = json.loads((d / "list.json").read_text())
    items = [i for i in items if i["lang"] in SUPPORTS.get(model, set(NAMES))]
    raw = d / model / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    items = [i for i in items if not (raw / f"{i['id']}.wav").exists()]
    import torch

    torch.manual_seed(0)
    if model.startswith("moss"):
        sys.path.insert(0, str(HERE))
        import tts_worker as tw

        for i, it in enumerate(items):
            r = tw.Req(items=[tw.Item(text=it["text"], language=it["lang"], reference=str(d / "ref" / f"{it['id']}.wav"))],
                       seed=100 + i, out_dir=str(raw / "_tmp"), audio_temperature=1.0 if model == "moss_t1" else None)
            res = tw.render("tts", r)
            Path(res["files"][0]["path"]).rename(raw / f"{it['id']}.wav")
    elif model == "qwen":
        from qwen_tts import Qwen3TTSModel

        m = Qwen3TTSModel.from_pretrained("Qwen/Qwen3-TTS-12Hz-1.7B-Base", device_map="cuda:0", dtype=torch.bfloat16)
        for it in items:
            wavs, sr = m.generate_voice_clone(text=it["text"], language=NAMES[it["lang"]],
                                              ref_audio=str(d / "ref" / f"{it['id']}.wav"), ref_text=it["ref_text"])
            sf.write(raw / f"{it['id']}.wav", wavs[0], sr)
    elif model == "chatterbox":
        from chatterbox.mtl_tts import ChatterboxMultilingualTTS

        m = ChatterboxMultilingualTTS.from_pretrained(device="cuda")
        for it in items:
            w = m.generate(it["text"], language_id=it["lang"], audio_prompt_path=str(d / "ref" / f"{it['id']}.wav"))
            sf.write(raw / f"{it['id']}.wav", w.squeeze(0).cpu().numpy(), m.sr)
    print(f"{model}: rendered {len(items)}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["prepare", "run"])
    ap.add_argument("--dir", type=Path, default=Path.home() / "datasets/tts_bench")
    ap.add_argument("--model", default="moss")
    ap.add_argument("--per-lang", type=int, default=25)
    a = ap.parse_args()
    prepare(a.dir, a.per_lang) if a.mode == "prepare" else run(a.dir, a.model)
