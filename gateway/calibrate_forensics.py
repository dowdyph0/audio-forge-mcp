#!/usr/bin/env python3
"""Which forensic measures (forensics.py) separate real recordings from this server's generated audio, and where
the real recordings sit: writes forensics_calibration.json, read by the quality verdict.

Real:      FSD50K eval clips (Freesound, only CC0 / CC-BY clips) re-encoded to ogg vorbis q6 at 48 kHz exactly like
           generated takes, so the delivery codec is not what gets measured; plus any extra real music in $AFM_EXTRA_REAL_MUSIC.
Generated: delivered moss2 effects and ACE-Step music ($AFM_GENERATED_DIRS) and takes rendered through the MCP.
Per kind (sfx, music) and measure: AUC real-vs-generated (0.5 = useless, 1 = perfect) and the generated direction;
measures with AUC >= --min-auc get thresholds at the real distribution's 95th / 99th percentile (or 5th / 1st).

  uv run --with numpy --with soundfile gateway/calibrate_forensics.py --fsd ~/datasets/fsd50k
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import random
import subprocess
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import soundfile as sf

import forensics as fo

MUSIC_LABELS = ("Music", "Musical_instrument")
# the direction each measure must move for it to mean an artifact (True = generated higher). A measure that
# separates the other way reflects a style difference between the collections, not an artifact: not used.
# modPeak* is left out: it overlaps codecBuzz* and musical rhythm triggers it.
EXPECTED = {"codecBuzz12_5": True, "codecBuzz25": True, "codecBuzz50": True, "holesPct": True, "riseMs": True,
            "preEchoDb": True, "tailGateDb": True, "tailFlatness": True, "hfCoherence": False}
HOME = Path.home()


def _dirs(name: str) -> list[Path]:
    """Folders from an env var (os.pathsep separated): extra real recordings / delivered generated takes."""
    return [Path(d).expanduser() for d in os.environ.get(name, "").split(os.pathsep) if d]


def load(path: str, ogg: bool, max_s: float = 60.0) -> tuple[np.ndarray, int]:
    """Decode (re-encoding to ogg q6 48 kHz first when `ogg`), at most max_s seconds."""
    with tempfile.TemporaryDirectory() as d:
        src = path
        if ogg:
            src = f"{d}/a.ogg"
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", path, "-t", str(max_s), "-ar", "48000",
                            "-c:a", "libvorbis", "-q:a", "6", src], check=True)
        wav = f"{d}/a.wav"
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", src, "-t", str(max_s), "-c:a", "pcm_f32le", wav],
                       check=True)
        return sf.read(wav, always_2d=True, dtype="float32")


def job(arg: tuple[str, bool]) -> dict | None:
    path, ogg = arg
    try:
        x, sr = load(path, ogg)
        if len(x) < sr * 0.3 or np.abs(x).max() < 1e-4:
            return None
        return fo.measure(x, sr)
    except Exception as ex:  # noqa: BLE001  a bad file must not stop the run
        print(f"skip {path}: {ex}")
        return None


def auc(real: list[float], gen: list[float]) -> float:
    """P(generated > real) (Mann-Whitney), ties count half."""
    r, g = np.asarray(real), np.asarray(gen)
    if not len(r) or not len(g):
        return float("nan")
    allv = np.concatenate([r, g])
    ranks = np.argsort(np.argsort(allv, kind="mergesort"), kind="mergesort").astype(float) + 1
    for v in np.unique(allv):  # average ranks of ties
        m = allv == v
        ranks[m] = ranks[m].mean()
    return float((ranks[len(r):].sum() - len(g) * (len(g) + 1) / 2) / (len(r) * len(g)))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fsd", type=Path, default=HOME / "datasets/fsd50k")
    ap.add_argument("--n-real", type=int, default=1500)
    ap.add_argument("--n-gen", type=int, default=800)
    ap.add_argument("--min-auc", type=float, default=0.75)
    ap.add_argument("--out", type=Path, default=Path(__file__).with_name("forensics_calibration.json"))
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    random.seed(0)

    info = json.loads((a.fsd / "FSD50K.metadata/eval_clips_info_FSD50K.json").read_text())
    with open(a.fsd / "FSD50K.ground_truth/eval.csv", newline="") as fh:
        labels = {row["fname"]: row["labels"] for row in csv.DictReader(fh)}
    ok = [k for k, v in info.items() if "creativecommons.org/publicdomain/zero" in v["license"]
          or "creativecommons.org/licenses/by/" in v["license"]]
    print(f"FSD50K eval: {len(info)} clips, {len(ok)} CC0/CC-BY")
    random.shuffle(ok)
    real = {"sfx": [], "music": []}
    for k in ok[: a.n_real]:
        kind = "music" if any(m in labels.get(k, "") for m in MUSIC_LABELS) else "sfx"
        real[kind].append(str(a.fsd / "FSD50K.eval_audio" / f"{k}.wav"))
    real["music"] += [str(p) for p in sorted(q for d in _dirs("AFM_EXTRA_REAL_MUSIC") for q in d.glob("*.mp3"))]

    gen = {"sfx": [], "music": []}
    for root in _dirs("AFM_GENERATED_DIRS"):
        for p in root.rglob("*.ogg"):
            if "_takes" in p.parts or "_ab" in p.parts:
                continue
            gen["music" if "music" in p.parts else "sfx"].append(str(p))
    for jf in Path(os.environ.get("AUDIO_MCP_OUT", "data/out")).expanduser().glob("*/job.json"):  # takes rendered through the MCP
        try:
            meta = json.loads(jf.read_text())
        except ValueError:
            continue
        kind = {"ace-step": "music", "moss2": "sfx"}.get(meta.get("kind"))
        if kind and meta.get("status") == "done":
            gen[kind] += [f["path"] for f in meta.get("files", []) if Path(f.get("path", "")).exists()]
    for k in gen:
        random.shuffle(gen[k])
        gen[k] = gen[k][: a.n_gen]
    print({k: (len(real[k]), len(gen[k])) for k in real})

    feats = {}
    with ProcessPoolExecutor(a.workers) as ex:
        for side, sets, ogg in (("real", real, True), ("gen", gen, False)):
            for kind, paths in sets.items():
                feats[(side, kind)] = [r for r in ex.map(job, [(p, ogg) for p in paths], chunksize=4) if r]
                print(f"measured {side} {kind}: {len(feats[(side, kind)])}")

    names = sorted({k for rows in feats.values() for r in rows for k, v in r.items()
                    if isinstance(v, (int, float)) and not k.endswith("Hz") and k != "onsets"})
    cal = {"note": "real = FSD50K CC0/CC-BY (+ extra real music) re-encoded ogg q6; gen = this server's takes", "kinds": {}}
    for kind in ("sfx", "music"):
        rows = {}
        for n in names:
            r = [x[n] for x in feats[("real", kind)] if x.get(n) is not None]
            g = [x[n] for x in feats[("gen", kind)] if x.get(n) is not None]
            if len(r) < 10 or len(g) < 10:
                continue
            u = auc(r, g)
            sep = max(u, 1 - u)
            high = u >= 0.5  # generated tends to be higher
            row = {"auc": round(sep, 3), "genHigher": high, "nReal": len(r), "nGen": len(g),
                   "real": [round(float(np.percentile(r, q)), 3) for q in (1, 5, 50, 95, 99)],
                   "gen": [round(float(np.percentile(g, q)), 3) for q in (5, 50, 95)],
                   "use": sep >= a.min_auc and EXPECTED.get(n) == high}
            if row["use"]:  # borderline / reject beyond the real 95th / 99th percentile, on the generated side
                row["borderline"], row["reject"] = (row["real"][3], row["real"][4]) if high else \
                    (row["real"][1], row["real"][0])
            rows[n] = row
            print(f"{kind:5s} {n:16s} AUC {sep:.3f} {'gen>' if high else 'gen<'} real p50 {row['real'][2]:>9} "
                  f"gen p50 {row['gen'][1]:>9}  {'USE' if row['use'] else ''}")
        cal["kinds"][kind] = rows
        # how the verdict would score both sets: share flagged (borderline or worse / reject) by any used measure
        used = {n: c for n, c in rows.items() if c["use"]}

        def flags(x: dict, level: str) -> bool:
            return any(x.get(n) is not None and (x[n] > c[level] if c["genHigher"] else x[n] < c[level])
                       for n, c in used.items())

        rates = {side: {lvl: round(100 * float(np.mean([flags(x, lvl) for x in feats[(side, kind)]])), 1)
                        for lvl in ("borderline", "reject")} for side in ("real", "gen")}
        cal.setdefault("rates", {})[kind] = rates
        print(f"{kind}: used {sorted(used)}; flagged borderline+ real {rates['real']['borderline']}% / generated "
              f"{rates['gen']['borderline']}%, reject real {rates['real']['reject']}% / generated "
              f"{rates['gen']['reject']}%")
    a.out.write_text(json.dumps(cal, indent=1))
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
