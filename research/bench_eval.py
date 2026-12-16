#!/usr/bin/env python3
"""Score the TTS benchmark (bench_tts.py): per model, how hard its speech is to tell from real speech.

Fair across models: each model gets ITS OWN detector, trained like the production one (features of
train_detector.detector_features, speaker-grouped 5-fold CV) on its pairs with the real clips; the lower the AUC,
the more human it sounds (0.5 = indistinguishable). Plus Whisper CER and DNSMOS from the quality worker.
Both sides go through the same 16 kHz dialogue chain. Writes <dir>/report.json and prints a table.
  uv run --with numpy --with soundfile --with scikit-learn --with librosa --with httpx python bench_eval.py
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import httpx
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import dsp  # noqa: E402
from build_matched_speech_mls import POST16  # noqa: E402
from train_detector import INAUDIBLE, NOT_ARTIFACTS, detector_features  # noqa: E402

QPORT = 8795


def quality_worker() -> subprocess.Popen:
    p = subprocess.Popen([str(HERE.parent / ".venv-quality/bin/python"), "quality_worker.py", "--port", str(QPORT)],
                         cwd=HERE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                         env={**os.environ, "AUDIO_MCP_IDLE_S": "0"})
    for _ in range(120):
        try:
            if httpx.get(f"http://127.0.0.1:{QPORT}/health", timeout=3).status_code == 200:
                return p
        except httpx.HTTPError:
            time.sleep(2)
    raise RuntimeError("quality worker did not start")


def feats(p: Path) -> dict:
    return detector_features(*dsp.load(p), "speech")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", type=Path, default=Path.home() / "datasets/tts_bench")
    a = ap.parse_args()
    items = {i["id"]: i for i in json.loads((a.dir / "list.json").read_text())}
    (a.dir / "real16").mkdir(exist_ok=True)
    real_f = {}
    for k in items:
        dst = a.dir / "real16" / f"{k}.ogg"
        if not dst.exists():
            dsp.process(a.dir / "real" / f"{k}.wav", dst, POST16)
        real_f[k] = feats(dst)
    qw = quality_worker()
    report = {}
    try:
        for mdir in sorted(p for p in a.dir.iterdir() if (p / "raw").is_dir()):
            model, gen_f, cer, mos = mdir.name, {}, {}, {}
            (mdir / "gen16").mkdir(exist_ok=True)
            for raw in sorted((mdir / "raw").glob("*.wav")):
                k, dst = raw.stem, mdir / "gen16" / f"{raw.stem}.ogg"
                try:
                    if not dst.exists():
                        dsp.process(raw, dst, POST16)
                    gen_f[k] = feats(dst)
                    q = httpx.post(f"http://127.0.0.1:{QPORT}/assess", timeout=600,
                                   json={"path": str(dst), "speech": True, "expected_text": items[k]["text"],
                                         "language": items[k]["lang"]}).json()
                    cer[k], mos[k] = q["asr"].get("cer"), q["dnsmos"].get("ovrl_mos")
                except Exception as ex:  # noqa: BLE001
                    print(f"{model} skip {k}: {ex}", flush=True)
            ids = [k for k in gen_f if k in real_f]
            names = sorted({n for k in ids for n in (*real_f[k], *gen_f[k])} - NOT_ARTIFACTS - INAUDIBLE)
            X = np.array([[f.get(n, np.nan) for n in names] for k in ids for f in (real_f[k], gen_f[k])])
            y = np.array([0, 1] * len(ids))
            g = np.array([f"{items[k]['lang']}_{items[k]['speaker']}" for k in ids for _ in (0, 1)])
            oof = np.zeros(len(y))
            for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=0).split(X, y, g):
                clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, l2_regularization=1.0,
                                                     random_state=0).fit(X[tr], y[tr])
                oof[te] = clf.predict_proba(X[te])[:, 1]
            langs = sorted({items[k]["lang"] for k in ids})
            per_lang = {}
            for lg in langs:
                m = np.array([items[k]["lang"] == lg for k in ids for _ in (0, 1)])
                per_lang[lg] = {"auc": round(float(roc_auc_score(y[m], oof[m])), 3),
                                "cer": round(float(np.mean([cer[k] for k in ids if items[k]["lang"] == lg
                                                            and cer.get(k) is not None])), 3),
                                "dnsmos": round(float(np.mean([mos[k] for k in ids if items[k]["lang"] == lg
                                                               and mos.get(k)])), 2)}
            report[model] = {"n": len(ids), "auc": round(float(roc_auc_score(y, oof)), 3),
                             "cer": round(float(np.mean([v for v in cer.values() if v is not None])), 3),
                             "dnsmos": round(float(np.mean([v for v in mos.values() if v])), 2), "perLang": per_lang}
            print(f"{model:11s} n={len(ids):3d} AUC {report[model]['auc']:.3f} (lower = more human)  "
                  f"CER {report[model]['cer']:.3f}  DNSMOS {report[model]['dnsmos']:.2f}", flush=True)
            print("   " + "  ".join(f"{lg}:{v['auc']:.2f}/{v['cer']:.2f}" for lg, v in per_lang.items()), flush=True)
    finally:
        qw.terminate()
    (a.dir / "report.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
