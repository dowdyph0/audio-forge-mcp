#!/usr/bin/env python3
"""Learned AI-artifact detector, trained without human labels: real = FSD50K CC0/CC-BY clips (re-encoded ogg q6
like the deliveries), generated = every take of this server's models on disk. Features = forensics.feature_vector
(forensic measures, spectral balance, full modulation spectrum). One gradient-boosted classifier per kind.

Honest evaluation: grouped 5-fold CV (all takes / variants of one sound id in the same fold, so the model cannot
recognise the sound instead of the artifact); reports AUC and the share of generated audio caught at 5 % and 1 %
false alarms on real audio, next to the best single measure. Writes ai_detector.joblib (+ thresholds).

  uv run --with numpy --with soundfile --with scikit-learn gateway/train_detector.py
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import random
import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedGroupKFold

import forensics as fo
from calibrate_forensics import MUSIC_LABELS, load

HOME = Path.home()


def _dirs(name: str) -> list[Path]:
    """Folders from an env var (os.pathsep separated): extra real recordings / delivered generated takes."""
    return [Path(d).expanduser() for d in os.environ.get(name, "").split(os.pathsep) if d]
# not artifacts: they tell collections apart (catalog lengths, mono/stereo, event density), not generators
NOT_ARTIFACTS = {"duration", "stereo", "onsets"}
# above ~16 kHz: a real generator fingerprint (MOSS effects stop near 18 kHz, real recordings near 20 kHz) but
# inaudible to most adults; --audible leaves it out so the score tracks what listeners perceive
INAUDIBLE = {"bandwidth", "above16k", "rolloff99"}


def detector_features(x2: np.ndarray, sr: int, kind: str) -> dict:
    """The detector's inputs; speech is judged in the speech band (16 kHz) plus prosody. Used by the gateway too."""
    if kind == "speech":
        import librosa

        x = x2.mean(axis=1) if x2.ndim == 2 else x2
        x = librosa.resample(x.astype(np.float32), orig_sr=sr, target_sr=16000) if sr != 16000 else x
        return {**fo.feature_vector(x[:, None], 16000), **fo.speech_features(x, 16000)}
    return fo.feature_vector(x2, sr)


def feats(arg: tuple[str, bool, str]) -> dict | None:
    path, ogg, kind = arg
    try:
        x, sr = load(path, ogg)
        if len(x) < sr * 0.3 or np.abs(x).max() < 1e-4:
            return None
        return detector_features(x, sr, kind)
    except Exception as ex:  # noqa: BLE001
        print(f"skip {path}: {ex}")
        return None


def group_of(path: str) -> str:
    """Sound id: all takes / variants / A-B versions of one sound share it."""
    name = Path(path).stem
    return re.sub(r"(__v\d+|_\d\d|_t\d+_s\d+)$", "", name)


def tpr_at(y: np.ndarray, s: np.ndarray, fpr_target: float) -> tuple[float, float]:
    fpr, tpr, thr = roc_curve(y, s)
    i = max(0, np.searchsorted(fpr, fpr_target, side="right") - 1)
    return float(tpr[i]), float(thr[i])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fsd", type=Path, default=HOME / "datasets/fsd50k")
    ap.add_argument("--cache", type=Path, default=HOME / "datasets/fsd50k/detector_features.jsonl")
    ap.add_argument("--out", type=Path, default=Path(__file__).with_name("ai_detector.joblib"))
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--matched", action="store_true", help="only the content-matched pairs of build_matched_set.py "
                                                           "(same content, same delivery chain): the honest test")
    ap.add_argument("--audible", action="store_true", help="without the inaudible > 16 kHz features")
    ap.add_argument("--set", default="sfx", choices=["sfx", "music", "speech", "speech_mls"], help="matched set")
    a = ap.parse_args()
    random.seed(0)
    if not a.matched:
        return save(a.out, train(a, all_items(a.fsd)), variant="audible" if a.audible else "all")
    items = matched_items(a.fsd, a.set)
    kind = "speech" if a.set.startswith("speech") else a.set
    for variant in ("audible", "all"):  # both detectors of this kind, into the one file the gateway loads
        a.audible = variant == "audible"
        save(a.out, train(a, items, kinds=(kind,)), variant)


def save(path: Path, models: dict, variant: str) -> None:
    """ai_detector.joblib = {kind: {"audible": ..., "all": ...}}; other kinds already in the file are kept."""
    allm = joblib.load(path) if path.exists() else {}
    for kind, m in models.items():
        allm.setdefault(kind, {})[variant] = m
    joblib.dump(allm, path)
    print(f"wrote {path} [{', '.join(f'{k}:{sorted(v)}' for k, v in allm.items())}]")


MATCHED_DIRS = {"sfx": "matched", "music": "matched_music", "speech": "matched_speech",
                "speech_mls": HOME / "datasets/mls_matched"}


def matched_items(fsd: Path, which: str) -> list[tuple]:
    """(path, ogg, label, kind, group); the group keeps a pair (or a whole speaker) in one CV fold."""
    m = fsd / MATCHED_DIRS[which]
    kind = "speech" if which.startswith("speech") else which
    rows = [json.loads(line) for line in (m / "manifest.jsonl").read_text().splitlines()]
    return [(str(m / side / f"{r['id']}.ogg"), False, y, kind, r.get("group", f"fsd{r['id']}")) for r in rows
            for side, y in (("real", 0), ("gen", 1)) if (m / side / f"{r['id']}.ogg").exists()]


def all_items(fsd: Path) -> list[tuple]:
    info = json.loads((fsd / "FSD50K.metadata/eval_clips_info_FSD50K.json").read_text())
    with open(fsd / "FSD50K.ground_truth/eval.csv", newline="") as fh:
        labels = {row["fname"]: row["labels"] for row in csv.DictReader(fh)}
    items = []  # (path, ogg, label 1=generated, kind, group)
    for k, v in info.items():
        if "publicdomain/zero" in v["license"] or "licenses/by/" in v["license"]:
            kind = "music" if any(m in labels.get(k, "") for m in MUSIC_LABELS) else "sfx"
            items.append((str(fsd / "FSD50K.eval_audio" / f"{k}.wav"), True, 0, kind, f"fsd{k}"))
    for p in sorted(q for d in _dirs("AFM_EXTRA_REAL_MUSIC") for q in d.glob("*.mp3")):
        items.append((str(p), False, 0, "music", p.stem))
    for root in _dirs("AFM_GENERATED_DIRS"):
        for p in root.rglob("*.ogg"):
            if "_takes" in p.parts or "_ab" in p.parts:
                continue
            items.append((str(p), False, 1, "music" if "music" in p.parts else "sfx", group_of(str(p))))
    for jf in Path(os.environ.get("AUDIO_MCP_OUT", "data/out")).expanduser().glob("*/job.json"):
        try:
            meta = json.loads(jf.read_text())
        except ValueError:
            continue
        kind = {"ace-step": "music", "moss2": "sfx"}.get(meta.get("kind"))
        if kind and meta.get("status") == "done":
            items += [(f["path"], False, 1, kind, f"mcp{meta['id']}") for f in meta.get("files", [])
                      if Path(f.get("path", "")).exists()]
    return items


def train(a, items: list[tuple], kinds=("sfx", "music")) -> dict:
    cache = {}
    if a.cache.exists():
        for line in a.cache.read_text().splitlines():
            r = json.loads(line)
            cache[r["path"]] = r["f"]
    todo = [(p, ogg, k) for p, ogg, _, k, _ in items if p not in cache]
    print(f"{len(items)} files, {len(todo)} to measure")
    if todo:
        with ProcessPoolExecutor(a.workers) as ex, open(a.cache, "a") as fh:
            for (p, _, _), f in zip(todo, ex.map(feats, todo, chunksize=8)):
                cache[p] = f
                fh.write(json.dumps({"path": p, "f": f}) + "\n")

    models = {}
    for kind in kinds:
        rows = [(cache[p], y, g) for p, _, y, k, g in items if k == kind and cache.get(p)]
        names = sorted({n for f, _, _ in rows for n in f} - NOT_ARTIFACTS - (INAUDIBLE if a.audible else set()))
        X = np.array([[f.get(n, np.nan) for n in names] for f, _, _ in rows], dtype=float)
        y = np.array([r[1] for r in rows])
        groups = np.array([r[2] for r in rows])
        print(f"\n== {kind}: {int((y == 0).sum())} real, {int((y == 1).sum())} generated, {len(names)} features")
        oof = np.zeros(len(y))
        cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=0)
        for tr, te in cv.split(X, y, groups):
            clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=31,
                                                 l2_regularization=1.0, class_weight="balanced", random_state=0)
            clf.fit(X[tr], y[tr])
            oof[te] = clf.predict_proba(X[te])[:, 1]
        auc = roc_auc_score(y, oof)
        t5, th5 = tpr_at(y, oof, 0.05)
        t1, th1 = tpr_at(y, oof, 0.01)
        best = "codecBuzz50" if "codecBuzz50" in names else names[0]
        col = names.index(best)
        b = np.nan_to_num(X[:, col], nan=np.nanmedian(X[:, col]))
        bt5, _ = tpr_at(y, b, 0.05)
        print(f"learned:  AUC {auc:.3f}  catches {100 * t5:.1f}% of generated at 5% false alarms, "
              f"{100 * t1:.1f}% at 1%")
        print(f"{best}: AUC {roc_auc_score(y, b):.3f}  catches {100 * bt5:.1f}% at 5% false alarms")
        clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=31,
                                             l2_regularization=1.0, class_weight="balanced", random_state=0)
        clf.fit(X, y)
        # threshold -> share of real audio scoring above it (from the out-of-fold scores)
        real_scores = np.sort(oof[y == 0])
        models[kind] = {"model": clf, "features": names, "auc": round(float(auc), 3),
                        "thrFpr5": float(th5), "thrFpr1": float(th1), "tprFpr5": round(t5, 3),
                        "tprFpr1": round(t1, 3), "realScores": real_scores[:: max(1, len(real_scores) // 200)]}
    return models


if __name__ == "__main__":
    main()
