"""Forensic measures of generative-audio artifacts beyond the dull top end, at the file's own sample rate.

Each measure targets one audible artifact; which of them really separate real recordings from this server's
generated audio is decided by calibrate_forensics.py (real FSD50K clips vs generated takes, same ogg encode), and
only those go into the quality verdict, with thresholds taken from the real-recording distribution.

  modPeak*      the strongest narrow peak of the envelope modulation spectrum (8-120 Hz) per band, in dB over its
                neighbours: any periodic amplitude modulation (also musical tremolo / rhythm).
  codecBuzz*    the same spectrum read exactly at a generator's latent frame rate and its 2nd harmonic: neural codecs
                and latent decoders work in fixed frames and leave a modulation there, heard as buzz / phasing.
                Frame rates (hop at 48 kHz): MOSS-SoundEffect v2 DAC 960 -> 50 Hz, ACE-Step VAE 1920 -> 25 Hz,
                MOSS audio tokenizers 12.5 Hz. Confirmed 2026-10-26: generated effects peak at 50 Hz, real ones never.
  holesPct      spectral holes / "swirlies": share of active time-frequency cells in 4-16 kHz that sit far below
                their neighbours (vector-quantised high bands drop and refill between frames).
  riseMs        smeared transients: median 10-90 % rise time of the onsets (real hits rise in 1-3 ms).
  preEchoDb     pre-echo: high-band energy in the 25 ms before an onset vs the 25 ms after it.
  tailGateDb    gated tails: largest level drop within 10 ms in the last 300 ms of sound (real tails decay).
  tailFlatness  sizzling tails: spectral flatness of the tail minus that of the body (noise replacing tone).
  hfCoherence   stereo phasing: mean inter-channel coherence above 4 kHz (stereo files only).
"""
from __future__ import annotations

import math

import numpy as np


def _stft_db(x: np.ndarray, n: int, hop: int) -> np.ndarray:
    if len(x) < n:
        x = np.pad(x, (0, n - len(x)))
    frames = np.lib.stride_tricks.sliding_window_view(x, n)[::hop]
    spec = np.abs(np.fft.rfft(frames * np.hanning(n), axis=1)) ** 2
    return 10 * np.log10(spec + 1e-12)


CODEC_RATES = (12.5, 25.0, 50.0)


def _prominence(P: np.ndarray, mf: np.ndarray, f0: float) -> float:
    """dB of the spectrum at f0 (+-1 bin) over the median of a +-6 Hz neighbourhood without the peak."""
    i = int(np.argmin(np.abs(mf - f0)))
    df = mf[1] - mf[0]
    k = max(2, int(6 / df))
    nb = np.r_[P[max(0, i - k): max(0, i - 2)], P[i + 3: i + k + 1]]
    if not len(nb):
        return 0.0
    return 10 * math.log10(P[max(0, i - 1): i + 2].max() / (np.median(nb) + 1e-20) + 1e-12)


def modulation_peaks(x: np.ndarray, sr: int) -> dict:
    """Peak prominence of the envelope modulation spectrum (8-120 Hz) in three bands and its frequency, and the
    prominence at each codec frame rate (max over the bands and over the rate and its 2nd harmonic)."""
    if len(x) < sr * 1.5:
        return {}
    n, hop = 512, max(1, int(sr / 400))  # 400 Hz envelope rate -> modulation up to 200 Hz
    S = 10 ** (_stft_db(x, n, hop) / 10)
    f = np.fft.rfftfreq(n, 1 / sr)
    out = {}
    for name, lo, hi in (("Mid", 2000, 4000), ("High", 4000, 8000), ("Air", 8000, 16000)):
        band = (f >= lo) & (f < min(hi, sr / 2 - 1))
        if band.sum() < 2:
            continue
        env = 10 * np.log10(S[:, band].sum(axis=1) + 1e-12)
        if np.percentile(env, 90) < -80:  # nothing in this band
            continue
        k = 21  # remove the slow contour (~50 ms) so only fast periodic modulation is left
        env = env - np.convolve(env, np.ones(k) / k, mode="same")
        seg = 1024  # ~2.6 s windows, Welch-averaged
        if len(env) < seg:
            env = np.pad(env, (0, seg - len(env)))
        wins = np.lib.stride_tricks.sliding_window_view(env, seg)[:: seg // 2]
        P = (np.abs(np.fft.rfft(wins * np.hanning(seg), axis=1)) ** 2).mean(axis=0)
        mf = np.fft.rfftfreq(seg, hop / sr)
        sel = np.where((mf >= 8) & (mf <= 120))[0]
        best, at = 0.0, None
        for i in sel:
            nb = P[max(0, i - 12): i + 13]
            ref = np.median(np.concatenate([nb[:8], nb[-8:]])) + 1e-20
            r = P[i] / ref
            if r > best and P[i] >= P[max(0, i - 1)] and P[i] >= P[min(len(P) - 1, i + 1)]:
                best, at = r, mf[i]
        out[f"modPeak{name}"] = round(10 * math.log10(best), 2) if best > 0 else None
        out[f"modPeak{name}Hz"] = round(float(at), 1) if at else None
        for r in CODEC_RATES:
            key = f"codecBuzz{r:g}".replace(".", "_")
            v = max(_prominence(P, mf, r), _prominence(P, mf, 2 * r))
            out[key] = round(max(out.get(key, -99.0), v), 2)
    return out


def spectral_holes(x: np.ndarray, sr: int) -> float | None:
    n, hop = 2048, 512
    D = _stft_db(x, n, hop)
    f = np.fft.rfftfreq(n, 1 / sr)
    band = (f >= 4000) & (f < min(16000, sr / 2 - 1))
    if band.sum() < 20:
        return None
    B = D[:, band]
    active = B.max(axis=1) > B.max() - 50
    B = B[active]
    if len(B) < 4:
        return None
    w = 6  # neighbours on each side along frequency
    pad = np.pad(B, ((0, 0), (w, w)), mode="edge")
    ref = np.median(np.lib.stride_tricks.sliding_window_view(pad, 2 * w + 1, axis=1), axis=2)
    loud = B > B.max() - 60  # ignore cells near the noise floor
    holes = (B < ref - 25) & (ref > B.max() - 60)
    return round(100 * float(holes.sum()) / max(1, int(loud.sum())), 3)


def transients(x: np.ndarray, sr: int) -> dict:
    """Onsets = the 1 ms envelope rising >= 15 dB within 30 ms from a quiet-ish floor."""
    h = max(1, sr // 1000)
    m = len(x) // h
    if m < 60:
        return {}
    env = np.abs(x[: m * h]).reshape(m, h).max(axis=1) + 1e-9
    db = 20 * np.log10(env)
    top = db.max()
    hp = np.diff(x, prepend=x[0])  # crude high-pass: pre-echo is high-frequency noise
    hpe = (hp[: m * h] ** 2).reshape(m, h).mean(axis=1) + 1e-15
    rises, pre, i = [], [], 30
    while i < m - 30:
        base = db[i - 30: i].min()
        if db[i] - base >= 15 and db[i] > top - 40:
            j = i + int(np.argmax(db[i: i + 30]))  # local peak
            pk = env[j]
            seg = env[max(0, i - 30): j + 1]
            a = np.argmax(seg >= 0.1 * pk)
            b = np.argmax(seg >= 0.9 * pk)
            rises.append(max(0, b - a))
            on = max(0, i - 30) + a
            if on >= 25:
                pre.append(10 * math.log10(hpe[on - 25: on - 3].mean() / hpe[on: on + 25].mean()))
            i = j + 50  # skip the rest of this event
        else:
            i += 1
    return {"onsets": len(rises), "riseMs": float(np.median(rises)) if rises else None,
            "preEchoDb": round(float(np.median(pre)), 1) if pre else None}


def tail(x: np.ndarray, sr: int) -> dict:
    h = max(1, sr // 1000)
    m = len(x) // h
    if m < 400:
        return {}
    env = 20 * np.log10(np.abs(x[: m * h]).reshape(m, h).max(axis=1) + 1e-9)
    loud = np.where(env > env.max() - 60)[0]
    if not len(loud):
        return {}
    end = loud[-1]
    last = env[max(0, end - 300): end + 1]
    k = 10  # largest drop within 10 ms (smoothed over 5 ms to ignore waveform ripple)
    sm = np.convolve(last, np.ones(5) / 5, mode="valid")
    gate = float((sm[:-k] - sm[k:]).max()) if len(sm) > k else None

    def flatness(seg: np.ndarray) -> float | None:
        if len(seg) < 2048:
            return None
        f = np.fft.rfftfreq(2048, 1 / sr)
        S = (10 ** (_stft_db(seg, 2048, 1024) / 10)).mean(axis=0)[(f >= 1000) & (f < min(16000, sr / 2 - 1))]
        return float(np.exp(np.mean(np.log(S + 1e-20))) / (S.mean() + 1e-20))

    t0, t1 = (end - 300) * h, end * h
    body, tl = flatness(x[: max(0, t0)]), flatness(x[max(0, t0): t1])
    return {"tailGateDb": round(gate, 1) if gate is not None else None,
            "tailFlatness": round(tl - body, 3) if body is not None and tl is not None else None}


def hf_coherence(x2: np.ndarray, sr: int) -> float | None:
    if x2.ndim != 2 or x2.shape[1] != 2 or len(x2) < 4096:
        return None
    n, hop = 2048, 1024
    L = np.lib.stride_tricks.sliding_window_view(x2[:, 0], n)[::hop] * np.hanning(n)
    R = np.lib.stride_tricks.sliding_window_view(x2[:, 1], n)[::hop] * np.hanning(n)
    FL, FR = np.fft.rfft(L, axis=1), np.fft.rfft(R, axis=1)
    f = np.fft.rfftfreq(n, 1 / sr)
    band = (f >= 4000) & (f < min(16000, sr / 2 - 1))
    sxy = (FL[:, band] * FR[:, band].conj()).mean(axis=0)
    sxx, syy = (np.abs(FL[:, band]) ** 2).mean(axis=0), (np.abs(FR[:, band]) ** 2).mean(axis=0)
    if np.allclose(x2[:, 0], x2[:, 1]):
        return None  # dual mono
    return round(float(np.mean(np.abs(sxy) ** 2 / (sxx * syy + 1e-20))), 3)


def measure(x2: np.ndarray, sr: int) -> dict:
    """x2: [samples, channels] float. All measures, None where the clip is too short or the band is empty."""
    x = x2.mean(axis=1) if x2.ndim == 2 else x2
    out = {**modulation_peaks(x, sr), "holesPct": spectral_holes(x, sr), **transients(x, sr), **tail(x, sr),
           "hfCoherence": hf_coherence(x2, sr)}
    return out


MOD_EDGES = np.geomspace(5, 150, 17)  # 16 log-spaced modulation-frequency bins


def feature_vector(x2: np.ndarray, sr: int) -> dict:
    """Everything a learned detector may use: measure() plus spectral balance and the full modulation spectrum
    (3 bands x 16 log bins, dB over the band's own median), all at the file's sample rate."""
    x = x2.mean(axis=1) if x2.ndim == 2 else x2
    out = {k: v for k, v in measure(x2, sr).items() if isinstance(v, (int, float)) and not k.endswith("Hz")}
    n = 4096
    fr = x[: len(x) // n * n].reshape(-1, n) if len(x) >= n else np.pad(x, (0, n - len(x)))[None]
    spec = (np.abs(np.fft.rfft(fr * np.hanning(n), axis=1)) ** 2).mean(axis=0)
    f = np.fft.rfftfreq(n, 1 / sr)
    tot = float(spec.sum()) or 1e-20
    cum = np.cumsum(spec) / tot
    above = f[spec > spec.max() * 1e-6]
    out.update({"above4k": float(spec[f >= 4000].sum() / tot), "above8k": float(spec[f >= 8000].sum() / tot),
                "above12k": float(spec[f >= 12000].sum() / tot), "above16k": float(spec[f >= 16000].sum() / tot),
                "centroid": float((f * spec).sum() / tot), "rolloff85": float(f[np.searchsorted(cum, 0.85)]),
                "rolloff99": float(f[min(len(f) - 1, np.searchsorted(cum, 0.99))]),
                "bandwidth": float(above.max()) if above.size else 0.0, "duration": len(x) / sr,
                "stereo": float(x2.ndim == 2 and x2.shape[1] == 2 and not np.allclose(x2[:, 0], x2[:, 1]))})
    if len(x) >= sr * 1.5:
        nn, hop = 512, max(1, int(sr / 400))
        S = 10 ** (_stft_db(x, nn, hop) / 10)
        fb = np.fft.rfftfreq(nn, 1 / sr)
        for name, lo, hi in (("Mid", 2000, 4000), ("High", 4000, 8000), ("Air", 8000, 16000)):
            band = (fb >= lo) & (fb < min(hi, sr / 2 - 1))
            if band.sum() < 2:
                continue
            env = 10 * np.log10(S[:, band].sum(axis=1) + 1e-12)
            env = env - np.convolve(env, np.ones(21) / 21, mode="same")
            seg = 1024
            env = np.pad(env, (0, max(0, seg - len(env))))
            wins = np.lib.stride_tricks.sliding_window_view(env, seg)[:: seg // 2]
            P = (np.abs(np.fft.rfft(wins * np.hanning(seg), axis=1)) ** 2).mean(axis=0)
            mf = np.fft.rfftfreq(seg, hop / sr)
            ref = np.median(P[(mf >= 5) & (mf <= 150)]) + 1e-20
            for i in range(len(MOD_EDGES) - 1):
                m = (mf >= MOD_EDGES[i]) & (mf < MOD_EDGES[i + 1])
                if m.any():
                    out[f"mod{name}{i:02d}"] = float(10 * np.log10(P[m].max() / ref + 1e-12))
    return out


def speech_features(x: np.ndarray, sr: int) -> dict:
    """Prosody and timing of speech (mono): pitch level / range / movement, voicing, pauses, energy dynamics.
    TTS tends to flatter or too regular contours and uniform pauses. Needs librosa (pyin)."""
    import librosa

    y = librosa.resample(x.astype(np.float32), orig_sr=sr, target_sr=16000) if sr != 16000 else x.astype(np.float32)
    y = y[: 16000 * 20]
    if len(y) < 16000:
        return {}
    f0, voiced, _ = librosa.pyin(y, fmin=60, fmax=450, sr=16000, frame_length=1024, hop_length=160)
    st = 12 * np.log2(f0[voiced] / 100.0) if voiced.any() else np.array([])
    out = {"voicedRatio": float(voiced.mean())}
    if len(st) > 10:
        d = np.abs(np.diff(st))
        out.update({"f0Median": float(np.median(st)), "f0Std": float(np.std(st)),
                    "f0Range": float(np.percentile(st, 95) - np.percentile(st, 5)),
                    "f0Jitter": float(np.median(d)), "f0Jumps": float((d > 1.0).mean())})
    rms = librosa.feature.rms(y=y, frame_length=400, hop_length=160)[0]
    db = 20 * np.log10(rms + 1e-9)
    silent = db < db.max() - 35
    runs, cur = [], 0
    for s in silent:
        if s:
            cur += 1
        elif cur:
            runs.append(cur)
            cur = 0
    pauses = [r * 0.01 for r in runs if r >= 15]  # >= 150 ms
    out.update({"pausesPerS": len(pauses) / (len(y) / 16000), "pauseMean": float(np.mean(pauses)) if pauses else 0.0,
                "pauseStd": float(np.std(pauses)) if len(pauses) > 1 else 0.0,
                "energyStd": float(np.std(db[~silent])) if (~silent).sum() > 10 else 0.0,
                "fluxStd": float(np.std(librosa.onset.onset_strength(y=y, sr=16000)))})
    return out
