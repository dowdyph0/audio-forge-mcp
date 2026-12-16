"""ffmpeg / numpy audio processing for the gateway: process (one file), mix (layers), concat (sequence), analyze.

process() order (each stage only if asked): cut start/end -> reverse -> highpass/lowpass -> 3-band EQ ->
pitch/tempo (rubberband) -> compressor -> gain -> silence trim -> channels / sample rate / length cap ->
reverb -> seamless loop (optionally on whole bars) or fades -> static loudness gain capped at a true peak ->
encode. Intermediates are 32-bit float wav next to dst. The loudness rule is sfx_batch's: a linear gain to the
LUFS target, lowered if the true peak would pass the ceiling (no limiter).
"""
from __future__ import annotations

import json
import math
import re
import subprocess
from pathlib import Path

import numpy as np
import soundfile as sf

import sfx_batch as sb

LOSSY = {
    "ogg": ["-c:a", "libvorbis", "-q:a", "6"],
    "mp3": ["-c:a", "libmp3lame", "-b:a", "320k"],
    "opus": ["-c:a", "libopus", "-b:a", "160k", "-ar", "48000"],
}
FORMATS = ["wav", "flac", *LOSSY]
MIME = {"ogg": "audio/ogg", "mp3": "audio/mpeg", "opus": "audio/ogg", "flac": "audio/flac", "wav": "audio/wav"}
F32 = ["-c:a", "pcm_f32le"]


def codec(fmt: str, bits: int) -> list[str]:
    if fmt == "wav":
        return ["-c:a", {16: "pcm_s16le", 24: "pcm_s24le", 32: "pcm_f32le"}[bits]]
    if fmt == "flac":
        return ["-c:a", "flac", "-sample_fmt", "s16"] if bits == 16 else \
            ["-c:a", "flac", "-sample_fmt", "s32", "-bits_per_raw_sample", "24"]
    return LOSSY[fmt]


def ff(src: Path, dst: Path, *args: str) -> None:
    sb.run(["ffmpeg", "-y", "-hide_banner", "-nostats", "-i", str(src), *args, str(dst)])


def process(src: Path, dst: Path, p: dict) -> None:
    """src (any format) -> dst (p['format']). Keys: see the module docstring and server.process_audio."""
    work = [dst.with_suffix(f".{k}.wav") for k in "abc"]
    try:
        _process(src, dst, p, work)
    finally:
        for w in work:
            w.unlink(missing_ok=True)


def _process(src: Path, dst: Path, p: dict, work: list[Path]) -> None:
    a, b, c = work
    af = []
    if p.get("start_s") or p.get("end_s"):
        af.append(f"atrim=start={p.get('start_s') or 0:.4f}" + (f":end={p['end_s']:.4f}" if p.get("end_s") else "")
                  + ",asetpts=N/SR/TB")
    if p.get("reverse"):
        af.append("areverse")
    if p.get("highpass_hz"):
        af.append(f"highpass=f={p['highpass_hz']}:poles=2")
    if p.get("lowpass_hz"):
        af.append(f"lowpass=f={p['lowpass_hz']}:poles=2")
    if p.get("eq_low_db"):
        af.append(f"bass=g={p['eq_low_db']}:f={p.get('eq_low_hz', 120)}")
    if p.get("eq_mid_db"):
        af.append(f"equalizer=f={p.get('eq_mid_hz', 1000)}:t=q:w={p.get('eq_mid_q', 1.0)}:g={p['eq_mid_db']}")
    if p.get("eq_high_db"):
        af.append(f"treble=g={p['eq_high_db']}:f={p.get('eq_high_hz', 8000)}")
    if p.get("pitch_semitones") or (p.get("tempo") or 1.0) != 1.0:
        af.append(f"rubberband=pitch={2 ** ((p.get('pitch_semitones') or 0) / 12):.6f}:tempo={p.get('tempo') or 1.0}"
                  ":pitchq=quality:transients=crisp")
    if cp := p.get("compressor"):
        af.append(f"acompressor=threshold={10 ** (cp.get('threshold_db', -18) / 20):.6f}:ratio={cp.get('ratio', 3)}"
                  f":attack={cp.get('attack_ms', 10)}:release={cp.get('release_ms', 120)}"
                  f":makeup={10 ** (cp.get('makeup_db', 0) / 20):.4f}:knee={cp.get('knee_db', 2.8)}")
    if p.get("gain_db"):
        af.append(f"volume={p['gain_db']}dB")
    if p.get("trim_silence"):
        af.append("silenceremove=start_periods=1:start_threshold=-50dB:start_silence=0.005,areverse,"
                  "silenceremove=start_periods=1:start_threshold=-55dB:start_silence=0.02,areverse")
    ch = ["-ac", str(p["channels"])] if p.get("channels") else []
    sr = ["-ar", str(p["sample_rate"])] if p.get("sample_rate") else []
    cap = ["-t", f"{p['max_seconds']:.3f}"] if p.get("max_seconds") else []
    ff(src, a, "-af", ",".join(af) or "anull", *ch, *sr, *cap, *F32)
    dur = sb.probe_duration(a)
    if dur <= 0.01:
        raise RuntimeError("nothing left (silent input, or trimmed/cut to zero length)")
    loop = (p.get("loop_crossfade_s") or 0) > 0
    if rv := p.get("reverb"):
        nch = sf.info(a).channels
        ff(a, b, "-filter_complex", sb.reverb_graph({"lengthS": rv.get("length_s", 2.0), "wet": rv.get("wet", 0.3),
                                                      "dry": rv.get("dry", 1.0), "lowpassHz": rv.get("lowpass_hz", 6000),
                                                      "predelayMs": rv.get("predelay_ms", 20)}, nch, loop), *F32)
        a, b = b, a
        dur = sb.probe_duration(a)
    if loop:  # seamless: crossfade the last x seconds into the head, drop the tail
        x = min(p["loop_crossfade_s"], dur / 4)
        if p.get("bar_s"):  # cut to whole bars + x first, so the loop is exactly n bars long
            n = math.floor((dur - x) / p["bar_s"])
            if n >= 1:
                dur = n * p["bar_s"] + x
                ff(a, b, "-t", f"{dur:.5f}", *F32)
                a, b = b, a
        # sfx_batch's graph (an asplit variant drops the crossfaded head)
        ff(a, b, "-filter_complex",
           f"[0]atrim=0:{dur - x:.5f},asetpts=N/SR/TB[a];[0]atrim={dur - x:.5f},asetpts=N/SR/TB[t];"
           f"[a]atrim=0:{x:.5f},asetpts=N/SR/TB[h];[a]atrim={x:.5f},asetpts=N/SR/TB[rest];"
           f"[t][h]acrossfade=d={x:.5f}:c1=tri:c2=tri[head];[head][rest]concat=n=2:v=0:a=1", *F32)
        a, b = b, a
    else:  # fades before the loudness gain: a click in the first ms must not set the peak-capped gain
        fi, fo = min(p.get("fade_in_s") or 0, dur / 2), min(p.get("fade_out_s") or 0, dur / 2)
        if fi or fo:
            fades = [f"afade=t=in:d={fi:.4f}"] if fi else []
            fades += [f"afade=t=out:st={dur - fo:.4f}:d={fo:.4f}"] if fo else []
            ff(a, b, "-af", ",".join(fades), *F32)
            a, b = b, a
    tp = p.get("true_peak_db", -1.0)
    if p.get("loudness_lufs") is None:
        gain = "anull"
    elif p.get("limiter"):  # full gain to the target, a peak limiter catches what passes the ceiling (dialogue)
        lufs, _ = sb.measure_loudness(a)
        gain = (f"volume={p['loudness_lufs'] - lufs:.2f}dB,"
                f"alimiter=limit={10 ** ((tp - 0.5) / 20):.5f}:attack=1:release=60:level=0")
    else:  # static gain capped at the true peak (sfx_batch's rule: one-shots keep their transients)
        gain = sb.loudness_filter(a, p["loudness_lufs"], tp)
    ff(a, dst, "-af", gain, *codec(p["format"], p.get("bit_depth") or 16))


def mix(layers: list[dict], tmp: Path) -> None:
    """layers: [{path, gain_db, offset_s, pan (-1 left .. 1 right)}] -> stereo 48 kHz float wav, as long as the
    longest layer. Constant-power pan; amix without normalisation, so gains are what you asked for."""
    ins, graph = [], []
    for i, ly in enumerate(layers):
        ins += ["-i", str(ly["path"])]
        th = (max(-1.0, min(1.0, ly.get("pan", 0.0))) + 1) * math.pi / 4
        gl, gr = math.sqrt(2) * math.cos(th), math.sqrt(2) * math.sin(th)
        graph.append(f"[{i}:a]aformat=sample_fmts=fltp:sample_rates=48000:channel_layouts=stereo,"
                     f"volume={ly.get('gain_db', 0.0)}dB,pan=stereo|c0={gl:.4f}*c0|c1={gr:.4f}*c1,"
                     f"adelay={int(ly.get('offset_s', 0.0) * 1000)}:all=1[l{i}]")
    graph.append("".join(f"[l{i}]" for i in range(len(layers))) +
                 f"amix=inputs={len(layers)}:normalize=0:duration=longest")
    sb.run(["ffmpeg", "-y", "-hide_banner", "-nostats", *ins, "-filter_complex", ";".join(graph), *F32, str(tmp)])


def concat(paths: list[Path], crossfade_s: float, tmp: Path) -> None:
    """Sequence files (stereo 48 kHz), each joined to the next with a crossfade of crossfade_s (0 = butt splice)."""
    ins, graph = [], []
    for i, p in enumerate(paths):
        ins += ["-i", str(p)]
        graph.append(f"[{i}:a]aformat=sample_fmts=fltp:sample_rates=48000:channel_layouts=stereo[s{i}]")
    if crossfade_s > 0:
        cur = "s0"
        for i in range(1, len(paths)):
            graph.append(f"[{cur}][s{i}]acrossfade=d={crossfade_s:.4f}:c1=qsin:c2=qsin[x{i}]")
            cur = f"x{i}"
        out = cur
    else:
        graph.append("".join(f"[s{i}]" for i in range(len(paths))) + f"concat=n={len(paths)}:v=0:a=1[cat]")
        out = "cat"
    sb.run(["ffmpeg", "-y", "-hide_banner", "-nostats", *ins, "-filter_complex", ";".join(graph),
            "-map", f"[{out}]", *F32, str(tmp)])


def _db(x: float) -> float | None:
    return round(20 * math.log10(x), 2) if x > 0 else None


def load(path: Path) -> tuple[np.ndarray, int]:
    """[samples, channels] float32 + rate; formats libsndfile cannot read (m4a, aac...) are decoded by ffmpeg."""
    try:
        return sf.read(str(path), always_2d=True, dtype="float32")
    except sf.LibsndfileError:
        tmp = path.parent / f".dec_{path.stem}.wav"
        try:
            ff(path, tmp, *F32)
            return sf.read(str(tmp), always_2d=True, dtype="float32")
        finally:
            tmp.unlink(missing_ok=True)


def analyze(path: Path, spectrogram: Path | None = None) -> dict:
    """Technical QA of one file: format, loudness (EBU R128), peaks, dynamics, spectrum, silence, loop seam."""
    probe = json.loads(subprocess.run(["ffprobe", "-v", "error", "-show_entries",
                                       "stream=codec_name,sample_rate,channels,bits_per_raw_sample,bit_rate:"
                                       "format=duration,bit_rate", "-of", "json", str(path)],
                                      capture_output=True, text=True).stdout or "{}")
    err = sb.run(["ffmpeg", "-hide_banner", "-nostats", "-i", str(path), "-af", f"{sb.PAD_SHORT},ebur128=peak=true",
                  "-f", "null", "-"])
    summ = err[err.rfind("Summary:"):]

    def grab(label: str, unit: str) -> float | None:
        m = re.search(rf"{label}:\s+(-?[\d.]+|-inf) {unit}", summ)
        return float(m[1]) if m and m[1] != "-inf" else None

    x, sr = load(path)
    mono = x.mean(axis=1)
    peak = float(np.abs(x).max()) if x.size else 0.0
    rms = float(np.sqrt(np.mean(x ** 2))) if x.size else 0.0
    # spectrum: mean power over 4096-sample frames
    n = 4096
    frames = mono[: len(mono) // n * n].reshape(-1, n) if len(mono) >= n else np.pad(mono, (0, n - len(mono)))[None]
    spec = (np.abs(np.fft.rfft(frames * np.hanning(n), axis=1)) ** 2).mean(axis=0)
    freqs = np.fft.rfftfreq(n, 1 / sr)
    total = float(spec.sum()) or 1e-20
    cum = np.cumsum(spec) / total
    top = spec.max() or 1e-20
    above = freqs[spec > top * 1e-6]  # -60 dB below the strongest bin
    env = np.abs(mono) > 10 ** (-50 / 20)
    lead = float(np.argmax(env) / sr) if env.any() else float(len(mono) / sr)
    trail = float(np.argmax(env[::-1]) / sr) if env.any() else 0.0
    # loop seam: level jump between the last and first 10 ms, and the sample step at the joint
    w = max(1, int(0.01 * sr))
    seam_db = None
    if len(mono) > 2 * w:
        r_end, r_start = np.sqrt(np.mean(mono[-w:] ** 2)), np.sqrt(np.mean(mono[:w] ** 2))
        if r_end > 0 and r_start > 0:
            seam_db = round(abs(20 * math.log10(r_end / r_start)), 2)
    # bursts: the loudest 10 ms against the median of the active signal (TTS / codec "pops")
    r10 = np.sqrt(np.convolve(mono ** 2, np.ones(w) / w, mode="same")) if len(mono) > w else np.abs(mono)
    active = r10[r10 > 10 ** (-45 / 20)]
    burst_db = burst_t = None
    if active.size:
        k = int(np.argmax(r10))
        burst_db, burst_t = round(20 * math.log10(r10[k] / np.median(active)), 1), round(k / sr, 2)
    st = (probe.get("streams") or [{}])[0]
    out = {
        "file": path.name, "format": st.get("codec_name"), "sampleRate": sr, "channels": x.shape[1],
        "bitDepth": st.get("bits_per_raw_sample"), "durationS": round(len(x) / sr, 3),
        "bitrateKbps": round(int((probe.get("format") or {}).get("bit_rate") or 0) / 1000) or None,
        "integratedLufs": grab("I", "LUFS"), "loudnessRangeLu": grab("LRA", "LU"), "truePeakDbtp": grab("Peak", "dBFS"),
        "samplePeakDbfs": _db(peak), "rmsDbfs": _db(rms),
        "crestFactorDb": round(20 * math.log10(peak / rms), 2) if rms > 0 and peak > 0 else None,
        "dcOffset": round(float(x.mean()), 6), "clippedSamples": int((np.abs(x) >= 0.999).sum()),
        "spectralCentroidHz": round(float((freqs * spec).sum() / total)),
        "rolloff85Hz": round(float(freqs[np.searchsorted(cum, 0.85)])),
        "bandwidthHz": round(float(above.max())) if above.size else None,
        "energyAbove8kHzPct": round(100 * float(spec[freqs >= 8000].sum()) / total, 2),
        "energyAbove12kHzPct": round(100 * float(spec[freqs >= 12000].sum()) / total, 2),
        "subBassBelow30HzPct": round(100 * float(spec[freqs < 30].sum()) / total, 2),
        "leadingSilenceS": round(lead, 3), "trailingSilenceS": round(trail, 3),
        "loopSeamLevelJumpDb": seam_db, "maxBurstDb": burst_db, "maxBurstAtS": burst_t,
        "loopSeamSampleStep": round(float(np.abs(x[0] - x[-1]).max()), 4) if len(x) else None,
    }
    if x.shape[1] == 2:
        l, r = x[:, 0], x[:, 1]
        den = math.sqrt(float((l ** 2).sum() * (r ** 2).sum()))
        out["stereoCorrelation"] = round(float((l * r).sum()) / den, 3) if den > 0 else None
    if spectrogram is not None:
        sb.run(["ffmpeg", "-y", "-hide_banner", "-nostats", "-i", str(path), "-lavfi",
                "showspectrumpic=s=1200x500:legend=1:scale=log:fscale=lin:mode=combined", str(spectrogram)])
    return out
