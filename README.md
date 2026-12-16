# audio-forge-mcp

**Self-hosted sound effects, music and speech for AI agents, with automatic quality control.**

An [MCP](https://modelcontextprotocol.io) server that lets an LLM agent (Claude, or any MCP client) generate game-ready
audio on a local GPU: sound effects, full songs, multilingual speech and designed voices. It does not just render and
return: every take is **measured**. Takes that sound broken or obviously AI-made are rejected, re-rendered with new
seeds, and the best one comes back first.

Built and tested on an **NVIDIA DGX Spark** (GB10, aarch64, CUDA 13). I used it to produce the audio for my own
games.

```mermaid
flowchart LR
    A[LLM agent<br/>MCP client] -->|MCP over HTTP| G[gateway<br/>27 tools, jobs, ffmpeg DSP,<br/>AI-artifact detector]
    G --> M[moss<br/>MOSS-SoundEffect v2]
    G --> C[ace<br/>ACE-Step 1.5]
    G --> T[tts<br/>MOSS-TTS v1.5 +<br/>VoiceGenerator]
    G --> X[chatterbox<br/>Chatterbox Multilingual]
    G --> Q[quality<br/>Audiobox Aesthetics, DNSMOS,<br/>UTMOSv2, Whisper]
```

## What makes it different

**1. A quality gate that does not need human labels.**
Generated audio has tell-tale artifacts: a dull or over-bright top end, codec-frame buzz, phasey stereo. I built a
detector for them without labelling anything by hand. Each real recording (CC0/CC-BY clips from
[FSD50K](https://zenodo.org/records/4060432), [Multilingual LibriSpeech](https://huggingface.co/datasets/facebook/multilingual_librispeech)
for speech; for music also a few tracks of my own, not distributed) is paired with a generated clip of *the same content*. Both go through the same delivery chain, so the
model can only learn the artifacts, not the content or the codec. The detector uses only *audible* features, and I
evaluated it with grouped cross-validation (no speaker or clip in both train and test):

| Kind | Matched pairs | AUC (audible features) | Caught at 5 % false alarms |
|---|---|---|---|
| Sound effects | 595 | 0.90 | 49 % |
| Music | 150 | 0.94 | 73 % |
| Speech (8 languages) | 1,770 | 0.954 | 73 % |

Generation tools run every take through it. Speech also has to pass word accuracy (Whisper CER) and distortion
(DNSMOS) checks. When every take is rejected, the gateway re-renders with new seeds, then returns the takes ranked best
first.

**2. A prompting guide backed by measurements, not folklore.** For example, "crisp / bright / hi-fi" in a MOSS prompt
makes effects **3.3x brighter** than the real sound (spectral centroid, 64 matched prompts). The "mild" tag set the
gateway applies by default lands closest to real. In ACE-Step, writing "no X" in a caption produces X. The guide is
served to the agent as a tool (`get_prompting_guide`), so it prompts well from the first call. See
[`gateway/guide.md`](gateway/guide.md).

**3. Reliability for long jobs.** Every generation is a persistent job, and agents poll it with `get_job`. Jobs survive
a gateway restart. A worker that hangs or crashes is restarted and its job retried. Idle workers unload their model so
the GPU memory is really freed. I fault-injection tested this (killing workers mid-render): 18/18 jobs recovered.

## Tools (27)

| Area | Tools |
|---|---|
| Sound effects | `generate_sound_effect`, `generate_sound_effects_batch` |
| Music | `generate_music` (text2music, repaint, cover, LoRA), `write_song`, `refine_song_prompt`, `describe_music` |
| Speech | `generate_speech`, `generate_speech_batch`, `design_voice`, `save_voice`, `list_voices`, `download_voice`, `delete_voice` |
| Editing (ffmpeg) | `process_audio` (EQ, dynamics, trims, loops, loudness), `mix_audio`, `concat_audio` |
| Analysis | `analyze_audio` (LUFS, true peak, loop seam, spectrogram), `assess_quality` |
| Jobs and files | `get_job`, `cancel_job`, `list_jobs`, `download_audio`, `upload_audio`, `disk_usage`, `delete_files` |
| Help | `get_options`, `get_prompting_guide` |

## Quick start

Requirements: Docker with the NVIDIA Container Toolkit and a CUDA 13 capable GPU. ~60 GB of disk for the models. I
developed it on a DGX Spark (aarch64); the images target CUDA 13 wheels and should build on x86-64 too, but I have not
tested that.

```bash
git clone https://github.com/dowdyph0/audio-forge-mcp && cd audio-forge-mcp
mkdir -p data && docker compose up -d --build     # first build compiles flash-attn for ACE-Step: be patient
curl http://localhost:8770/health
```

Then point your MCP client at `http://localhost:8770/mcp`. For Claude Code:

```bash
claude mcp add --transport http audio http://localhost:8770/mcp
```

Models download from Hugging Face on first use into `data/hf` (ACE-Step checkpoints into `data/models/ace-step`).
Outputs, uploads and saved voices live in `data/`. Settings are in [`.env.example`](.env.example).

The gateway has **no authentication** and binds to `127.0.0.1` by default. To expose it, put a reverse proxy with auth
in front (Caddy, nginx, Cloudflare Access...) and set `PUBLIC_URL`.

## Layout

```
gateway/     MCP server, jobs, ffmpeg DSP (dsp.py), forensic measures (forensics.py), trained detector,
             prompting guide, built-in voice library
workers/     one container per model family; each loads its model on demand and exits when idle
research/    how the detector was built: matched-pair builders, training, calibration, TTS benchmark
docs/        results notes
```

The music and sound-effect workers install **my DGX Spark forks** of the upstream projects, pinned to a commit:
[ACE-Step-1.5 `dgx-spark`](https://github.com/dowdyph0/ACE-Step-1.5/tree/dgx-spark) (flash-attn build for the GB10,
torchcodec on aarch64, memory-aware scoring) and [MOSS-TTS `dgx-spark`](https://github.com/dowdyph0/MOSS-TTS/tree/dgx-spark)
(MOSS-SoundEffect v2 on CUDA 13).

## Reproducing the detector

The scripts in [`research/`](research/) rebuild the matched sets, retrain the detector and recalibrate the forensic
thresholds. They need a running instance and the public datasets (FSD50K, MLS). Results and method notes:
[`docs/results-notes.md`](docs/results-notes.md).

## Licenses

This code: [Apache-2.0](LICENSE). The models are downloaded at runtime under their own licenses. All of them allow
commercial use, but check each one before you ship audio. Attributions are in [NOTICE](NOTICE). Chatterbox embeds
Resemble AI's imperceptible Perth watermark in every file it renders. The built-in voices are synthetic (designed with
MOSS-VoiceGenerator from a text description). No real person's voice is cloned.
