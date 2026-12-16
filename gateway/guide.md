# Audio MCP — prompting and production guide

## Rules for agents (avoid loops)
- Generation tools assess every take and re-render up to 2 extra rounds by themselves; files come back best
  first. Use `files[0]`.
- Call a generation tool again only to fix a concrete problem, at most 1-2 times per asset, changing something
  (text, prompt, settings) - never the same call hoping for 'accept'.
- Speech: 'audible AI artifacts' is ~99 % for every open TTS (MOSS and Chatterbox measured): informational, not a
  reason to retry. Retry speech only for wrong words (character error rate) or distortion (DNSMOS).
- Music (ACE-Step) is usually 'borderline' on AI artifacts: usable.

## Workflow
1. Draft: generate 2-4 variants (`variants`), short and fast (sfx: default; music: `dit_model=acestep-v15-turbo` for sketches).
2. Pick by ear, keep the seed. Re-render the keeper at full quality with the same seed (music: xl-sft, 50 steps).
3. Fix, don't redo: `generate_music(task_type="repaint", src_audio=..., repainting_start/end)` for a bad section;
   `process_audio` for EQ / dynamics / length / loops / format; `mix_audio` to layer; `concat_audio` to sequence.
4. QA: `analyze_audio` (loudness, true peak, brightness, loop seam, spectrogram) before delivering.

## Words that help and words that hurt
| Model | Avoid | Why (evidence) | Prefer |
|---|---|---|---|
| Sound effects (MOSS) | crisp, sharp, bright, detailed transients, hi-fi, studio, 48 kHz | over-brightens into harsh hiss: 3.3x the real sound's brightness (measured, 64 matched sounds) | leave tone words out; `hifi="mild"` (default) adds the right amount |
| Sound effects (MOSS) | lo-fi, muffled, telephone, old recording, distant (unless wanted) | rendered literally dull: a "16 kHz" sound (heard + measured) | concrete materials and spaces: "oak", "iron", "stone hall", "close" |
| Sound effects (MOSS) | several events in one prompt | comes out blurry (heard in A/B) | one event per prompt, then `mix_audio` |
| Music (ACE-Step) | lo-fi, cassette, vinyl, tape | rendered as tape hiss and a muddy mix (heard) | "warm", "clean mix", "deep hall reverb" |
| Music (ACE-Step) | "no X", "without X" in the caption | the text encoder reads it as X (model docs + heard) | put X in `lm_negative_prompt` |
| Music (ACE-Step) | contradictory tempo / mood words | the model averages them (model docs) | set bpm / key / time signature explicitly |
| Speech (all) | digits, abbreviations, symbols | read wrongly (caught by the word-accuracy check) | spell out: "veintitrés", "doctor" |
| Speech (Chatterbox) | exaggeration > 0.8 | fast, unstable delivery (model docs) | 0.5 neutral, 0.7 expressive with cfg_weight 0.3 |
| Speech (all) | very long lines (> ~25 s) | prosody drifts | one sentence / short paragraph per line |

## Sound effects (MOSS-SoundEffect v2, 48 kHz mono, up to 30 s)
- Describe the **source + action + material + space + perspective**:
  "heavy oak door creaking open slowly, iron hinges, stone hall reverb, close perspective".
- One event per prompt. A compound sound (impact + debris + tail) comes out blurry: generate each layer and
  `mix_audio` them with offsets/gains.
- English, concrete nouns and verbs; adjectives for texture (wet, dry, metallic, crunchy, airy).
- Prompt wording matters more than settings: see "Words that help and words that hurt".
- `hifi="mild"` (default) adds light quality tags + a negative against muffled output: without tags the model is
  dull, the strong hi-fi tags overshoot (3.3x brighter than the real sound); mild measured closest to real.
- Negative prompt: what must not be heard — "music, speech, singing, modern machinery, electronic beep".
- Very short one-shots: ask 1-3 s; the model returns >= 4 s and the silence trim cuts it.
- Ambience loops: 20-30 s with `loop_crossfade_s` 1-3; use `channels=2` only if the game wants stereo beds.
- Low rumble under 30 Hz is common: `highpass_hz=30`.

## Music (ACE-Step 1.5, stereo 48 kHz, 10-600 s)
- **Caption** = genre + instruments + mood + production + tempo feel:
  "dark fantasy dungeon synth, mellotron choir pads, slow harpsichord melody, deep hall reverb, gothic, clean mix".
  Never write "no X" in the caption (the text encoder reads it as X); put unwanted things in `lm_negative_prompt`.
- **Lyrics** carry the structure: `[Intro] [Verse 1] [Pre-Chorus] [Chorus] [Bridge] [Instrumental] [Outro]`,
  descriptors allowed (`[Chorus - anthemic]`, `[Verse - whispered]`), 6-10 syllables per line, UPPERCASE to
  stress, (parentheses) for backing vocals. Instrumental: `[Instrumental]` (or section tags without words).
- **Metadata**: set bpm / keyscale / timesignature when you know them (game loops: always); otherwise the LM fills them.
- `write_song` turns a one-line idea (in English; set `vocal_language` for the lyrics) into caption + lyrics +
  metadata. Its lyrics are weak: better lyrics written by you (the client) + its caption/metadata work best; `refine_song_prompt` polishes yours;
  `describe_music` reverse-engineers an existing track into caption / bpm / key to imitate it.
- Models: `acestep-v15-xl-sft` best quality (50 steps, CFG 7, shift 3); `acestep-v15-turbo` fast (8 steps, no CFG).
  LM 1.7B default; `none` for exact control and speed.
- LoRA: `lora="<name>"` from `loras.json` (an adapter trained with ACE-Step's LoRA trainer; xl-sft only); `lora_scale` 0.5-1.0.
- Game loops: give bpm + timesignature and `loop_bars=true`: the loop is cut to whole bars and crossfaded.
- Cover/remix: `task_type="cover"`, `src_audio`, `audio_cover_strength` 0.3-0.5 big change, 0.7-0.9 subtle.
- extract / lego / complete need a *base* model (not downloaded on this server).

## Speech (Chatterbox Multilingual by default; MOSS-TTS v1.5 as `engine="moss"`)
- Just give `text` + `language`: a built-in voice is used (`gender` female/male), always the same per language.
- Always set `language` (es, en, fr...). Write the text as it should be read, with punctuation: commas, full
  stops, "?" and "!" drive the prosody. `[pause 0.8s]` inserts an exact pause. Numbers and abbreviations read
  best spelled out ("veintitrés", not "23").
- **Character voices** (a pirate captain, a tavern keeper...): the speech models take no style instructions,
  the voice comes only from a reference recording. Split the request: the *voice* goes to `design_voice`, the
  *words* go to `generate_speech`.
  1. `design_voice(description, language)`: description in English (gender, age, timbre, emotion, pace,
     accent, e.g. "old weathered pirate captain, deep gravelly male voice, slight rasp, jovial but menacing,
     Castilian Spanish accent from Spain"); `language` = the language the character speaks. The sample is
     spoken in that language, because Chatterbox clones the accent too (an English sample gives Spanish lines
     an English accent). Candidates come back best first; the accent is judged by ear.
  2. `save_voice(ref, name="capitan_pirata", language="es")`: kept permanently in the voice library (results
     expire after 30 days).
  3. `generate_speech(text="¡Arr! ¡Hola, marinero!", language="es", voice="capitan_pirata")` for every line.
  A saved voice is ONE portable .wav (sample + language, description, default exaggeration / cfg_weight in its
  metadata). Move files over plain HTTP, never as base64 through the model when you have a shell:
  | route | GET (download / view) | POST / PUT (upload) |
  |---|---|---|
  | `/files` | `/files/<job_id>/<file>`: a result | `POST /files?filename=x.wav`: any local audio input -> `ref` |
  | `/voices` | `/voices`: the library; `/voices/<name>.wav`: a voice | `PUT /voices/<name>.wav`: upload AND save |
  `curl -o voices/pirata.wav <server>/voices/pirata.wav` keeps a voice in the game's repo;
  `curl -T voices/pirata.wav "<server>/voices/pirata.wav"` brings it back (its settings
  travel inside the file; `?description=&exaggeration=&cfg_weight=&language=&gender=&overwrite=1` override).
  `curl --data-binary @musica.ogg "<server>/files?filename=musica.ogg"` -> ref for any tool.
  Deleting is only through the tools (`delete_voice`, `delete_files`).
  One voice can serve several characters (vary `exaggeration` per line, or pitch with process_audio).
  The most authentic accent is a real person's 10-15 s recording (`upload_audio` + `save_voice`), with their
  written permission to use their voice in the product.
- Delivery: `exaggeration` 0.7-1.0 for shouting / theatrical characters, ~0.5 calm; `cfg_weight` 0.3-0.4
  slower and more deliberate. Interjections are read as written: "¡Arr!" works, "¡Aaarrr!" less reliably.
  Write in the variety you want (Spain: vosotros, "os"). Deeper / rougher without regenerating: process_audio
  (pitch -1 to -2 semitones, EQ).
- Long scripts: one line per sentence or short paragraph in `generate_speech_batch`, then `concat_audio`.
- Dialogue for games: mono, -16 LUFS (default). Narration masters: wav 24-bit.

## Quality gate (`assess_quality`)
Answers "does this sound canned / AI / amateur?" for sfx, music and speech, with a verdict and the reasons:
- **Top end** (share of energy above 8 kHz): the main "canned" cue. AI audio that sounds muffled / "like 16 kHz"
  has almost none; calibrated on effects the user rejected by ear (38/40 pairs separated).
- **AI artifacts** (`aiArtifacts`, sfx and music), calibrated on 1,500 real FSD50K recordings vs this server's takes:
  *codec frame buzz* - neural decoders work in fixed frames (MOSS-SoundEffect 50/s, ACE-Step 25/s) and leave an
  amplitude modulation at exactly that rate, heard as buzz / phasing (real recordings never peak there); and
  *phasey stereo* in music (decorrelated highs). Each comes as "worse than N % of real recordings": rank takes by
  it and keep the lowest. As a gate it flags ~40 % of generated music at a 7 % false-alarm rate, but only the
  worst ~12 % of effects: the measures rank well (AUC 0.75-0.82) more than they decide.
  Smeared transients, pre-echo, spectral holes and tail shape were measured too and did not separate real from
  generated audio, so they are not used.
- **Audiobox Aesthetics** (Meta, 1-10): PQ polish, PC complexity, CE enjoyment, CU usefulness. It listens at 16 kHz,
  so it cannot hear the top end; a coarse score only (it rated generated music above real music).
- **Speech**: DNSMOS (naturalness and voice distortion, 1-5: robotic, metallic or buzzy voices score low) and a
  Whisper transcription: pass `expected_text` to get the error rate (mispronounced, skipped or invented words) and
  check the detected language.
- **Signal**: bandwidth (a top end stopping at 8-11 kHz is the classic "muffled AI" sound), dullness, clipping.
Workflow: render 3-4 variants, assess each, keep the best accepted one; regenerate when all are rejected.
Thresholds are calibrated on this server's output; trust your ears over a borderline verdict.

## Loudness targets
| Use | Integrated | True peak |
|---|---|---|
| Game sfx | -16 LUFS (peak-capped: sharp hits land lower) | -1 dBTP |
| Game ambience | -24 LUFS | -1 dBTP |
| Game music | -18 to -20 LUFS | -1 dBTP |
| Streaming (Spotify/YouTube) | -14 LUFS | -1 dBTP |
| Broadcast (EBU R128) | -23 LUFS | -1 dBTP |
| Podcast / game dialogue | -16 LUFS | -1 dBTP |
Gain is static (no limiter): a peaky one-shot stops at the true-peak ceiling. To get it louder, use
`process_audio` with a compressor first.

## Formats
Delivery masters: `wav` / `flac` with `bit_depth=24`. Game runtime: `ogg`. Web/preview: `mp3` or `opus`.
