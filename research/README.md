# research

The scripts behind the numbers in the main README: how the matched real/generated sets were built, how the
AI-artifact detector was trained and how the forensic thresholds were calibrated. Results and method notes are in
[`../docs/results-notes.md`](../docs/results-notes.md).

| Script | What it does |
|---|---|
| `build_matched_set.py` | FSD50K clip → caption → MOSS-SoundEffect take of the same content (sound effects) |
| `build_matched_music.py` | real music clip → caption → ACE-Step take (music) |
| `build_matched_speech_mls.py` | Multilingual LibriSpeech utterance → same text, same language, cloned by MOSS-TTS (speech) |
| `../gateway/train_detector.py` | trains `gateway/ai_detector.joblib` with grouped cross-validation |
| `../gateway/calibrate_forensics.py` | sets the thresholds in `gateway/forensics_calibration.json` |
| `bench_tts.py`, `bench_eval.py`, `bench_pipeline.sh` | TTS engine benchmark (word accuracy, DNSMOS, UTMOSv2, detector) |
| `build_voices.py` | designs and selects the built-in voice library |

They were written before the project moved to Docker and start private workers from the original bare-metal layout
(one `uv` env per worker). They are kept as the record of the method; to rerun them, point them at the containers
(`--moss`, `--ace`, `--tts`, `--quality` URLs) or adapt the worker start-up. Datasets are not included: download
FSD50K and MLS yourself. `AFM_EXTRA_REAL_MUSIC` and `AFM_GENERATED_DIRS` add your own folders of real and generated
audio.
