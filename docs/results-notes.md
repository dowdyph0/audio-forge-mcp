# Results notes (development log, 2026-10-26)

Goal: the MCP generates sfx, speech and music at professional quality, measures whether each take sounds
AI-made / canned and keeps only good takes, and never loses a job. Detectors are trained without human labels
on content-matched real (FSD50K CC0/CC-BY) vs generated pairs, both through the same delivery chain.

## Status
- [x] Reliability: persistent jobs, retries, worker restart/kill, supervised gateway (chaos-tested 18/18).
- [x] Speech (MOSS-TTS v1.5), voice design, quality worker (Audiobox, DNSMOS, Whisper, UTMOS info).
- [x] Forensic calibration (codec frame buzz 50/25 Hz, phasey stereo) in assess_quality.
- [x] Matched sets: sfx 600 (build_matched_set.py), music 150 (build_matched_music.py),
      speech 150 (build_matched_speech.py) -> ~/datasets/fsd50k/matched*/.
- [x] Hi-fi tag experiment (scratch hifi_experiment.py): pick the tags whose brightness is closest to real.
- [x] train_detector.py --matched --set {sfx,music,speech} [--audible] -> ai_detector.joblib keyed by kind.
- [x] assess_quality uses the detector for every kind (audibleArtifacts in the verdict, aiLikeness info).
- [x] Apply the winning hi-fi tags as the MCP default.
- [x] quality_gate on generation tools: assess every take, re-render with new seeds when all are rejected,
      return takes ranked best first.
- [x] End-to-end test on a test instance; stop test workers; memory + summary.

## Rules kept
Evaluate on matched pairs with grouped CV; drop non-artifact features (duration, stereo, onsets); report the
audible-only detector as the one that decides; never claim a number not measured.

## Results (2026-10-26)
Matched pairs: sfx 595, music 150 (mono: FSD50K is mono), speech 71 (clean-background English mostly).
Audible detector (decides when AUC >= 0.85): sfx AUC 0.90 (catches 49 % at 5 % false alarms), music 0.94 (73 %),
speech 0.78 (info only; Whisper CER + DNSMOS decide) -> v2 overnight (MLS, 8 langs, 1770 pairs): AUC 0.954, 73 % at 5 % FA, now decides. Full detector incl. > 16 kHz fingerprint: sfx 0.994, music
0.952, speech 0.866 (aiLikeness, info). Hi-fi tags: "mild" closest to real (centroid 2.3x vs 3.3x strong).
Top-end thresholds apply to effects only; music/speech flag only phone-like bandwidth.
Next if wanted: more speech pairs (other datasets / languages), speech-specific features (prosody), a corrective
EQ for MOSS brightness (still 2.3x real), retrain after generator changes (train_detector.py --matched --set ...).
