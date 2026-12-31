---
audience: caller
covers: [tools/artpipe/audioqa*.py]
verified: 4f35f1ff4
---
# audioqa: is this what was asked for
Read when: checking words, timing and loudness of audio

`audioqa` requires `input` and is a read-only step that inspects mono or stereo audio, writing `audioqa.json` and an optional `spectrogram.png` without modifying audio. It extends `wavcheck` with ITU-R BS.1770-4 loudness and true peak, spectral and onset loop continuity across the wrap, local ASR transcription (`faster-whisper-large-v3-turbo`), and LAION CLAP prompt similarity (`laion/larger_clap_general`).

```sh
./art run workflows/artpipe/audioqa.json
./art make audioqa '{"input":"input/line.wav","text":"System ready for departure.","max_wer":0.15,"spectrogram":true}'
./art make audioqa '{"input":"input/loop.wav","prompt":"Steady electric piano groove, 120 BPM.","bpm":120,"loop":true,"min_clap":0.20}'
```

- **Timing** accepts `expected_frames`, `expected_loop_samples` (exclusive end) and `expected_time_reference` in the delivered sample clock. Any mismatch or missing requested marker adds a warning. When FFmpeg/ffprobe decoding is used, inspect `technical.timing` for actual metadata, decoded length, skip samples and discard padding; a direct 16/24-bit WAV read without timing expectations omits `technical.timing`. For example, use `{"goal":"audioqa","input":"input/line.wav","expected_frames":96000,"expected_time_reference":48000}`. The QA step measures the complete file even if a shorter region is tagged for looping.
- **Technical** (always on): reuses `wavcheck` integrity, peak, RMS, clipping, mono downmix, and tempo grid checks, plus integrated LUFS (`min_lufs`, `max_lufs`), momentary/short-term LUFS maxima, 4x oversampled true peak (`max_true_peak_dbtp`), and silence ratios (`silence_threshold_dbfs`, `max_silence_ratio`).
- **Loop perception** (`loop=true`): checks `wavcheck` boundary jump (`max_loop_jump`), head/tail RMS imbalance (`max_loop_rms_diff_db`), tail/head spectral similarity (`min_loop_spectral_similarity`), wrap-seam spectral flux (`max_loop_seam_flux_ratio`), and onset continuity (`max_loop_onset_ratio`).
- **Speech** (`text` or `transcribe=true`): transcribes locally with `faster-whisper-large-v3-turbo` (MIT, under `models/audioqa/faster-whisper-large-v3-turbo` and `packages/audioqa`), returning per-word timestamps. With `text`, it also returns WER, missing/extra words, and substitutions (`max_wer`); `transcribe=true` alone does not return WER fields. Written numbers and fractions can be counted as wrong words.
- **Prompt adherence** (`prompt`): scores text-audio cosine similarity with `laion/larger_clap_general` (under `models/audioqa/clap-general`, deterministic 10 s chunks, `min_clap`).
- **Options and limits**: run `./art describe audioqa` for all options and defaults. Supports 16/24-bit and float32 WAV, Ogg Vorbis, Opus, FLAC, M4A and MP3. Decoded timing checks use FFmpeg and ffprobe. ASR (1.6 GB) and CLAP (0.8 GB) need local weights; `./art doctor` on your job names the install command.
