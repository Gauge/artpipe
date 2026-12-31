# audio2midi

Transcribe one cleared instrument stem to MIDI and editable note data with Basic Pitch.

Read when: transcribing one cleared 16-bit PCM WAV instrument stem into MIDI (`notes.mid`), editable note JSON (`notes.json`) and a `symbolic.json` preview job using Basic Pitch on the processor.

## Setup and usage

Install the pinned Basic Pitch 0.4.0 wheel with `./art install audio2midi` (Artpipe verifies it and loads only the ONNX model). Plan the bundled template with `./art plan workflows/artpipe/audio2midi.json --inputs '{"stem":"input/stem.wav"}'`, or plan directly:

```sh
./art plan '{"goal":"audio2midi","input":"$stem","bpm":120,"grid":4,"seed":17}' --inputs '{"stem":"input/stem.wav"}' --save stem-midi
```

`bpm` sets the MIDI clock (no tempo detection); `grid` quantizes onset divisions per quarter note (`4` = sixteenth notes). Lower `activation` (default 0.25) or `min_ms` (60) for quieter or shorter notes; enable `overtones: true` when a quiet voice doubles an octave above. Scores in `notes.json` are uncalibrated activations; overlapping bends stay in JSON only (MIDI assumes ±2 semitones). Run `symbolic.json` through `symbolic` for a straight-pitch audition.

## Review

Compare original attacks and note tails. Listen for octave errors, harmonics, retriggers and bends.

Run `./art describe audio2midi --full` for fields, defaults, outputs and requirements.
