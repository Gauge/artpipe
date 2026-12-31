# audio2midi

Transcribe one cleared instrument stem to MIDI and editable note data with Basic Pitch.

Install the pinned Basic Pitch 0.4.0 wheel with `./art install audio2midi`. Artpipe verifies it and reads only the ONNX model on CPU.
Use a single PCM16 WAV. BPM sets the MIDI clock. No tempo detection. Set grid to 4 for sixteenth-note starts.
Review notes.json for original seconds, frame and onset scores, bends in semitones and exported ticks. Scores are activations, not calibrated probabilities.
Lower activation or min_ms for quieter or shorter candidates. All detected notes stay editable. Overlapping notes keep bends in JSON only. MIDI assumes ±2 semitones.
Run symbolic.json with the symbolic plugin for a straight-pitch preview.
Plan with `./art plan workflows/artpipe/audio2midi.json --inputs '{"stem":"input/stem.wav"}'`.

## Example brief

```json
{"goal": "audio2midi", "input": "$stem"}
```

Bind each `$name` slot with `./art plan BRIEF --inputs '{"name":"relative/path"}'`, using the slot name without `$` and a path relative to the checkout.

## Options

See `./art describe audio2midi --full` for the full contract.

| Field | Accepts | Default or requirement | Notes |
| --- | --- | --- | --- |
| `input` | `audio` | Required |  |
| `bpm` | `num` · 4 to 1000 | `120` |  |
| `grid` | `int` · 1 to 960 | `null` | Optional onset divisions per quarter note. |
| `activation` | `num` · 0 to 1 | `0.25` |  |
| `onset` | `num` · 0 to 1 | `0.5` | Split sustained pitches at onset peaks. |
| `min_ms` | `num` · at least 0 | `60` |  |
| `overtones` | `bool` | `false` | Keep faint notes that sit on an overtone of a louder note below. Off, they are left out. Turn it on when a quiet voice doubles another one an octave or more above. |
| `bends` | `bool` | `true` |  |

## Outputs

Primary file `notes.mid` via `python`.

| File | Type | Bundle eligible |
| --- | --- | --- |
| `notes.mid` | `midi` | Yes |
| `notes.json` | `notes` | Yes |
| `symbolic.json` | `job` | Yes |

## Checks

| Check | Requirement |
| --- | --- |
| `note_track` | Structural |

## Requirements

| Requirement | Value |
| --- | --- |
| Packages | `numpy`, `scipy`, `onnxruntime` |

## Resource estimates

| VRAM (MiB) | RAM (MiB) | Disk (MiB) | Seconds |
| --- | --- | --- | --- |
| 0 | Unknown | Unknown | Unknown |

## Review

Compare original attacks and note tails. Listen for octave errors, harmonics, retriggers and bends.

Use `./art describe audio2midi --full` for integrity overrides.
