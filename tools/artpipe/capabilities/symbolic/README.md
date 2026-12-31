# symbolic

Write a multitrack MIDI score and render synchronized instrument stems.

Compose chords first: pick a bar-by-bar chord progression and write one 1-bar section named after each chord (`Dm`, `Bb`, `F`, `C`) so quarter-note `[start, duration, key, velocity]` entries stay within `0..beats` of that bar (960 ticks per quarter, MIDI keys 0–127, velocities 1–127).
Give every part a named role and General MIDI `program` (`0` piano, `11` vibraphone, `12` marimba, `24` nylon guitar, `32` acoustic bass, `45` pizzicato strings, `46` harp, `48` strings, `73` flute; `drums: true` selects GM channel 10 percussion such as `36` kick, `37` side-stick, `38` snare, `42` closed hat, `70` shaker). Always write a `bass` and at least one chord accompaniment part that follow each bar's chord tones alongside `lead`.
For calm and urgent game loops (`workflows/artpipe/chains/chain_music.json`), add an urgent rhythmic ostinato (`pulse`, plus optional `drums`) following the exact same chord sections, then combine calm vs urgent `stems/NAME.wav` in `adaptive`.
Default `synth: "soundfont"` renders FluidR3Mono GM (MIT) via TinySoundFont (MIT; `./art install symbolic`), and `loop: true` wraps ringing releases across the loop point without altering the 48 kHz mono PCM16 bar-grid length. Notes stop at their written duration. Set `synth: "additive"` for computed harmonic tones, which ignore `program` (`harmonics`, `gain`, `attack_ms`, `release_ms`). Optional `events` (`{"bar":1,"meter":[3,4],"bpm":130}`) change meter at bar starts or tempo at quarter offsets. Their `bar` counts from zero after repeats are expanded. Set `loop: false` for a piece that plays once. `score.json` lists section boundaries and the sample bounds of each note. Run `./art models symbolic-soundfont` for licence details.

## Example brief

```json
{"goal": "symbolic", "bpm": 120, "meter": [4, 4], "instruments": {"lead": {"program": 11, "gain": 0.34}, "bass": {"program": 32, "gain": 0.24}, "chords": {"program": 46, "gain": 0.22}, "pulse": {"program": 45, "gain": 0.28}}, "sections": [{"name": "Dm", "bars": 1, "notes": {"lead": [[0, 1, 62, 82], [1, 1, 65, 78], [2, 1.9, 69, 86]], "bass": [[0, 1.9, 38, 82], [2, 1.9, 45, 76]], "chords": [[0, 0.95, 50, 70], [1, 0.95, 53, 66], [2, 0.95, 57, 72], [3, 0.95, 53, 64]], "pulse": [[0, 0.45, 50, 88], [0.5, 0.45, 57, 74], [1, 0.45, 62, 82], [1.5, 0.45, 57, 74], [2, 0.45, 50, 88], [2.5, 0.45, 57, 74], [3, 0.45, 65, 82], [3.5, 0.45, 57, 74]]}}, {"name": "Bb", "bars": 1, "notes": {"lead": [[0, 1.5, 70, 82], [1.5, 0.5, 69, 76], [2, 1.9, 65, 80]], "bass": [[0, 1.9, 46, 82], [2, 1.9, 41, 76]], "chords": [[0, 0.95, 58, 70], [1, 0.95, 62, 66], [2, 0.95, 65, 72], [3, 0.95, 62, 64]], "pulse": [[0, 0.45, 46, 88], [0.5, 0.45, 53, 74], [1, 0.45, 58, 82], [1.5, 0.45, 53, 74], [2, 0.45, 46, 88], [2.5, 0.45, 53, 74], [3, 0.45, 62, 82], [3.5, 0.45, 53, 74]]}}, {"name": "F", "bars": 1, "notes": {"lead": [[0, 1, 65, 80], [1, 1, 69, 78], [2, 1.9, 72, 86]], "bass": [[0, 1.9, 41, 82], [2, 1.9, 48, 76]], "chords": [[0, 0.95, 53, 70], [1, 0.95, 57, 66], [2, 0.95, 60, 72], [3, 0.95, 57, 64]], "pulse": [[0, 0.45, 41, 88], [0.5, 0.45, 48, 74], [1, 0.45, 57, 82], [1.5, 0.45, 48, 74], [2, 0.45, 41, 88], [2.5, 0.45, 48, 74], [3, 0.45, 60, 82], [3.5, 0.45, 48, 74]]}}, {"name": "C", "bars": 1, "notes": {"lead": [[0, 2, 67, 80], [2, 1.9, 64, 78]], "bass": [[0, 1.9, 48, 82], [2, 1.9, 43, 78]], "chords": [[0, 0.95, 55, 70], [1, 0.95, 60, 66], [2, 0.95, 64, 72], [3, 0.95, 60, 66]], "pulse": [[0, 0.45, 48, 88], [0.5, 0.45, 55, 74], [1, 0.45, 64, 82], [1.5, 0.45, 55, 74], [2, 0.45, 48, 88], [2.5, 0.45, 55, 74], [3, 0.45, 60, 84], [3.5, 0.45, 55, 76]]}}]}
```

## Options

See `./art describe symbolic --full` for the full contract.

| Field | Accepts | Default or requirement | Notes |
| --- | --- | --- | --- |
| `bpm` | `num` · 4 to 1000 | Required |  |
| `meter` | `list` | `[4, 4]` |  |
| `events` | `list` | `[]` | Strictly increasing {bar,quarter?,bpm?,meter?} inside the score (must set bpm 4..1000 or meter). Zero-based bar in the expanded score, quarter offset within it. Change meter only at quarter 0. |
| `instruments` | `object` | Required | Nonempty map of up to 15 melodic parts and at most one drums=true part (drums alone allowed; case-insensitive unique names starting with a letter using letters, digits, _ or -; every part needs at least one note). Fields: {program? (0..127), drums?, harmonics?, gain?, attack_ms?, release_ms?}. |
| `sections` | `list` | Required | Ordered {name,bars (>=1),repeat? (>=1),notes} with non-overlapping per-key notes by instrument as [start,duration,key,velocity] fitting the section. |
| `synth` | `str` · `"soundfont"`, `"additive"` | `"soundfont"` | Instrument renderer: sampled General MIDI SoundFont or computed harmonic tones. |
| `guitar_body` | `bool` | `false` | Sound font only: add wooden body and take away the pickup tone on guitars (programs 24 and 25). |
| `velocity_lowpass` | `bool` | `false` | Sound font only: a low-pass that makes a softly played part duller. |
| `loop` | `bool` | `true` | Wrap ringing note releases across the loop point into the start of each stem. |

## Outputs

Primary file `score.mid` via `python`.

| File | Type | Bundle eligible |
| --- | --- | --- |
| `score.mid` | `midi` | Yes |
| `score.json` | `score` | Yes |
| `mix.wav` | `audio` | Yes |

## Checks

| Check | Requirement |
| --- | --- |
| `bar_grid` | Structural |

## Requirements

| Requirement | Value |
| --- | --- |
| Packages | `numpy` |

## Resource estimates

| VRAM (MiB) | RAM (MiB) | Disk (MiB) | Seconds |
| --- | --- | --- | --- |
| 0 | 140 | 24 | 2 |

Measured on the following device classes.

| Vendor | Type | VRAM (GiB) | Architecture | Shared memory |
| --- | --- | --- | --- | --- |
| amd | cpu | Unknown | x86_64 | Yes |

## Review

Compare markers and note releases with the rendered stems. Check polyphonic headroom.

Use `./art describe symbolic --full` for integrity overrides.

## Known issues

- SoundFont release tails can ring past the stop boundary; check loop endings and pad bars when needed.
