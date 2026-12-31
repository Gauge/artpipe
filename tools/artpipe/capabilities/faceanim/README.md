# faceanim

Make a 3D head speak and blink on a WAV timeline. Makes the jaw and blink shapes a head lacks.

Plan with `./art plan workflows/artpipe/faceanim.json --inputs '{"face":"input/head.glb"}'` (with Kokoro and Rhubarb installed).
Pass a GLB head that faces +Z, a PCM16 WAV and (for the default Rhubarb engine) `@lipsync` mouth cues or `@voice/cues.json` sentence cues. Sentence text matches literally.
What a head needs: for `engine:"wav2arkit"` (CPU 52-ARKit curves directly from audio, no cues required; install with `./art setup --tools --stage cli` and `./art install --component wav2arkit`, 404 MB, Apache-2.0), the head must already carry ARKit mouth morph targets (such as `jawOpen`, `mouthLowerDownLeft`/`Right`, `mouthUpperUpLeft`/`Right`, `mouthClose`, `mouthPucker`, or Artpipe `charrig` paired names); a head without ARKit mouth shapes is refused with a clear error pointing to the default Rhubarb engine. For the default Rhubarb engine, a head either brings a jaw morph target (including glTF 2.0 sparse morph accessors from Blender) or gets jaw and blink shapes cut automatically when eyes and mouth are visible (or supplied via `marks`); a shapeless head with no visible mouth is refused until `marks` are given.
A head without shapes gets them: name `Jaw` in mapping and `Blink` in expressions (also jawOpen, eyeBlinkLeft, eyeBlinkRight). The skin parts along the line between the lips and the movement fades out towards cheeks and neck. Teeth and tongue that are pieces of their own go along, closed skin gets a dark inside. An eyeball gets closed by its modelled lids or by lids made for it, and a painted or sculpted eye closes to a line.
Where no mouth or no eyes are found, or the mouth does not fit the eyes, nothing is stretched and a warning says so. Look at `front.png` and give `marks`.
The face finder reads human and humanlike faces. On an animal, a creature or any face it does not recognise, eyes and mouth come from an uncertain word search that can pick the wrong place, and a warning says so for the mouth. For such a head look at `front.png` first and give `marks`. `timing.json` lists what was made under `shapes`.
Shapes of the file are played as they are, with a warning when a jaw parts no lips, folds the skin, or a blink squashes an eyeball. `shapes:"make"` replaces them.
The new clip drives every matching active node, preserving other default weights. Keys use seconds and weights in [0,1]. Expression endpoints hold.
Mouth shapes return to zero at gaps and at the end of speech. Zero ramp uses one audio sample. Longer ramps stop at half a cue.
`timing.json` checks exported keys against the WAV clock. Set `jaw` for active-cue RMS and `blink` for keyed timestamps. `min_jaw_rms` measures the quietest active jaw cue in linear full-scale units.
RMS can detect silence, but speech alignment still needs playback review.
Set name to replace a single clip. Add expression_name to separate expressions from speech. Both keep the WAV duration and record their target masks in animation.extras.targets. For additive playback subtract rest weights. Positive ramps crossfade adjacent active cues. X uses only an explicit X mapping, never the wildcard.

## Example brief

```json
{"goal": "faceanim", "input": "$face", "audio": "$audio", "cues": "$cues", "mapping": {"X": {}, "A": {}, "*": {"Jaw": 0.5}}, "expressions": {"Blink": [[0, 0], [0.1, 1], [0.2, 0]]}, "jaw": "Jaw", "blink": "Blink"}
```

Bind each `$name` slot with `./art plan BRIEF --inputs '{"name":"relative/path"}'`, using the slot name without `$` and a path relative to the checkout.

## Options

See `./art describe faceanim --full` for the full contract.

| Field | Accepts | Default or requirement | Notes |
| --- | --- | --- | --- |
| `input` | `glb` | Required |  |
| `audio` | `audio` | Required |  |
| `cues` | `mouthcues` or `cues` | Optional | Required for the default Rhubarb/cues engine; omitted when engine is wav2arkit. |
| `name` | `str` | `null` | Add or replace this named clip. Omit to append Face without overwriting an existing clip. |
| `expression_name` | `str` | `null` | Write expressions as a separate named clip on the same WAV clock, replacing it if present. |
| `mapping` | `object` | `{"X": {}, "A": {}, "B": {"Jaw": 0.2}, "C": {"Jaw": 0.5}, "D": {"Jaw": 0.9}, "E": {"Jaw": 0.45}, "F": {"Jaw": 0.2}, "G": {"Jaw": 0.2}, "H": {"Jaw": 0.4}, "*": {"Jaw": 0.4}}` | Cue labels to {shape: weight}. Use {} for rest or * as a fallback label. |
| `shapes` | `str` · `"auto"`, `"make"`, `"file"` | `"auto"` | auto plays the shapes of the file and makes a jaw or blink shape that is missing. make replaces those of the file. file makes none. |
| `marks` | `object` | `null` | Where the face is, for a head the finder cannot read: mouth [x,y], width, chin [x,y], eyes [[x,y],[x,y]], as shares of front.png from its top left. |
| `expressions` | `object` | `{}` | Independent shape names to increasing [seconds, weight] keys. |
| `ramp_ms` | `num` · at least 0 | `0` |  |
| `jaw` | `str` | `null` | Mouth target for per-cue WAV RMS checks. |
| `blink` | `str` | `null` | Expression target to verify against the audio clock. |
| `min_jaw_rms` | `num` · 0 to 1 | `null` |  |
| `engine` | `str` · `"default"`, `"rhubarb"`, `"wav2arkit"` | `"default"` | Speech curve engine: default/rhubarb uses mouth cues; wav2arkit predicts 52 ARKit blendshapes from audio on CPU. |

## Outputs

Primary file `face.glb` via `python`.

| File | Type | Bundle eligible |
| --- | --- | --- |
| `face.glb` | `glb` | Yes |
| `timing.json` | `timing` | Yes |

## Checks

| Check | Requirement |
| --- | --- |
| `jaw_rms` | >= `min_jaw_rms` |

## Requirements

| Requirement | Value |
| --- | --- |
| Packages | `PIL`, `cv2`, `numpy`, `scipy` |

## Resource estimates

| VRAM (MiB) | RAM (MiB) | Disk (MiB) | Seconds |
| --- | --- | --- | --- |
| 0 | 2048 | 60 | 15 |

Measured on the following device classes.

| Vendor | Type | VRAM (GiB) | Architecture | Shared memory |
| --- | --- | --- | --- | --- |
| amd | cpu | Unknown | x86_64 | Yes |

## Review

Look at the open mouth and the closed eyes from the front and from the side. Review jaw closures, blinks and expression changes with the source WAV at 1×.

Use `./art describe faceanim --full` for integrity overrides.
