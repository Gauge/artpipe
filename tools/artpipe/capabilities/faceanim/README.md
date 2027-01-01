# faceanim

Make a 3D head speak and blink on a WAV timeline. Makes the jaw and blink shapes a head lacks.

Read when: animating a `+Z`-facing 3D GLB head to speak and blink on a 16-bit PCM WAV timeline.

## Engines and head requirements

The [example recipe](../../../../workflows/artpipe/faceanim.json) requires Kokoro and Rhubarb.

- **`engine: "default"` / `"rhubarb"`:** requires `@lipsync` mouth cues or `@voice/cues.json`. Uses existing jaw/blink morph targets (`shapes: "auto"` default, `"make"` replaces, `"file"` creates none) or cuts `Jaw` and `Blink` (`jawOpen`, `eyeBlinkLeft`, `eyeBlinkRight`) automatically when eyes and mouth are visible; a shapeless head without a visible mouth is refused until `marks` (`mouth`, `width`, `chin`, `eyes` in `front.png` fractions) are supplied. On animals or creatures, inspect `front.png` and supply `marks`.
- **`engine: "wav2arkit"`:** predicts 52 ARKit blendshapes directly from audio on the processor (no `cues` needed; requires setup stage `cli` (see `./art setup --tools --stage cli --help`). Preview installation with `./art install --component wav2arkit --dry-run`, 404 MB, Apache-2.0). Refuses heads without ARKit mouth morph targets.

## Clips, ramps and checks

`name` adds or replaces one clip; `expression_name` writes `expressions` to a separate clip on the same WAV clock. `X` uses only an explicit `X` mapping, never `*`. `ramp_ms` crossfades adjacent cues (capped at half a cue; zero uses one sample). `jaw` must name a target in `mapping` and `blink` must name a key in `expressions`; `timing.json` checks keys against the WAV clock (`jaw`, `blink`, `min_jaw_rms`, generated `shapes`); audition alignment at 1x speed.

## Review

Look at the open mouth and the closed eyes from the front and from the side. Review jaw closures, blinks and expression changes with the source WAV at 1×.

Run `./art describe faceanim --full` for fields, defaults, outputs and requirements.
