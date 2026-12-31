# lipsync

Time mouth shapes against spoken audio.

Read when: generating timed Rhubarb mouth cues (`A`–`H` plus rest `X` in `mouth.json`) from spoken audio, or animating a 2D portrait to speak.

## Setup and cue timing

Install on Linux x86-64 with `./art setup --tools lipsync`, or test with `./art run workflows/artpipe/lipsync.json`. Pass a 16-bit PCM WAV (≥10 ms) or `@voice`, plus optional English `transcript` or non-overlapping `cues` (mutually exclusive; both require `recognizer: "pocketSphinx"`; use `"phonetic"` without text for other languages):

```sh
./art plan '{"goal":"lipsync","input":"$audio","preview":true,"seed":17}' --inputs '{"audio":"output/voice/voice.wav"}' --save lip-cues
```

Set `speech_end` (seconds, e.g. from `transcriptalign`) to hold rest `X` after the last spoken word instead of relying on the energy tail estimate. `preview: true` writes `preview.png` and `preview.webm` with sound (needs `ffmpeg` and `PIL`).

## Talking portraits

Supply `face` with `preview: true` (needs face-points weights, `cv2`, `scipy`, `torch`, `onnxruntime`, `safetensors`; animals/creatures also need SAM 3 and a graphics card). The face and mouth are located automatically (`mouth_box` overrides; `mouth_in_face` fails if the mouth falls outside the face). Prefer a closed-mouth source picture on realistic faces (`clear_drawn_mouth: true` replaces a closed mouth; open mouths are always closed first). Inspect `mouths.png` and `metadata.face` in `mouth.json`.

## Review

Look at mouths.png: the mouth sits on the lips, follows the tilt of the head and leaves no trace of the old one. Scrub closures and pauses against the dialogue. Check noise for false motion.

Run `./art describe lipsync --full` for fields, defaults, outputs and requirements.

## Known issues

- Trailing noise or breaths after speech can trigger spurious mouth movement unless speech bounds are trimmed or supplied.
- Visual lip tracking struggles on mouths under 16 px, profile views or full beards.
