# videofoley

Spot region contacts against a clean first frame and place approved WAVs.

Read when: detecting motion contacts inside marked zones of a constant-rate MP4/WebM clip and placing trimmed 16-bit PCM WAV foley hits (`foley.wav`, `cues.json`).

## Usage and zone detection

Plan the bundled example with `./art plan workflows/artpipe/videofoley.json --inputs '{"video":"input/clip.mp4","tap":"input/tap.wav"}'`, or supply `video`, `samples` and `zones` (`rect: [x,y,w,h]` in `[0, 1]` first-frame fractions and zero-based `clips` indices):

```sh
./art plan '{"goal":"videofoley","video":"$video","samples":["$tap"],"zones":[{"rect":[0.42,0.75,0.16,0.12],"clips":[0]}],"threshold":0.06,"seed":17}' --inputs '{"video":"input/clip.mp4","tap":"input/tap.wav"}' --save clip-foley
```

`motion: true` (default; set false on blank backgrounds) tracks zone translation from the first frame, and `relative: true` subtracts whole-frame change to ignore cuts and flicker (`cooldown_ms` suppresses rapid retriggers). When no contacts cross `threshold`, the step writes a silent `foley.wav` with a warning in `cues.json`. Preview ends with the video and attenuates only to avoid clipping; edit `cues.json` placements before feeding `mixpreview` with the same ordered `samples`.

## Review

Compare first contact frames, extra hits, leading silence and truncated tails.

Run `./art describe videofoley --full` for fields, defaults, outputs and requirements.

## Known issues

- Contact detection can miss a step or place a cue a frame early when motion enters a region border; review placements in cues.json.
