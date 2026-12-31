# videocut

Trim, join, crossfade, speed-change or reverse video clips and PNG frame sequences.

Read when: trimming, joining, dissolving, retiming or reversing MP4/WebM clips, `frames.json` sequences or PNG frame folders on the processor (requires `ffmpeg` and `ffprobe`).

## Timeline and options

Pass ordered inputs in `clips`. Omit `cuts` to apply `start`, `end`, `speed` and `reverse` across every clip in order, or supply `cuts` (`[{clip, start, end, speed, reverse}]`, zero-based `clip` index) for multi-cut assembly and reordering:

```sh
./art plan '{"goal":"videocut","clips":["$clip_a","$clip_b"],"crossfade_s":0.25,"seed":17}' --inputs '{"clip_a":"output/a/frames.json","clip_b":"output/b/frames.json"}' --save joined
```

Different input sizes fit to even output dimensions (within 5% crops slightly at two sides; larger mismatches get black bars). `crossfade_s` dissolves overlapping frames and cosine-crossfades embedded audio (`keep_audio: true` preserves audio in `audio.wav` and `video.mp4`).

## Outputs and limits

Writes `video.mp4`, lossless `frames/` (preserving transparency while MP4 composites onto `background`), `frames.json` and `videocut.json`. Speed changes resample discrete frames without optical flow; chain `interpolate` for smooth slow motion.

## Review

Watch video.mp4 at target fps across every cut and dissolve; check frame pacing, aspect framing and audio continuity.

Run `./art describe videocut --full` for fields, defaults, outputs and requirements.
