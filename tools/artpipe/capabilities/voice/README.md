# voice

Render dialogue and timing cues.

Read when: synthesizing spoken dialogue (`voice.wav`, `audio.json`, `cues.json`) from text.

## Engines and usage

`kokoro` (default) runs on the processor for English with per-sentence cues (`speed` 0.5–2.0). `qwen` adds `language`, delivery `instruction` and single-cue takes (`device`: `auto`, `cpu` or `cuda`). List speakers with `./art route voice --full`:

```sh
./art plan '{"goal":"voice","text":"The recording is ready.","voice":"af_heart","seed":17}' --save line-01
./art doctor --job line-01
```

Use `pronunciations` to override spoken spellings without altering captions, or `reference` / `fit` to match a target duration or word anchors (fit adjusts timing only and does not clone voices). See [speech engines, timing and pronunciation](../../../../docs/artpipe/kinds/speech.md).

## Review

Audition pronunciation, cues and headroom.

Run `./art describe voice --full` for fields, defaults, outputs and requirements.
