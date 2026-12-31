# transcriptalign

Align spoken audio to word or character timings and flag transcript mismatches.

Read when: aligning a 16-bit PCM WAV speech recording to word or character timestamps (`alignment.json`, `cues.json`) and flagging transcript mismatches.

## Engines and usage

Supply `input` and either `text` or `cues` (optional `language`, `unit` `auto`/`word`/`char`). The default `engine: "whisper"` runs local `faster-whisper-large-v3-turbo` (MIT, on the processor by default; check dependencies with `./art doctor --plan transcriptalign`). Choose `engine: "energy"` for speech-activity timing without AudioQA weights (cannot verify words or run error/mismatch gates).

```sh
./art plan '{"goal":"transcriptalign","input":"$audio","text":"The recording is ready.","seed":17}' --inputs '{"audio":"output/voice/voice.wav"}' --save align-line
```

Set `max_error_rate`, `max_mismatches` or `min_matched_ratio` (requires `whisper`) to gate transcript accuracy. Supply `reference` or `fit` (`seconds`, `min_seconds`, `max_seconds`, `leading_ms`, `trailing_ms`, `anchors`; tempo 0.5–2.0; requires `ffmpeg`) to also write time-fitted `fitted.wav`.

## Review

Audition audio against cues.json and inspect alignment.json mismatches for dropped, swapped or extra tokens.

Run `./art describe transcriptalign --full` for fields, defaults, outputs and requirements.

## Known issues

- Without word recognition, rough activity-based alignment can start a cue inside a leading pause.
