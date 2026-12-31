# dialoguebank

Render speaker, locale and direction-bound dialogue banks with acoustic and placeholder QA.

Read when: batch-rendering dialogue lines bound to speakers, locales and delivery directions into `lines/<locale>/<id>.wav`, `bank.json` and `cues.json`.

## Script, speakers and checks

Supply either a `script` JSON file or inline `lines` (mutually exclusive; nonempty list where each line has `id` and nonempty `text`). Each line renders through `voice` (Kokoro on the processor for neutral English, requiring `onnxruntime` and `espeak-ng`; Qwen for directed or multilingual takes using `qwen_voice` and `instruction`). Unassigned speakers receive distinct voices automatically.

```sh
./art plan '{"goal":"dialoguebank","speakers":{"guide":{}},"lines":[{"id":"ready_01","speaker":"guide","locale":"en-US","text":"The recording is ready."}],"subtitle_format":"vtt","seed":17}' --save bank-01
```

Placeholder syntax (`placeholder_values`), cross-locale parity, cold starts, clipped endings and cue drift are always measured in `bank.json` and optionally gated via `max_placeholder_errors`, `max_cold_start_ms`, `max_clipped_endings` and `max_cue_drift_ms`.

## Review

Audition rendered lines at 1x speed and inspect bank.json for placeholder, cold-start, tail and cue flags.

Run `./art describe dialoguebank --full` for fields, defaults, outputs and requirements.
