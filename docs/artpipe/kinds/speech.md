---
audience: caller
covers: [tools/artpipe/sound.py, tools/artpipe/capabilities/voice/]
verified: 4f35f1ff4
---
# Speech: engines, timing and pronunciation
Read when: choosing a voice engine, or fitting a line to a length

```sh
./art make voice '{"text":"System ready. Proceed to the next checkpoint.","voice":"bf_emma","speed":0.98}'
./art make voice '{"engine":"qwen","text":"準備完了です。","language":"Japanese","voice":"Ono_Anna","instruction":"Calm, clear delivery.","seed":101}'
```

- `kokoro` (default) runs on the processor, English only, `speed` 0.5 to 2.0, and writes one cue per sentence. Voices: `af_heart`, `af_bella`, `af_sarah`, `am_michael`, `am_fenrir`, `bf_emma`, `bm_george`, `bm_fable`. A sentence can hold 510 phonemes. The same line always sounds the same.
- `qwen` takes a `language` and an `instruction` for the delivery, and writes one cue for the take. Speakers: `Ryan`, `Aiden`, `Ono_Anna`, `Sohee`, `Vivian`, `Serena`, `Dylan`, `Eric`, `Uncle_Fu`. `./art describe voice --full` gives its memory need.

## Fitting speech

`voice` and `transcriptalign` accept a `reference` WAV for total duration or a `fit` object (`reference` and `fit.seconds` are mutually exclusive). `voice` requires `text`; `transcriptalign` requires `input` and either `text` or a `cues` input. A reference supplies timing only. The original voice or input recording supplies the speaker. Without either option, timing is unchanged.

```json
{"goal":"voice","text":"The pier is clear.","pronunciations":{"pier":"peer"},"reference":"input/guide.wav","fit":{"leading_ms":40,"trailing_ms":80,"min_seconds":1,"max_seconds":5}}
{"goal":"transcriptalign","input":"input/take.wav","text":"The pier is clear.","fit":{"seconds":2.4,"anchors":[{"word":1,"source":0.41,"at":0.48}]}}
```

- `pronunciations` replaces whole written terms with case-sensitive spoken spellings before synthesis. Captions retain the written text.
- `fit.seconds` defaults to the take duration. Optional minimum and maximum durations bound that target. Leading and trailing silence are extra pads inside it. Existing pauses stretch with the take.
- Each anchor pins a zero-based aligned word (character for character alignment) at `at` seconds. Supply `source` in seconds for a measured onset. Otherwise the step uses its own alignment. Voice estimates from activity within sentence cues. Anchor both sides of a pause to control its length. Keep anchors increasing and interval tempo between 0.5 and 2.
- Voice keeps `original.wav` beside the adjusted `voice.wav`. Transcriptalign writes `fitted.wav` and leaves the input intact. Both update `cues.json`. The `fit` section of `audio.json` or `alignment.json` records cuts, time stretch, trimmed or padded samples, rounding residuals and duration error. Residuals describe the edit clock. Check actual consonants and mouth cues against playback, especially near cuts. Activity estimates can drift in pauses. Fit uses FFmpeg atempo and does not clone voices.

## Optional Qwen tools on Linux

`./art comfy voice` builds SoX NG with GCC and Make, downloads a pinned FlashAttention 2 kernel and renders all nine preset speakers in isolation. Use `--sox-only` for SDPA. Both paths require the existing Qwen model and voice packages.
Add `--apply` to snapshot the environment and activate the tested tools under `packages/qwen-tools/`. The command leaves ComfyUI's venv and `packages/voice/` untouched. Use `./art comfy rollback SNAPSHOT --voice-only` to restore just the previous selection.
The FlashAttention kernel fits only PyTorch 2.11+cu128 on Linux x86_64 with SM 8.0 or newer. On any other PyTorch, such as the 2.14.1+cu130 of ComfyUI's environment, a voice take uses SDPA automatically at comparable speed; there `./art comfy voice` ends with an error that names `--sox-only`, so use that. Other platforms are refused without it. `speech.log` records import, queue, load and first-render times separately.
