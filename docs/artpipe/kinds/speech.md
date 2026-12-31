---
audience: caller
covers: [tools/artpipe/sound.py, tools/artpipe/capabilities/voice/]
verified: 7752c897f
---
# Speech: engines, timing and pronunciation
Read when: choosing a voice engine, fitting speech to a length or setting pronunciations

Fields, defaults and memory needs: `./art describe voice --full`.

```sh
./art make voice '{"text":"System ready. Proceed to the next checkpoint.","voice":"bf_emma","speed":0.98}'
./art make voice '{"engine":"qwen","text":"準備完了です。","language":"Japanese","voice":"Ono_Anna","instruction":"Calm, clear delivery.","seed":101}'
```

- `kokoro` (default): runs on the processor, English only, `speed` 0.5–2.0, 510 phonemes per sentence, deterministic, one cue per sentence (`af_heart`, `af_bella`, `af_sarah`, `am_michael`, `am_fenrir`, `bf_emma`, `bm_george`, `bm_fable`).
- `qwen`: takes `language` and delivery `instruction`, writes one cue per take (`Ryan`, `Aiden`, `Ono_Anna`, `Sohee`, `Vivian`, `Serena`, `Dylan`, `Eric`, `Uncle_Fu`).

## Fitting speech and pronunciation

`voice` (`text`) and `transcriptalign` (`input` plus `text` or `cues`) accept a `reference` WAV or `fit` object (`reference` and `fit.seconds` are mutually exclusive). A reference supplies timing only; the voice or recording supplies the speaker.

```sh
./art plan '{"goal":"voice","text":"The pier is clear.","pronunciations":{"pier":"peer"},"reference":"input/guide.wav","fit":{"leading_ms":40,"trailing_ms":80,"min_seconds":1,"max_seconds":5}}'
./art plan '{"goal":"transcriptalign","input":"input/take.wav","text":"The pier is clear.","fit":{"seconds":2.4,"anchors":[{"word":1,"source":0.41,"at":0.48}]}}'
```

- `pronunciations` maps case-sensitive written words to spoken spellings while keeping written text in captions.
- `fit.seconds` defaults to take duration, bounded by `min_seconds`/`max_seconds`; `leading_ms`/`trailing_ms` pad inside that target. `anchors` pin zero-based aligned words (or characters) at `at` seconds (optional measured `source` onset; anchor both sides of a pause, keep anchors increasing and interval tempo in 0.5–2.0).
- `voice` keeps `original.wav` beside `voice.wav`; `transcriptalign` writes `fitted.wav`; both update `cues.json` and log edits in `audio.json`/`alignment.json`. `voice` estimates anchor onsets from activity inside sentence cues, which can drift in pauses; audition consonants and mouth cues near cuts. Fit uses FFmpeg `atempo` and does not clone voices.

## Optional Qwen tools on Linux

`./art comfy voice` builds SoX NG (GCC + Make), fetches a pinned FlashAttention 2 kernel and tests all nine preset speakers (`--sox-only` uses SDPA); add `--apply` to snapshot and activate under `packages/qwen-tools/` without touching ComfyUI or `packages/voice/`, and `./art comfy rollback SNAPSHOT --voice-only` to revert. FlashAttention requires PyTorch 2.11+cu128 on Linux x86-64 with SM 8.0+; other PyTorch builds use SDPA automatically (use `--sox-only`). `speech.log` splits import, queue, load and first-render times.
