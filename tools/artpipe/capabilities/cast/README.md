# cast

Render a recurring synthetic speaker and compare lines to the approved anchor.

Read when: generating recurring lines for one synthetic speaker matched to an approved voice anchor.

## Consent, setup and usage

Only clone a voice whose owner agreed: use an approved synthetic PCM anchor (such as `@sample` from `voice`) or a recording with documented speaker consent. Install once with `./art setup --tools cast` then `./art install cast` (4.1 GB). Keep `anchor`, `speaker`, `transcript` and `seed` fixed across recurring runs (`workflows/artpipe/cast.json`):

```sh
./art plan '{"goal":"cast","speaker":"attendant","anchor":"$audio","transcript":"The ferry leaves at noon. Please have your ticket ready when you board.","lines":[{"id":"arrival","text":"The next ferry arrives at noon.","language":"English"}],"seed":17}' --inputs '{"audio":"output/voice/voice.wav"}' --save cast-lines
```

Runs on the processor by default (`device: "cuda"` locks the graphics card for synthesis). `cast.json` scores speaker cosine similarity, pitch, level, pace and eSpeak phoneme error against Whisper recognition (character distance for Japanese; optional `min_similarity` and `max_phone_error` gate the worst line).

## Review

Audition each WAV against the anchor at normal speed. Check names, phrasing, delivery and locale.

Run `./art describe cast --full` for fields, defaults, outputs and requirements.
