# voicefill

Replace a word or sentence in a voice recording in its own voice while keeping all surrounding audio bit-exact.

Read when: replacing a spoken word, phrase or sentence in a dry mono or stereo PCM WAV recording in the same speaker's voice while keeping surrounding audio bit-exact.

## Consent and usage

Only voices whose owner agreed may be cloned: obtain and record explicit speaker consent before running `voicefill` on any human recording.

Supply `input` (PCM16/24/32 WAV), `find`, `replace`, and optional `alignment` (`@transcriptalign` `alignment.json`; auto-aligned with `faster-whisper` when omitted), `transcript` and 1-based `occurrence`:

```sh
./art plan '{"goal":"voicefill","input":"$recording","find":"channel three","replace":"channel seven","seed":17}' --inputs '{"recording":"input/take.wav"}' --save punch-in
./art doctor --job punch-in
```

`voicefill` snaps word edges to local 10 ms acoustic valleys, synthesizes `replace` with `Qwen3-TTS 0.6B Base` (`models/voice/base`, Apache-2.0, `device: "cuda"` default or `"cpu"`), trims silence (`trim_db`), matches loudness and pan, and crossfades inside the replaced span (`fade_ms`).

## Integrity and limits

All PCM bytes before and after the replaced span copy raw without float round-trip (`outside_unchanged: true` in `voicefill.json`). Use dry dialogue stems only: background music or heavy reverb drops out during the span, and coarticulated words or rapid single-syllable punch-ins can still show inflection shifts.

## Review

Confirm speaker cloning consent is on file, audition voice.wav across both splice boundaries on headphones for natural prosody, loudness match and click-free joins, and verify outside_unchanged is true in voicefill.json.

Run `./art describe voicefill --full` for fields, defaults, outputs and requirements.

## Known issues

- Dry dialogue takes only: background ambience or music present in the input recording drops out during the replaced span.
- Prosody and pitch contour come from the full-take clone prompt, so an isolated one-word punch-in inside rapid speech may differ slightly in inflection.
