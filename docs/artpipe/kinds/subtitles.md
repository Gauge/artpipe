---
audience: caller
covers: [tools/artpipe/subtitles*.py]
verified: 7752c897f
---
# subtitles: timed text
Read when: turning cues into WebVTT, SubRip (SRT) or Timed Text Markup Language (TTML)

`subtitles` runs on the processor using only the Python standard library to convert `cues.json` (`[{"start": s, "end": e, "text": "..."}]`) into UTF-8 `subtitles.vtt` (`format: "vtt"`, default), `subtitles.srt` (`srt`, max `99:59:59,999`) or `subtitles.ttml` (`ttml`). Fields and defaults: `./art describe subtitles`.

```sh
./art plan workflows/artpipe/subtitles.json
./art make subtitles '{"input":"path/to/cues.json","format":"srt","offset_ms":250}'
```

## Wrapping and validation

- `line_length` defaults to 42 characters (`0` leaves text unchanged; otherwise 10–200, counting Chinese/Japanese wide characters as 2). Cues exceeding two lines split proportionally by length; only structured and TTML output keeps cues with word timing or line breaks whole.
- `offset_ms` shifts times up to ±359,999,999 ms; cue times must be finite, nonnegative before and after the offset and non-decreasing in start time, and each cue must keep a positive duration after half-up millisecond rounding (VTT/SRT).
- Two short lines both starting with `-` stay two lines; otherwise plain VTT/SRT flattens line breaks, strips control characters, escapes `&`, `<`, `>` in VTT and neutralizes `-->` in SRT.

## Structured delivery

Set `format: "ttml"` or `"structured": true` (for VTT/SRT) to keep metadata and deliberate line breaks (`\n`, nonempty lines). Input may be a cue array or a document with fractional `timebase` (seconds per tick) and percentage `[left, top, width, height]` `regions`:

```json
{"timebase":[1001,24000],"regions":{"top":[10,6,80,22]},"cues":[{"start":24,"end":72,"speaker":"Guide","language":"en","region":"top","text":"Look up.\nTwo moons.","words":[{"text":"Look","start":24,"end":33},{"text":"up","start":34,"end":42}]}]}
```

Cue and word times are absolute before `offset_ms`, and timed tokens must appear in text order. TTML uses a common tick clock for `timebase` and `offset_ms` and stores regions, language, speakers and per-word spans (omit `words` for continuous text); WebVTT (milliseconds) stores regions, voice, language and word onsets (player support varies); SRT (milliseconds) keeps line breaks only. Bundle `timing.json` with the subtitle file to retain word ends and fields players may omit; readback fails on text changes, collapsed intervals or drift beyond half an output tick.

`subtitles` preserves supplied timing only; for audio alignment or mouth shapes see [transcript alignment](../../../tools/artpipe/capabilities/transcriptalign/README.md) and [lip sync](../../../tools/artpipe/capabilities/lipsync/README.md).
