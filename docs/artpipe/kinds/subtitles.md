---
audience: caller
covers: [tools/artpipe/subtitles*.py]
verified: 4f35f1ff4
---
# subtitles: timed text
Read when: turning cues into VTT, SRT or TTML

`kind=subtitles` is a pure-CPU stdlib step converting an Artpipe `cues.json` array (`[{"start": s, "end": e, "text": "..."}]`) into UTF-8 [W3C WebVTT](https://www.w3.org/TR/webvtt1/) (`subtitles.vtt`), SubRip (`subtitles.srt`) or [TTML](https://www.w3.org/TR/ttml2/) (`subtitles.ttml`).

## Usage and defaults

```sh
./art plan workflows/artpipe/subtitles.json
./art make subtitles '{"input":"path/to/cues.json","format":"srt","offset_ms":250}'
```

| Field | Required | Default | Notes |
| --- | --- | --- | --- |
| `input` | Yes | — | Path to `cues.json` or prior step reference (e.g. `@voice/cues.json`) |
| `format` | No | `vtt` | `vtt` (`.` decimal, WebVTT header), `srt` (`,` decimal, max `99:59:59,999`) or `ttml` |
| `structured` | No | `false` | Preserve metadata and line breaks. Always enabled for TTML. |
| `line_length` | No | `42` | Longest line in letters (a Chinese or Japanese letter counts as two), 10 to 200. A cue longer than two lines becomes several cues that share its time by length. `0` leaves the text as it is. Cues with word times or with their own line breaks in structured delivery stay whole. |
| `offset_ms` | No | `0` | Finite shift up to ±359,999,999 ms. Shifted times must stay nonnegative |

## Validation and limitations

- VTT and SRT round half up to integer milliseconds (`59.9995 s` -> `00:01:00.000`).
- Cue times must be finite and nonnegative. Each interval must remain positive after rounding. Overlaps are allowed if starts never decrease.
- Two short lines that both start with a dash (two people talking) stay two lines. Otherwise plain VTT and SRT flatten ASCII/Unicode line breaks (`\r`, `\n`, `\x0b`, `\x0c`, `\x85`, `\u2028`, `\u2029`) and strip C0/C1 control chars. Escape `&`, `<`, `>` in WebVTT and neutralize `-->` in SRT.

## Structured delivery

Use `{"goal":"subtitles","input":"input/cues.json","format":"ttml"}` or add `"structured":true` for WebVTT and SRT. Supply an array in seconds or wrap it in a document with an optional timebase and named regions.

```json
{"timebase":[1001,24000],"regions":{"top":[10,6,80,22]},"cues":[{"start":24,"end":72,"speaker":"Guide","language":"en","region":"top","text":"Look up.\nTwo moons.","words":[{"text":"Look","start":24,"end":33},{"text":"up","start":34,"end":42}]}]}
```

- `timebase` is seconds per unit as a fraction. Cue and word times are absolute, before offset. Each timed token must occur in text order inside the cue. Use a newline for a deliberate break and keep each line nonempty.
- Regions use [left, top, width, height] percentages. TTML stores geometry, language and speakers. Each timed word appears during its own span. Leave words out for continuous display. WebVTT uses named regions, height in lines, voice, language and word onsets. Player support varies. SRT carries line breaks only.
- Bundle `timing.json` with the text. It retains the original document including word ends and other fields a player may omit. Check the parsed cue ticks and maximum error in source units. Readback fails on changed text, collapsed intervals or drift beyond half an output tick. TTML uses a common tick clock for the timebase and offset. SRT and WebVTT use milliseconds.

## Known issues

The step preserves supplied word timing. It cannot infer word times or visemes from audio. See [transcript alignment](../../../tools/artpipe/capabilities/transcriptalign/README.md) and [lip sync](../../../tools/artpipe/capabilities/lipsync/README.md).
