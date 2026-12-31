---
audience: caller
covers: [tools/artpipe/acestep.py, tools/artpipe/sound.py]
verified: 7752c897f
---
# Plan music
Read when: choosing an audio engine for music

Run `./art route music` to compare machine fit and licences, and `./art describe music` for fields:

```sh
./art plan '{"goal":"music","prompt":"Acoustic folk quartet with guitar, fiddle and upright bass","bpm":120,"key":"G major","seconds":24,"seed":301}'
```

- `acestep_base` (Apache-2.0, default): preserves sung lyrics better than XL; fits 8 GB cards at default `seconds: 24` (check longer takes with `./art doctor`).
- `acestep_xl` (Apache-2.0): hits the requested key more often on instrumentals (no key gain on sung takes); requires a 16 GB card and 22 GB system memory.
- `acestep` / `acestep_turbo` (Apache-2.0): faster drafts with looser raw tempo lock.
- `stable_audio` (`<$1M/yr` commercial revenue cap + Gemma terms): fast instrumentals or ambience.

`stable_audio` needs `prompt` and refuses `tags`, `style`, `lyrics`, `key`, `bpm` and `language`. For ACE-Step, supply exactly one nonempty `prompt`, `tags` or `style`, plus `lyrics` for vocals. Pin `key`, `bpm`, `seconds` and `seed`, and set `language` (e.g. `"es"`, `"de"`) for non-English lyrics (defaults to `"en"`). Budget `seconds` by bars (up to 4 intro bars, ~2 per lyric line and a fade; ~45–50 s for a 4-line ballad or 28–32 s for 5 pop lines) and check `words` in `audio.json`.

ACE-Step renders up to 4 takes (set `take_select: "single"` for one draft), keeping the best by sung words, key, length and tempo (pitch-shifted ≤2 semitones); songs add a processor word check per take. Raw silent/noise-floor takes are rejected into `rejected_takes` (failing if all are silent; faint room-tone effects stay with a warning). Audition every kept take and check `warnings` in `audio.json` (mixed styles can blend and fast tempos can slow). See [audio](audio.md) for endings, tempo stretch and source edits (`repaint`, `extend`, `stems`).
