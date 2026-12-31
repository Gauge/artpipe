---
audience: caller
covers: [tools/artpipe/acestep.py, tools/artpipe/sound.py]
verified: 4f35f1ff4
---
# Plan music
Read when: choosing an audio engine for music

Use `./art route music` to compare fit and rights. ACE-Step Base (`acestep_base`) is the Apache-2.0 default
and preserves sung words better than XL. `acestep_xl` hits the requested key more often for instrumentals
(with no key gain on sung takes) and requires a 16 GB card and 22 GB system RAM. On an 8 GB card, `doctor`
uses the Base measurement at the default `seconds: 24` or shorter; longer takes need their own fit check.
`acestep` / `acestep_turbo` trades raw tempo lock for speed. `stable_audio` suits instrumentals or ambience
and carries a `<$1M/yr` commercial revenue cap.

A music brief supplies exactly one nonempty `prompt`, `tags` or `style`, with `lyrics` for singing. Set `key`, `bpm`,
`seconds` and `seed` explicitly for a reproducible request. Set `language` (such as `"es"` or `"de"`)
for non-English singing, because `lyrics` otherwise defaults to `"en"`. Budget `seconds` by musical
bars—allowing up to four bars for an intro, two per lyric line and a fade (around `45–50` s for a
four-line slow ballad or `28–32` s for five pop lines)—and check `words` in `audio.json`.

ACE-Step renders up to four takes and keeps the best by sung words, key, length and tempo (pitch-shifted
by at most two semitones). Key and length checks can still disagree with independent listening, so audition
the result and read `warnings` in `audio.json` for anything that remains off. Songs add a CPU word check
per take. Set `take_select: "single"` for one quick draft take.

Artpipe checks raw audio before gain. A take with only a faint noise floor uses one of the existing
attempts and stays out of selection; read `rejected_takes` in `audio.json` for its seed and measurements.
If every take is silent, the step fails. A batch keeps its audible takes and warns about faint ones.
A sound effect of faint, even noise, such as room tone, is kept with a warning.

Mixed styles can blend together and fast tempos can slow down. [Full audio guide](audio.md) covers engines,
endings, tempo correction and source edits (`repaint`, `extend`, `stems`).
