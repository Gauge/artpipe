---
audience: caller
covers: [tools/artpipe/sound.py, tools/artpipe/acestep.py, tools/artpipe/music_tempo.py, tools/artpipe/music_ending.py, tools/artpipe/song_words.py]
verified: 7752c897f
---
# audio: sound effects and music
Read when: generating a sound effect, ambience or music from words

`audio` supports `sfx` (default), `music`, `generate`, `repaint`, `extend` and `stems`. Check `./art route music` and `./art describe music` (or `audio`) for fields, defaults and machine fit. Goals add checks: `foley` (one effect), `ambienceloop` (looped bed) and `score` (bar-grid music with `bpm` and `bars`).

## Engines and rights

- **`sfx` / `audio` `mode=sfx`:** `stable_audio` default (48 kHz stereo; Stable Audio Community `<$1M/yr` revenue limit + Gemma terms; 0.05–180 s, default 3 s) or `moss` (Apache-2.0 mono).
- **`music` `engine=acestep_base` (default):** Apache-2.0 2B model (50 steps, CFG 6.0, 1–180 s, default 24 s; ~10 GB install, ~12.6 GB system memory; 180 s leaves almost no spare VRAM on a 16 GB card). Preserves sung lyrics reliably and supports `repaint`, `extend` and `stems`.
- **`music` `engine=acestep_xl`:** Apache-2.0 4B Turbo (`./art install --component acestep_xl`, ~18.5 GiB weights; needs 16 GB graphics card and 22 GB system memory; `generate` mode only). Hits requested keys more often on instrumentals, with no key advantage on sung takes. `plan` and `doctor` report fit under `alternative`; the engine never switches automatically.
- **`music` `engine=acestep` / `acestep_turbo`:** Apache-2.0 2B Turbo (8 steps, CFG 1.0; faster drafts/edits, looser raw tempo before time-stretch; adds Turbo checkpoint for ~14.8 GB total with edits).
- **`music` `engine=stable_audio`:** `<$1M/yr` + Gemma; fast instrumental/ambient beds (~5.5 GiB video memory), smears vocals.
- **[symbolic](../../../tools/artpipe/capabilities/symbolic/README.md):** processor SoundFont (MIT + BSD-2-Clause) for exact bar-grid loops and stems.

```sh
./art plan '{"goal":"audio","mode":"sfx","prompt":"Short crisp mechanical switch click, close dry recording, clean decay.","seconds":2.0,"seed":201}'
./art plan '{"goal":"music","prompt":"Upbeat acoustic folk ensemble at 124 BPM in G major with guitar, fiddle, upright bass and brushed snare.","seconds":16,"seed":301}'
./art install --dry-run --component acestep_xl
```

## Tempo, key, endings and take selection

- Inline tempo, key and meter in `prompt`, `tags` or `style` (e.g. `"172 BPM in D minor"`, `"waltz in 3/4"`) are parsed when `bpm`, `key` or `beats_per_bar` are omitted. ACE-Step normalizes `Eb`/`D#` to `E♭` and `Db` to `C#`; reports keep your spelling.
- One-shot `music` defaults to `ending=auto` (omit with source edits, `trim_db` or `trim_start`): Artpipe generates extra material to match or fade out cleanly (~2 bars, ≥3 s where length permits), delivering songs that finish early at actual length with a warning (`audio.json` records `ending` and internal silences). Use `ending=cut` for beds cut or looped later.
- Every `music` render measures tempo and key into `audio.json` (`asked_bpm`, `measured_bpm`, `tempo_corrected`, `asked_key`, `measured_key`, `key_relation`). An unclear tempo or key gives `null`. Rhythmic takes more than 4% off `asked_bpm` (within 0.60x–1.75x) are pitch-preserving time-stretched via `rubberband` (or `atempo`).
- ACE-Step renders up to 4 takes, stopping on the first matching key (or relative), tempo (within 4%), length and sung words; otherwise it keeps the best (words, key, length, tempo), shifting pitch up to 2 semitones (`unshifted.wav` kept; `takes_summary`, `key_action` and kept `seed` in `audio.json`). Drums, noise, batches and `take_select="single"` run one take; `stable_audio` retries only for missed key. See [music](music.md).
- `loop=true` finds a smooth join preserving opening attacks. One-shot effects accept `trim_start: true` (cuts leading audio below −58 dB of peak) or `trim_db` (trims both ends); loops reject both.
- With `stable_audio`, describe falling drops for rain (a wooden roof can add dry knocks), try `"steps": 16` for crickets (default 8), and describe ongoing motion instead of `"dry"`/`"tight"` which can cut to silence after 0.1 s.

## Lyrics and ACE-Step source edits

Supply one of `prompt`, `tags` or `style`; add structured `lyrics` (`[Verse]`, `[Chorus]`) for vocals. `words` in `audio.json` checks recognised lyrics on the processor (`./art install transcriptalign`; unchecked without it, and `repaint`/`extend` check only changed-region `lines`). When retrying songs, a take that lost most words wins only if every take failed, and word recognition can still miss or mishear single words.

Source edits (`repaint`, `extend`, `stems` on `acestep_base`/`acestep`/`acestep_turbo`) require `./art setup --tools --stage acestep` and a 1–180 s, 48 kHz 16-bit PCM WAV:

```sh
./art setup --tools --stage acestep
./art make music '{"mode":"repaint","input":"input/cue.wav","region":[2,4],"prompt":"Soft bridge","seed":92}'
./art make music '{"mode":"stems","input":"input/cue.wav","stems":["bass","drums"],"prompt":"Acoustic jazz groove","seed":93}'
```

`mode: "stems"` generates new layers against the input (`@layers` for mix, `@layers/stem_bass.wav` per layer). Audition alignment, tempo stability and vocal pronunciation by ear.
