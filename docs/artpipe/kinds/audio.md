---
audience: caller
covers: [tools/artpipe/sound.py, tools/artpipe/acestep.py, tools/artpipe/music_tempo.py, tools/artpipe/music_ending.py, tools/artpipe/song_words.py]
verified: 4f35f1ff4
---
# audio: sound effects and music
Read when: generating a sound effect, an ambience or music from words

`audio` modes include `sfx` (default), `music`, `generate`, `repaint`, `extend` and `stems`.
The aliases `music` and `sfx` set the defaults below.

| Step / option | Engine | Defaults and ranges | Licence and notes |
| --- | --- | --- | --- |
| `audio` `mode=sfx` / `sfx` | `stable_audio` (default), `moss` | `seconds=3` (`0.05–180`), `loop=false`, `seed=42` | Stable Audio Community (`<$1M/yr` revenue limit) + Gemma; fast stereo 48 kHz foley (`moss` is Apache-2.0 mono) |
| `music` / `audio` `mode=music` | `acestep_base` (default) | `seconds=24` (`1–180`), `bpm=120`, `key="C major"`, `beats_per_bar=4` | Apache-2.0; 50-step CFG 6.0 2B DiT (~10 GiB VRAM on 16 GB, runs on 8 GB at default length), sings vocals and lyrics, tight tempo lock, plus WAV repaint, extend and stems |
| `music` `engine=acestep_xl` | `acestep_xl` (installable option) | `seconds=24` (`1–180`), 8-step CFG 1.0 | Apache-2.0; 4B XL Turbo + Qwen3 (`./art install --component acestep_xl`, ~18.5 GiB weights), hits the asked key more often on instrumentals, generate mode only |
| `music` `engine=acestep` | `acestep` / `acestep_turbo` (option) | `seconds=24` (`1–180`), 8-step CFG 1.0 | Apache-2.0; fast 2B Turbo AIO for quick drafts and edits, looser raw tempo lock before time-stretch |
| `music` `engine=stable_audio` | `stable_audio` (option) | `seconds=24` (`0.05–180`), 8-step LCM CFG 1.0 | Stable Audio Community (`<$1M/yr` revenue limit) + Gemma; fast instrumental and ambient beds (~5.5 GiB VRAM), smears vocals |
| `symbolic` (`./art route symbolic`) | CPU FluidR3Mono SoundFont | exact `bpm`, `beats_per_bar`, `sections`, `stems` | MIT + BSD-2-Clause; exact bar-grid loops and stems on CPU |

A new default `music` install downloads about 10.0 GB. `repaint`, `extend` and `engine=acestep` add the Turbo checkpoint (about 14.8 GB total).

**Choosing Base vs XL:** Use `acestep_base` (the default) for songs with lyrics; it preserves sung words much more reliably than XL. Choose `engine=acestep_xl` for instrumental pieces when hitting the exact musical key matters (XL shows no key advantage on sung takes). XL needs a 16 GB card (~13.8 GB VRAM) and 22 GB system RAM; Base uses about 12.6 GB system RAM and fits smaller cards at default length. Pieces up to 180 s use the same system RAM as 30 s, though 180 s on a 16 GB card leaves almost no spare VRAM. `plan` and `doctor` report XL fit under `alternative`; the engine never changes by itself.

```sh
./art plan '{"goal":"audio","mode":"sfx","prompt":"Short crisp mechanical switch click, close dry recording, clean decay.","seconds":2.0,"seed":201}'
./art plan '{"goal":"music","prompt":"Upbeat acoustic folk ensemble at 124 BPM in G major with guitar, fiddle, upright bass and brushed snare.","seconds":16,"seed":301}'
./art plan '{"goal":"music","engine":"stable_audio","prompt":"Instrumental ambient synth pad and muted pulse, steady 80 BPM, no vocals.","seconds":12,"loop":true,"seed":302}'
./art install --dry-run --component acestep_xl
```

`./art route music` lists the available ways and their fit. `./art describe music` lists the fields and defaults. Goals add checks: `foley` one effect, `ambienceloop` a bed that loops, `score` music on a bar grid (`bpm` and `bars`).

## Tempo, key, non-silent endings and `audio.json`

- Inline BPM, musical key and meter in `prompt`, `tags` or `style` (for example `"172 BPM in D minor"` or `"waltz in 3/4"`) are parsed automatically when `bpm`, `key` or `beats_per_bar` are omitted.
- ACE-Step receives `Eb major` and `D# major` as `E♭ major`, and `Db major` as `C# major`. Reports keep your spelling.
- Generated one-shot `music` uses `ending=auto` to end at the requested length. Omit `ending` with source edits, `trim_db` or `trim_start`. Models often finish early, so Artpipe requests a longer take and adds or removes whole bars between similar passages while keeping the model's ending. Where nothing matches, and in songs whose words must stay whole, the piece fades out over about two bars (at least 3 s, less in a very short piece). So does a take that stops while still loud. A song that finishes early is delivered at its real length with a warning. `audio.json` records what was done under `ending` and lists internal silences; an unexplained silence counts as a fault when comparing takes. `ending=cut` stops at the asked length for a bed cut or looped later.
- Every `music` render measures output tempo and key and records requested vs measured values in `audio.json`: `engine`, `asked_bpm`, `measured_bpm`, `raw_measured_bpm`, `tempo_corrected`, `tempo_stretch_ratio`, `asked_key`, `measured_key` and `key_relation`. When a rhythmic take misses `asked_bpm` by more than `4 %` (within `0.60×–1.75×`), pitch-preserving `rubberband` (or `atempo`) time-stretching corrects the tempo before final trim or loop extraction.
- ACE-Step stops at the first of up to four takes that matches key (or its relative), tempo (within 4 %), length and sung words. Otherwise the best take is delivered (words first, then key, length and tempo) and warnings name what is off. It shifts pitch by at most 2 semitones towards the asked key (`unshifted.wav` holds the unshifted take). `audio.json` records `takes_summary`, `key_action` and the kept `seed`. If a later take fails, the best so far is delivered. Drums, noise, batches and `take_select="single"` render one take. `stable_audio` makes further takes only for a missed key. Plan timing allows for four takes with word checks. See [music](music.md).
- Direct `music` and `sfx` steps with `loop=true` search for a smooth join at the requested duration while keeping strong opening attacks intact. One-shot effects accept `trim_start: true` (cuts a start quieter than −58 dB of the peak; `audio.json` records how much) or `trim_db` (for example `-50`, trims both ends); loops reject both.
- With `stable_audio`, describe falling drops for rain (a wooden roof can add dry knocks) and try `"steps": 16` for crickets (default 8). Words like "dry", "tight" and "clean decay" can go silent after 0.1 s; describe motion instead (for example "ringing glass chime" or "pebbles rolling to rest").

## ACE-Step 1.5 options and source edits

Supply one of `prompt`, `tags` or `style`. Omit `lyrics` for instrumental music, or pass structured lyrics (`[Verse]`, `[Chorus]`) to sing. `words` in `audio.json` counts recognised lyrics and warns when most are missing. When a song is retried for key or ending, a take that lost most words never wins, and among takes in the asked key the one with the most words wins; warnings name any traded key or ending. Word recognition runs on CPU using `audioqa`'s speech recogniser and can miss or mishear single words. Without it (`./art install transcriptalign`), plan and result state that words were not checked. `repaint` and `extend` count only `lines` inside the changed region, even with whole-song `lyrics`.

Source edits (`repaint`, `extend`, `stems`, supported on `acestep_base`, `acestep` and `acestep_turbo`) use the `packages/acestep` environment (`./art setup --tools --stage acestep`) on a 1–180 s, 48 kHz PCM16 WAV:

```sh
./art setup --tools --stage acestep
./art run workflows/artpipe/music-acestep.json
./art make music '{"tags":"Piano trio","bpm":100,"key":"D minor","seconds":24,"seed":60417}'
./art make music '{"style":"Acoustic duet","lyrics":"Follow the river home","language":"en","seconds":12,"seed":91}'
./art make music '{"mode":"repaint","input":"input/cue.wav","region":[2,4],"prompt":"Soft bridge","seed":92}'
```

With `"mode":"stems","stems":["bass","drums"]`, Lego generates new layers against the input (`@layers` for the mix, `@layers/stem_bass.wav` for a layer). Verify musical alignment, tempo stability (fast tempos can slow) and vocal pronunciation by ear.
