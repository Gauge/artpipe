---
audience: dev
covers: [tools/dev/samples_inputs.py, tools/dev/samples_make.py, tools/dev/samples_pool.py, tools/dev/samples_lead.py, tools/dev/samples_view.py, eval/artpipe/samples/]
verified: 33f852f9c
---
# Recipes of the sample report
Read when: you write or change the recipe of a block in `eval/artpipe/samples/KIND.json`. How to run them: [SAMPLES.md](SAMPLES.md).

## Recipe

```json
{
  "category": "layers",
  "look_for": "Clean edge, no halo, no holes, thin parts kept. Ground shadow may go.",
  "inputs": {"picture": {"make": "picture", "of": "any", "background": "scene"}},
  "steps": [{"id": "sample", "kind": "cutout", "input": "$picture", "despill": {"$pick": [true, false]}}],
  "awkward": ["transparent", "tiny", "busy", {"name": "small canvas", "set": {"resolution": 512}}],
  "samples": 3
}
```

| Field | Meaning |
|---|---|
| `category` | `image` `edit` `layers` `sprites` `3d` `rig` `video` `voice` `sound` `music` `delivery` `check` |
| `for` | One plain sentence for someone who is no artist: what the block is good for |
| `lead` | The picture shown first (below) |
| `look_for` | One or two plain sentences: what is right, what is a fault. Shown above the samples |
| `inputs` | Files made before the job, by maker (below). Use one in a step as `"$NAME"` |
| `steps` | Normal job steps. The step with id `sample` is the one under test. Earlier steps may prepare its input, chained with `@id` |
| `awkward` | Hard but fair cases, in turn. Only the last sample of a kind takes one, and every third. A lone sample takes none |
| `samples` | 1 to 12, default 3 |
| `where` | Eligibility labels from `samples_inputs.PLACES`. A configured general-purpose lane can accept any recipe |
| `show` | Optional: file name patterns of the outputs, most telling first, such as `["preview.webp", "atlas.png"]`. Default: result pictures, players and models, then parts, then maps and data |
| `say` | Optional, for reports without a picture: one sentence filled from the first JSON output. `{a.b.0}` is a value, `{#a.b}` how many it holds, `*` the first entry, `{text}` the start of a text file |
| `skip` | Instead of `steps`: one sentence why this kind cannot be sampled |

Use the fields accepted by `samples_inputs.check`. The `sample` step cannot pin a seed. An earlier step can draw one with `$range`.

## Lead preview

Without `lead`, the report shows the first input beside the main result.
`lead` is a list of parts, each a file pattern or an object with `file` and any of these:

| Field | Meaning |
|---|---|
| `say` | Caption. May hold values like the field `say` above |
| `all` | Up to this many matches in one picture. Of many layers the largest |
| `play`, `by` | Frames per second for numbered pictures, or for a sheet with its description, such as `"by": "atlas.json"` |
| `over` | Pattern of a picture: the file lies on it as a coloured tint, for masks. Of a model: the file lies on it see-through |
| `at` | 0 to 1. Of a clip: a still of this moment. With `play`: the frame that comes first |
| `crop`, `tile`, `trim`, `on` | `[x, y, w, h]` as fractions (wraps rightwards), repeat N by N, cut empty borders, ground `light` `dark` `grey` |
| `turn`, `clip`, `wire`, `bones`, `yaw`, `pitch` | For models: once around, play a clip, draw triangle edges, show the skeleton inside, degrees |
| `with`, `apart` | For models: another model at its own place in the same picture, such as a head under hair. Or pull the pieces outwards a little |
| `maybe` | `true`: left out when the block made no such file |
| `sound` | `true` gives a video with sound a play button |
| `material`, `sky` | A surface on ball and wall, maps beside it (`by`: another normal map), a panorama around three balls |

Patterns: `in/NAME` is an input, `STEP/FILE` belongs to a preparing step, anything else to the block. Blender draws models on the processor.

## Values that vary

Any value inside `steps` or `inputs` may be drawn. Everything else stays as written.

| Write | Get |
|---|---|
| `{"$pick": [a, b, c]}` | one of them. An option may itself be drawn |
| `{"$range": [lo, hi]}` | whole number if both ends are whole, else a decimal. Third number: step, as in `[256, 1024, 64]` |
| `{"$colour": "wood"}` | a natural colour as `#RRGGBB`: `stone` `wood` `metal` `cloth` `dye` (strong) `earth` `leaf` `sand` `water` `brick` `plaster` `fire` `magic` `backdrop` `ui_dark` `ui_light` `ui_accent`, or `true` for any solid thing |
| `{"$unlike": ["figure", "dye"]}` | a colour of that family far from the clothes of the `figure` input |
| `"$with": X` | beside other fields: X is an object, often a `$pick`, whose fields belong together |
| `{"$list": {"n": [3, 7], "of": X}}` | 3 to 7 items, each X drawn again |
| `{"$ramp": [lo, hi]}` | inside `$list`: evenly spaced from first to last item |
| `{"$as": [NAME, X]}` | X drawn once for all places with this NAME, such as one tempo for three steps. Lists of equal length under one NAME give items that belong together |
| `{"$maybe": X}` | X or the field left out |
| `"text with {subject}"` | words of this sample's brief, in any string |

Brief words, one set per sample: `{subject}` `{person}` (a clothed adult) `{creature}` `{object}` `{thing}` `{building}` `{scene}` `{pattern}`
`{setting}` `{style}` `{material}` `{colour}` `{mood}` `{view}` `{light}` `{action}` `{sound}` `{instrument}` `{genre}` `{tempo}` `{voice}`
`{line}` (a sentence to speak or show) `{longline}` `{title}` (one to three words) `{menu}` (a button of a game menu; `{_menu}` is new each time). `{subject}` is a person, creature or object.
Prompts with none of these are refused: they would repeat. Lists live in `words.json`. Add words there, never brands, real people, minors or anything explicit.

## Makers

| `make` | Options | Gives |
|---|---|---|
| `picture` | `of`: `any` `person` `creature` `object` `building` `scene` `pattern`; `background`: `plain` `scene`; `size`: `[w, h]`; `prompt` to replace the built one; `from`: `new` (default, drawn by Klein) or `stock` (unused local picture) | PNG |
| `subject` | `of`: `any` (no room) `alive` (character or creature) `character` `creature` `prop` `plant` `room`; `size`; `background`: `none` `plain` `room` | PNG of a pool subject. The usual choice for sprites, layers and rigs |
| `panel` | `size` | PNG of a framed interface panel |
| `shape` | `size`; `background`: `none` `plain` | PNG of a drawn blob. Only for stamps: nobody can judge a result on it |
| `speech` | `text` (default `{line}`) | WAV, eSpeak, no GPU |
| `damaged_speech` `muffled_speech` | `text`; `hum_hz` or `rate` | WAV of a voice with hum, hiss and clicks, or without its high tones |
| `mixed_stem` | `of`: `speech` `music`, `text` | WAV of a voice among other sounds, or a mix of four parts |
| `field_take` | `seconds` | WAV of single hits, then a steady background |
| `tone` | `seconds`, `of`: `hits` `melody` `noise` | WAV made by code |
| `model` and other 3D things | groups and tags | Real free models, figures, broken or painted ones, photos of them: [SAMPLE_MODELS.md](SAMPLE_MODELS.md) |
| `film` | `seconds`, `fps`, `size`, `count` | MP4 of a real moving scene of the pool, at most 2 s. With `count` a folder of numbered frames. The usual choice for video |
| `drop` | `seconds`, `fps`, `size`, `of` with `background`: `room` | MP4 of a pool subject that falls into a room from above and bounces on the floor line at 0.93 of the height |
| `wear` | `on`: an earlier input, `part`: `worn` `cracks` `bite` | PNG of marks as large as that picture, in its own colours |
| `clip` | `seconds`, `fps`, `size`, `of`, `ground` (a colour), `background`: `room` | MP4 of a moving pool subject on an even ground, or in a panned room |
| `frames` | `count`, `size`, `of`, `move` (`walk` `hop` `sway` `breathe`), `flip`, `background`, `fault`: `jump` or `shake`, `as`: earlier input with the same subject | the same as a folder of numbered clear PNGs |
| `font` | none | one of the pinned open fonts. The text around it is what is new |
| `text` | `name`, `body` (JSON or string, may hold drawn values) | small file such as cues or a palette |

Need something else (a rigged figure, a sheet, a MIDI file)? Make it with earlier `steps`, or add a function to
a file `makers_CATEGORY.py` beside the recipes: `def NAME(options, rng, out): ...` writes into folder `out` and returns the file path.
Every file made is hashed. One that was seen before is drawn again, unless the function has `repeats = True`.

## Awkward cases

Named ones change the first input of a fitting maker. Pictures: `odd_size` `transparent` `tiny` `large` `busy` `dark`.
Sounds: `quiet` `clipped`. Text: `long_text`. Models: `thin`. Anything else is an object
`{"name": "...", "set": {fields of the sample step}, "inputs": {"picture": {fields of that maker}}}`. `null` leaves a field out.
