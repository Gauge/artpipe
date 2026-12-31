---
audience: dev
covers: [tools/dev/samples_inputs.py, tools/dev/samples_make.py, tools/dev/samples_models.py, tools/dev/samples_pool.py, tools/dev/samples_lead.py, tools/dev/samples_view.py, eval/artpipe/samples/, eval/artpipe/samples/makers_3d.py, eval/artpipe/samples/models.lock.json]
verified: 783f00803
---
# Recipes and 3D inputs of the sample report
Read when: writing or changing a block recipe in `eval/artpipe/samples/KIND.json` or adding 3D sample models. See [SAMPLES.md](SAMPLES.md) to run reports.

## Recipe format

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

Use fields accepted by `samples_inputs.check`. The `sample` step cannot pin a seed; earlier steps may generate one via `$range`.

- **`category`:** `image`, `edit`, `layers`, `sprites`, `3d`, `rig`, `video`, `voice`, `sound`, `music`, `delivery` or `check`.
- **`for` / `look_for`:** plain description of purpose and what to inspect (displayed with the samples).
- **`inputs` / `steps`:** maker-generated files referenced as `"$NAME"`; `steps` holds normal job steps with `"id": "sample"` under test (earlier steps chain with `@id`).
- **`samples` / `awkward`:** 1–12 samples (default `3`); `awkward` applies hard cases on the last and every third sample (never on a single sample). Built-in awkward tags: pictures (`odd_size`, `transparent`, `tiny`, `large`, `busy`, `dark`), sounds (`quiet`, `clipped`), text (`long_text`), models (`thin`), or `{"name": "...", "set": {...}, "inputs": {...}}` (`null` omits a field).
- **`where` / `show` / `say` / `skip`:** lane labels from `samples_inputs.PLACES`; ordered output patterns for display; JSON-templated caption (`{a.b.0}`, `{#a.b}`, `*`, `{text}`); or `skip` reason instead of `steps`.

## Lead preview (`lead`)

Default shows the first input beside the main output. `lead` lists file patterns (`in/NAME`, `STEP/FILE`, or block output) or objects with `file` and display options: `say`, `all`, `play`/`by` (fps and sheet metadata), `over` (overlay tint or translucent mesh), `at` (0–1 clip time), `crop`/`tile`/`trim`/`on` (`light`/`dark`/`grey`), 3D `turn`/`clip`/`wire`/`bones`/`yaw`/`pitch`/`with`/`apart` (rendered on CPU via Blender), `maybe`, `sound`, `material` and `sky`.

## Varying values

Inside `steps` or `inputs`: `{"$pick": [...]}`, `{"$range": [lo, hi, step?]}`, `{"$colour": family|true}` (`stone`, `wood`, `metal`, `cloth`, `dye`, `earth`, `leaf`, `sand`, `water`, `brick`, `plaster`, `fire`, `magic`, `backdrop`, `ui_dark`, `ui_light`, `ui_accent`), `{"$unlike": [input, family]}`, `"$with": obj`, `{"$list": {"n": [lo, hi], "of": X}}`, `{"$ramp": [lo, hi]}`, `{"$as": [NAME, X]}` (reuse one pick across sites) and `{"$maybe": X}`.

Any string may interpolate brief words from `words.json` (`{subject}`, `{person}` (a clothed adult), `{creature}`, `{object}`, `{thing}`, `{building}`, `{scene}`, `{pattern}`, `{setting}`, `{style}`, `{material}`, `{colour}`, `{mood}`, `{view}`, `{light}`, `{action}`, `{sound}`, `{instrument}`, `{genre}`, `{tempo}`, `{voice}`, `{line}`, `{longline}`, `{title}`, `{menu}`/`{_menu}`). Static prompts without brief placeholders are rejected. Never add brands, real people, minors or explicit content to `words.json`.

## Makers (2D, audio, video, 3D)

- **2D:** `picture` (`of`, `background`, `size`, `prompt`, `from`: `new` via Klein or `stock`), `subject` (pool cutout: `of`, `size`, `background`), `panel`, `shape` (stamps only), `wear` (`on`, `part`: `worn`/`cracks`/`bite`), `font`, `text` (`name`, `body`).
- **Audio:** `speech` (eSpeak, CPU), `damaged_speech`, `muffled_speech`, `mixed_stem`, `field_take`, `tone`.
- **Video:** `film` (pool clip <= 2 s, or frames with `count`), `drop` (falling subject bouncing at 0.93 height), `clip`, `frames` (`move`: `walk`/`hop`/`sway`/`breathe`, optional `fault`: `jump`/`shake`, `as`).
- **3D (`models.lock.json`):** fetched on demand into `data/artpipe/sample-models` (never committed; allowed hosts in `samples_models.py`), normalized to metres, upright, +Z under node `Model`. When adding a model, record source and terms, and check the normalized result with the fixed camera. Makers: `model` (`of` groups: `prop`/`animal`/`furniture`/`person`/`building`/`tool`/`vehicle`/`food`/`plant`/`kit`/`robot`; `is`/`not` tags: `rigged`/`animated`/`t-pose`/`textured`/`uv`/`real-material`/`closed`/`solid`/`dirty`/`scan`/`thin`/`several-parts`/`small`/etc.; `min_triangles`/`max_triangles`/`max_width`/`clip`/`same`), `figure` (GLB of a clothed adult in T-pose; the largest piece of clothing is called `Body`), `pose` (`at` 0–1), `damaged`/`painted`, `foreign` (`obj`/`stl`/`ply`)/`scan`, `photo` (`angle`), plus `makers_3d.py` builders (`corner`, `scenery`, `spray`, `head`, `locks`, `garment`). Example: `{"make": "model", "of": ["prop", "food"], "is": ["textured"], "not": ["thin"], "max_triangles": 14000}` (avoid excluding a tag also listed in `awkward`).
- **Custom makers:** add `def NAME(options, rng, out): ...` in `makers_CATEGORY.py`. Outputs are hashed and regenerated on duplicates unless `repeats = True`.
