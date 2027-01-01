---
audience: caller
covers: [tools/artpipe/edit_drafts.py, tools/artpipe/remove_shared.py, tools/artpipe/steer.py, tools/artpipe/finishing.py, tools/artpipe/drawing_defaults.py, tools/artpipe/recolour.py, tools/artpipe/visual.py, tools/artpipe/multiview.py, tools/artpipe/view_check.py, tools/artpipe/capabilities/livesplash/]
verified: 7752c897f
---
# Workflows: Images
Read when: generating, editing, repairing or finishing 2D images

Read [how a picture is made](how-a-picture-is-made.md) before generating from words.

## Pick the goal

Run `./art route GOAL` for ways and machine fit. Use `./art describe KIND` for a starter plan and `./art describe KIND --field size` for the field. Image sizes are multiples of 16 and at least 64.

When `plan` asks for a model, follow `next` to compare ways. Add `--choice-details` to the original command for the full choice evidence. When it asks for settings, `form` shows example JSON values to put in the job. Use separate `sampler` and `scheduler` fields. Picture dimensions can also be written as `"832x1216"` and are saved as `[832,1216]`.

- **Generate:** `image`, `background`, `backdrop` (scene and depth), `portrait`, `character`, `icon`, `prop`, `texture`, `illustration`, `sprite` (inspect before `cutout`), `pixel` (pixel-style draft, not a real grid; cut out and run `pixelize` with `size` in cells).
- **Refine & edit:** `second_pass`, `detail`, `enlarge`, `finish`, `cutout`, [edit](../kinds/edit.md#add-or-replace-one-thing) (`keep_unchanged: true`, or `mask` from `segment` for [protected edits](../kinds/edit.md#protected-edits-and-colour-without-a-model)), [removal](../REMOVALS.md), [repaint](../kinds/repaint.md) (choose one of `element`, `mask`, `box` or `pad`), [repair](../kinds/repair.md) (`mode: img2img` for full pass).
- **Layers & motion:** `layerfind` (review `changes` and `tree`), `layerise` (draft Photoshop PSD, OpenRaster ORA and parts; uncompletable hidden areas stay open in `left_open`), `layers`, `parallax`, `maskparts`, `livesplash` (requires an aligned standard RGB `layerset` from `layerise` or `layerfill`; for MP4 with sound use `./art route chain_moving_picture`).

Briefs take `{"goal": GOAL, "prompt": ..., "seed": N}` plus goal fields. `variants` (1–64) increments `seed` per take and rejects deterministic steps except `particles`, `vfx3d`, `sfxvar` and `uisound`. `assets` plans several briefs together. Bind `$name` inputs with `./art plan --inputs` and check `./art doctor --job JOB`.

## Living picture from words

Run `image`, `layerfind`, `layerise` and `livesplash` as separate reviewed stages via `@RUN:STEP`:

```json
{"steps":[
  {"id":"picture","kind":"image","seed":417,"engine":"klein","steps":12,"sampler":"euler","scheduler":"normal","size":[1024,1024],"prompt":"A keeper holds a red flag in front of a stone gate. The flag is clear against the blue sky. Painted illustration."},
  {"id":"layers","kind":"layerise","input":"@picture","elements":[{"name":"flag","prompt":"the red flag held by the keeper","carried_by":"figure"}]},
  {"id":"splash","kind":"livesplash","layerset":"@layers/layerset.json","motions":{"flag":"wave"}}
]}
```

For `carried_by`, both names must be valid layer names, the element name must be normalized, unique and different from `carried_by`, and `role` defaults to `element`.

Inspect each lifted layer and what lies beneath it. Before `livesplash` export, hide each moving cutout to verify it is absent from the background and other cutouts, remove baked copies (check `copies` in `review.json`), complete revealed surfaces and inspect both motion extremes. After editing `tree.json` beside `layerset.json`, remove `tree_sha256` from `layerset.json` or the set is refused. See [livesplash](../../../tools/artpipe/capabilities/livesplash/README.md).

## Engines, rights and wording

`./art route image` lists models. Use its selected `--way N` command for settings and separate weight and output rights. `negative` and `cfg` (classifier-free guidance) need a supporting model (`sdxl` under Open RAIL++-M, or `klein-base-4b`). Anima and Klein 9B have non-commercial weight terms. `qwenedit` edits one to three images. Check doctor for fit.

On a plain Klein still brief from words with `subject_group` and no `look`, `input`, `reference` or `references`, the measured subject clause applies and tuned standalone styles (`photoreal`, `dark_moody`, `oil_painting`, `retro_vaporwave`) expand (`./art route image --full`); an explicit `style` outside the tuned styles skips both. See [VISUAL.md](../VISUAL.md) and [Klein styles](../VISUAL.md#styles-in-klein).

## Clean-up and size

On supported single-image briefs, `finish: true` adds a processor check and cleanup for detached alpha specks (cutouts) or thin pale rims (other stills). `deliverable_size` adds a Lanczos resize only when target dimensions differ from native size. `runtime_ceiling_seconds` (default 120) caps the brief's upper runtime estimate (loads and cold start included, queue/lock wait excluded): if full finishing exceeds it, cleanup drops first, then the check; resize never drops. `finish: false` omits all finishing and resize. Optional finishing skips batches, multi-view, optical sizes, tileable and some multi-output requests.

## One image, several colourways

Review one base picture and one mask (`segment` text `parts` use SAM 3; box/point masks use `engine: sam2`, `sam2_variant: small`), then run processor `recolour` per colour:

```json
{"steps":[
  {"id":"base","kind":"image","seed":17,"engine":"klein","steps":12,"sampler":"euler","scheduler":"normal","size":[1024,1024],"prompt":"Painted still life of a navy enamel watering can with a brass handle on a pale wood table"},
  {"id":"region","kind":"segment","input":"@base","parts":{"enamel":{"prompt":"navy enamel body of the watering can","stratum":"none"}}},
  {"id":"green","kind":"recolour","input":"@base","mask":"@region/masks/enamel.png","mode":"map","color":"#357856"}
]}
```

A source-sized grayscale Portable Network Graphics (PNG) mask uses white to edit, black to preserve and grey to blend in `shift`/`map` (`lock` and `quantise` binarize values above zero). In `palette.json`, `outside_changed` must be zero; `alpha_changed` must be zero unless `alpha_threshold` is set or `mode` is `key`. `leftover_share` is the fraction of hole-filled source-visible target pixels whose output RGB channels all stay within 2 of source (null if none); `largest_leftover_patch` gives its pixel count and `[left, top, right, bottom]` box.

## Multiview

`multiview` generates side and back views from one centred, full-length front `cutout` (a side input tears the body, and a coloured backdrop bleeds into every view) using MV-Adapter on an isolated Compute Unified Device Architecture (CUDA) worker with an installed Stable Diffusion XL checkpoint (Linux x86-64, Python 3.12, CUDA 12.8; install once via `tools/artpipe/install_multiview.sh`; licences via `./art models`). Fields: `./art describe multiview`: `views` (2–16 evenly spaced, default 4) or ordered `angles` in degrees (`0` faces the reference, `180` faces the back), `elevation` (`-89` to `89`, positive looks down), square `resolution` (`256–1024` in steps of 64), `strength` (`0–2`), `tries` (1–3), `offload` (`model` default, or `block`), and `unload_idle` (`true` releases cached weights on an idle Artpipe-started ComfyUI when video memory is low; `unload_idle: false` turns this off).

```sh
./art plan '{"goal":"multiview","input":"input/subject.png","views":8,"elevation":15,"seed":17}' --brief
```

Each set is checked for frame contact and loose pieces, retrying with a new seed (and smaller framing on edge contact) up to `tries`; `generation.seed` records the kept seed and `tries/` keeps rejected takes. Reference the sequence with `@views/frames` or one image with `@views/frames/0000.png`. `check` in `frames.json` reports findings, margin and `colour_change` (warns from 10% without triggering a retry). Thin parts can fail across tries and part counts are not caught; review inferred views. For character sheets use [refset](../../../tools/artpipe/capabilities/refset/README.md).

## Review and other picture tasks

Use [picture review](picture-review.md), [Checks](../CHECKS.md), [VISUAL.md](../VISUAL.md) and [sprite workflows](sprites-25d.md). Klein defaults for add, replace and removal drafts. Repairs run on the model that made the picture. By name: `sdxl`, `klein` and other engines listed by `./art describe repair`. Name one when the picture has no known recipe or its model cannot do the repair.

Other tools: [inkpaint](../../../tools/artpipe/capabilities/inkpaint/README.md), [line_split](../../../tools/artpipe/capabilities/line_split/README.md), [copyreview](../../../tools/artpipe/capabilities/copyreview/README.md), [relight](../../../tools/artpipe/capabilities/relight/README.md), [vectorise](../../../tools/artpipe/capabilities/vectorise/README.md), [loraprep](../../../tools/artpipe/capabilities/loraprep/README.md), [portraitset](../../../tools/artpipe/capabilities/portraitset/README.md), [refsheet](../../../tools/artpipe/capabilities/refsheet/README.md), [objectviews](../../../tools/artpipe/capabilities/objectviews/README.md), [stereorelief](../../../tools/artpipe/capabilities/stereorelief/README.md) and [machine_read](../../../tools/artpipe/capabilities/machine_read/README.md).
