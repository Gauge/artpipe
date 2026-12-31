---
audience: caller
covers: [tools/artpipe/edit_drafts.py, tools/artpipe/remove_shared.py, tools/artpipe/steer.py, tools/artpipe/finishing.py, tools/artpipe/drawing_defaults.py, tools/artpipe/recolour.py, tools/artpipe/visual.py, tools/artpipe/capabilities/livesplash/]
verified: 48000f9b4
---
# Workflows: Images
Read when: generating, editing, repairing or finishing 2D images

Making a picture from words takes several looks and decisions: read [how a picture is made](how-a-picture-is-made.md) first.


## Pick the goal
`./art route GOAL` gives the fields, an example brief and which ways fit this machine.

| Request | Goal | What you get |
|---|---|---|
| Wallpaper, banner, scene | `background` | `size` [1536, 864], `deliverable_size` [1920, 1080] |
| Scene plus a depth map for parallax | `backdrop` | a background draft and its depth map |
| Other size or aspect | `image` with `size` and `deliverable_size` | `size` is generated (multiples of 16, at least 64); finishing resizes to `deliverable_size` |
| Portrait, character art | `portrait` (896x1152), `character` (832x1216) | `icon`, `prop`, `texture` and `illustration` are 1024x1024 |
| Object or character on a transparent background | `sprite` | a draft to inspect before cutting it out |
| A finer, larger version of a draft | `second_pass` with `input`, `scale`, `denoise` | the picture generated again with its own model |
| A better face, hand or sign | `detail` with `input`, `part`, `denoise` | a local redraw that can miss flaws, especially on hands |
| A large file with texture | `enlarge` with `input`, `scale`, `denoise` | enlarged, then generated again in tiles |
| Sharpness, grain, colour | `finish` with `input` and the strengths you name | on the CPU, nothing changes unless named |
| Cut out an existing image | `cutout` with `input` | transparent PNG and mask |
| Pixel-art sprite | `pixel` | a pixel-style draft; cut it out and put it on a grid in later steps |
| Colour variants | `segment`, then one `recolour` per colour | [recipe](#one-image-several-colourways) |
| Add or replace one thing | [edit](../kinds/edit.md#add-or-replace-one-thing) with `keep_unchanged: true` | compare numbered draft joins |
| Remove a thing and fill behind it | [removal](../REMOVALS.md) | compare two joins of each saved drawing |
| Change one part of an image | `edit` with a `mask` from `segment` | pixels outside the mask stay exact ([protected edits](../kinds/edit.md#protected-edits-and-colour-without-a-model)) |
| Fill or extend an area | [repaint](../kinds/repaint.md) | `mask` marks the area and `pad` extends it. For a whole redraw use [repair](../kinds/repair.md) with `mode: img2img`. |
| Layers | `layers`, `parallax`, `maskparts` | choose a layer export, a parallax scene, or extracted part masks |
| Split a picture into layers | `layerise` with `input` | draft PSD, ORA and parts, hidden pixels guessed ([layers](../BLOCKS.md#layers)) |
| Animate layers for an offline browser page | [`livesplash` from words or an existing picture](#living-picture-from-words) | offline HTML, PNG layers and a comparison still |

A brief is `{"goal": GOAL, "prompt": ..., "seed": N}` plus the goal's fields. `"variants": 4` makes four seeded takes, and `"assets": [brief, ...]` plans several briefs in one job. A `steps` job runs its listed steps. For examples that name `input/...`, supply project files at those paths or replace them with your own. For a `$name` input, pass `--inputs` to `plan` and save the expanded job. Run doctor on the saved job.

## Living picture from words

The example shows the three handoffs. Save it as `living.json` and check it with `./art plan living.json` and `./art doctor --job living.json`. Run the picture step first and inspect it. Plan the layer step from the accepted result or an existing illustration, then inspect the layer stack before exporting. Use `@RUN:STEP` references when you run the steps separately.

```json
{"steps":[
  {"id":"picture","kind":"image","seed":417,"engine":"klein","steps":12,"sampler":"euler","scheduler":"normal","size":[1024,1024],"prompt":"A keeper holds a red flag in front of a stone gate. The flag is clear against the blue sky. Painted illustration."},
  {"id":"layers","kind":"layerise","input":"@picture","elements":[{"name":"flag","prompt":"the red flag held by the keeper","carried_by":"figure"}]},
  {"id":"splash","kind":"livesplash","layerset":"@layers/layerset.json","motions":{"flag":"wave"}}
]}
```

`carried_by` uses the detected figure's name, usually `figure` for one person. Before delivery, check that the flag layer exists and that hiding it reveals clean scenery. If detection misses or misnames it, review `layerset.json`, correct the selection or name and then export. [The splash guide](../../../tools/artpipe/capabilities/livesplash/README.md) explains motion limits. For an MP4 with sound, use `./art route chain_moving_picture`.

## Engines and rights
- A brief names its model and settings; `./art route image` lists both with licences.
- `negative` and `cfg` need a model that takes them, such as `sdxl` (Open RAIL++-M: conditional; read its terms) or `klein-base-4b`. The list leaves out models that refuse a field of your brief.
- Anima and Klein 9B have non-commercial weight terms. Read the plan’s separate weight and output rights before using a model.
- `engine: qwenedit` edits one to three images; slower and larger than Klein. Check doctor for the workload you specified.

Prompts: plain sentences for Klein, one subject and one hue, the style in `style`, and "centred on a plain light background" for a sprite or icon. Lettering needs the exact words in the prompt and a check that reads them back. Engine details: [VISUAL.md](../VISUAL.md). Weak styles: [wording](../VISUAL-REFERENCE.md#styles-in-klein).

A Klein still brief that names a `subject_group` gets its measured subject clause (`./art route image --full`), and with it the standalone `style` names `photoreal`, `dark_moody`, `oil_painting` and `retro_vaporwave` are expanded. All other briefs and step lists use the supplied wording.

## Clean-up and size
For a supported single-image brief, `finish: true` requests a CPU check and cleanup for detached alpha specks on cutouts or thin pale rims on other stills. Cutout engines can perform their own cleanup separately. `deliverable_size` adds a Lanczos resize. Plan shows added seconds and the `delivery` reference.

`runtime_ceiling_seconds` defaults to 120. It applies to the whole brief's upper runtime estimate on this machine (with model loads and cold start, without queue or lock wait). Optional finishing that would exceed it is omitted. The resize is never omitted. `finish: false` leaves all of it out. Optional finishing skips generation batches, multi-view jobs, optical sizes, tileable requests and some multi-output formats.

## One image, several colourways

Review one base picture and one mask before making the colourways. Use the same base and mask for every version.
This job recolours the blue enamel of a watering can.

```json
{
  "steps": [
    {"id":"base","kind":"image","seed":17,"engine":"klein","steps":12,"sampler":"euler","scheduler":"normal","size":[1024,1024],"prompt":"Painted still life of a navy enamel watering can with a brass handle on a pale wood table"},
    {"id":"region","kind":"segment","input":"@base","parts":{"enamel":{"prompt":"navy enamel body of the watering can","stratum":"none"}}},
    {"id":"green","kind":"recolour","input":"@base","mask":"@region/masks/enamel.png","mode":"map","color":"#357856"},
    {"id":"rust","kind":"recolour","input":"@base","mask":"@region/masks/enamel.png","mode":"map","color":"#a43e25"},
    {"id":"plum","kind":"recolour","input":"@base","mask":"@region/masks/enamel.png","mode":"map","color":"#75466d"}
  ]
}
```

Save it under the project root as `colourways.json`, run `./art plan colourways.json` and `./art doctor --job colourways.json`,
then run the stages from accepted inputs. Text-prompted `parts` use SAM 3.
`recolour` runs on the CPU. For an existing picture, drop `base` and point `input` at that file. For a supplied mask, drop `region`
and use one source-sized grayscale PNG: white edits, black preserves, grey blends. For geometric segmentation, use
`engine: sam2`, `sam2_variant: small` and a part box or points.

Check each variant's `palette.json`: `outside_changed` and `alpha_changed` should be zero. `leftover_share` is the share of
visible target pixels that kept their old colour, and `largest_leftover_patch` gives the largest such patch in pixels and its
box `[left, top, right, bottom]`. Fix a mask that leaves old colour on the intended surface. Look for continuous shading
and clean edges.

## Review

Use [picture review](picture-review.md) to select a draft and [Checks](../CHECKS.md) to measure faults.
The [visual guide](../VISUAL.md) links to generation and edit fields. See [sprite workflows](sprites-25d.md) for animation and packing. Klein is the default for add, replace and removal drafts. Some other local changes ask for a model when the input has no compatible recipe. Read the plan’s question.

For model inheritance, the source recipe must be available and compatible. Repairs run on the model that made the picture. By name: `sdxl`, `klein` and other engines listed by `./art describe repair`. Check the model chosen by the plan.

## Other picture tasks

- [inkpaint](../../../tools/artpipe/capabilities/inkpaint/README.md) transfers flat colours from a painted key. [line_split](../../../tools/artpipe/capabilities/line_split/README.md) separates drawn lines from colour.
- [copyreview](../../../tools/artpipe/capabilities/copyreview/README.md) looks for resemblance to a supplied local image collection. Review flags by eye.
- [relight](../../../tools/artpipe/capabilities/relight/README.md) adds new lighting. [vectorise](../../../tools/artpipe/capabilities/vectorise/README.md) traces raster artwork. When the lighting maps are estimated, relighting can be weak or inconsistent. Busy or photographic inputs are especially difficult to trace.
- [loraprep](../../../tools/artpipe/capabilities/loraprep/README.md) prepares a local dataset for a LoRA. [portraitset](../../../tools/artpipe/capabilities/portraitset/README.md) drafts expression variants. [refsheet](../../../tools/artpipe/capabilities/refsheet/README.md) and [objectviews](../../../tools/artpipe/capabilities/objectviews/README.md) prepare multi-view sheets or register views. Check all angles before reuse.
- [stereorelief](../../../tools/artpipe/capabilities/stereorelief/README.md) estimates a visible surface from a calibrated pair. [machine_read](../../../tools/artpipe/capabilities/machine_read/README.md) drafts part and joint measurements from a front image. Review both before using the result in 3D.
