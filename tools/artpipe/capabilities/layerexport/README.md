# layerexport

Export a layer set as PSD, ORA, a full-canvas PNG stack and trimmed parts with positions and pivot hints.

See docs/artpipe/LAYERS.md for the staged workflow. Tool-neutral: names, folders, draw order, blends (Normal, Multiply, Add and Screen) and hidden faces carry over, with sibling tree.json and masks/ written beside PSD and ORA when the layerset carries them. parts_export/parts.json gives each trimmed part's canvas position, size, draw order, group, blend, pivot (joint from tree.json or supplied pivots override) and tree metadata (role, of, parent, motion, side, depth, made_share, open, plus camera and picture). export.json reports Live2D PSD compatibility notes under baked when blends or colour space need attention. Optional Spine 4.2 and DragonBones 5.5 packages carry shared bends as baked vertex deforms, and an arm from layerorder as a bone with a weighted mesh. PSD keeps separate parts and gets a Live2D bend sidecar when groups are present. PSD and ORA include signed rest corrections in the merged preview. To reproduce those corrections from separate layers, use the Artpipe layer set or parts sidecar. With verify and PSD/ORA exports, import.json reports what GIMP and Krita loaded, or 'no importer available' when neither is installed.

Open the PSD in GIMP to preserve the resting appearance of sRGB layers, because its OpenRaster importer composites soft edges and Multiply shadows in linear light.

## Shared bends

A shared bend uses one flexible material across adjacent painted parts:

```json
{"bend_groups": [{"driver": "forearm", "members": ["forearm", "upper_arm"],
                  "pivot": [428, 317], "zone": [[399, 284], [457, 350]]}]}
```

The members form a continuous parent chain. The zone runs along the material centreline from fixed to fully moving, with the pivot on it. Start with one limb width. The driver supplies motion and range. Keep a rigid guard outside the group and use the same material on each member. A carrier more than 1.6 times the driver's width at the joint stays out. A part can belong to only one group. To keep the original cut and motion, supply `bend_groups: []` or disable bending in the joint painter.

Spine and DragonBones bake 33 poses per driver. A part that bends at its own joint, as a lifted arm does, becomes a bone in the middle of its bend, with a clip of the same name that swings it by 15 degrees both ways: the other program shows the soft bend within a few pixels of `front-poses`, and hides the resting corrections while the clip runs. Their parameter manifest maps clip time to motion values, and `export.json` lists omitted motions. For Live2D, use the PSD with `live2d.bends.json` as a guide to build the deformer.

## Example brief

```json
{"goal": "layerexport", "layerset": "$layerset", "verify": true}
```

Bind each `$name` slot with `./art plan BRIEF --inputs '{"name":"relative/path"}'`, using the slot name without `$` and a path relative to the checkout.

## Options

See `./art describe layerexport --full` for the full contract.

| Field | Accepts | Default or requirement | Notes |
| --- | --- | --- | --- |
| `layerset` | `layerset` | Required | layerset.json to export. |
| `pivots` | `json` | Optional | Optional pivots by layer name: {name: {x, y}} in canvas pixels, or a keypoints.json holding that map under pivots. They override the parts' pivot hints; source and confidence are copied into parts.json. |
| `formats` | `list` | `null` | Nonempty list of png, psd, ora, parts, spine, dragonbones. Defaults to png, psd, ora and parts. |
| `pad` | `int` · 0 to 64 | `2` | Transparent margin around each trimmed part. |
| `verify` | `bool` | `false` | Reopen each exported PSD and ORA in GIMP and Krita (headless) and compare names, order, blends and pixels. |

## Outputs

Primary file `export.json` via `python`.

| File | Type | Bundle eligible |
| --- | --- | --- |
| `export.json` | `json` | Yes |

## Requirements

| Requirement | Value |
| --- | --- |
| Packages | `PIL`, `numpy`, `scipy` |

## Resource estimates

| VRAM (MiB) | RAM (MiB) | Disk (MiB) | Seconds |
| --- | --- | --- | --- |
| 0 | 4096 | 128 | 20 |

Measured on the following device classes.

| Vendor | Type | VRAM (GiB) | Architecture | Shared memory |
| --- | --- | --- | --- | --- |
| amd | cpu | Unknown | x86_64 | Yes |

## Review

Open layers.psd in your rigging tool: one movable part per layer, sensible names, nothing baked across parts.

Use `./art describe layerexport --full` for integrity overrides.
