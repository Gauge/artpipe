# layeredge

Refine a rough element mask into alpha and a straight-alpha foreground.

See docs/artpipe/LAYERS.md for the staged workflow. As a standalone rough-mask step it keeps background showing through openings. Use `cutout` to ask about openings. To lift a garment or object from an accepted edit removal (picture before, accepted picture after, and removed.png), use `layerise` with `input`, `behind`, and `mask` instead of `layeredge`: that runs the shared lift (`layer_rounds.lift`) and names closed gaps for `layerwork do=gaps`. Run `layeredge` with a rough mask or elements for standalone matting. Supply exact alpha with given when available, or supply an aligned clean plate. Art made on a flat backdrop is a better input for isolation. `auto` measures each element's edge: a crisp edge, as in drawings, gets outline_cpu, a soft one (glow, smoke, blur) vitmatte_base; it never picks `plate_cpu` by itself because model-drawn plates drift slightly outside the target (pass `engine: "plate_cpu"` explicitly only for an exact rendered plate). edges.json says which, with edge_crispness. Where a soft edge over the plate does not give the picture again, foreground/NNN_rest.png does: lay it on top while the element stands in its place, and leave it out as soon as it moves.

**Draft (`engine: "pixelmatte"`):** Aimed at hair, fur, leaves, threads and thin lines. It often fails on lace, sheer cloth, nets and gaps that still show the old background, and performs worse than auto on hard edges. Do not use it for layers that fill the canvas. Inspect each result before use. It looks 4.5% of the picture's longer side past the mask unless band_px says otherwise, and needs 15 GiB of free main memory (14 GB of weights, loaded once per step) and about 4500 MiB VRAM.

A rough outline that closes over a gap, such as a handle or a bent arm, keeps the ground in that gap: open the gap in the mask first. Use hard for already aligned binary and pixel-art masks. An optional trimap uses 0 for background, 128 for unknown and 255 for opaque foreground. edges.json identifies the engine, alpha and straight-alpha foreground PNGs. Glass, smoke and glow remain ambiguous from a single composite; additive glow and backdrop-dependent refraction need separate representations. For light on pure black shown on a bright ground, trimap_cpu is cleaner than vitmatte_base.

Set `inside_outline` for opaque paint such as an arm. Take the outline from `layerfind` with `sam3`, naming sleeve, arm and hand, and join the pieces with `element`. A crack between two joined pieces is closed. Areas drawn by hand run through the ground. Give the accepted picture without the thing as `plate` and `engine: feynobg`, and `limb` for an arm or leg. Then the thing is lifted off the plate as the rounds of `layerise` do it, in a border of a few pixels. Farther out the picture itself shows what stays. In a flat drawing the line round the thing goes with it, also where the thing lies on cloth of its own colour. Without a plate, or with another engine except hard, alpha is fitted only on the inside of the outline band, two pixels by default.

## Example brief

```json
{"goal": "layeredge", "input": "$picture", "mask": "$mask"}
```

Bind each `$name` slot with `./art plan BRIEF --inputs '{"name":"relative/path"}'`, using the slot name without `$` and a path relative to the checkout.

## Options

See `./art describe layeredge --full` for the full contract.

| Field | Accepts | Default or requirement | Notes |
| --- | --- | --- | --- |
| `input` | `image` | Required | The picture the elements were found in. |
| `elements` | `layerelements` or `json` | Optional | elements.json from layerfind (or parts.json from segment, or your own). Use element to pick one part or union several parts. |
| `mask` | `image` | Optional | Canvas-sized grayscale rough mask or RGBA with a mask in the alpha channel. Use instead of elements. |
| `trimap` | `image` | Optional | Optional canvas-sized 0/128/255 trimap for a single element. |
| `plate` | `image` | Optional | Optional aligned opaque background image behind the element. |
| `places` | `object` | `null` | Answers to the numbered places on places/gaps.png of an earlier run, where the ground may show through a lifted thing, as between fingers: {"sheet": "1a2b3c4d", "P1": "drop"}. drop opens a place, keep leaves it solid. ALL and P1-P4 name several. Unanswered places stay solid. |
| `inside_outline` | `bool` | `false` | For opaque paint. With a plate and engine auto or feynobg the thing is lifted off the plate by the shared lift: its inside stays opaque, its drawn line goes along, and only a narrow border is solved. With another engine except hard, matting sees only the inside edge band. |
| `limb` | `bool` | `false` | The thing is an arm or leg that lies on clothes of its own colour. With the shared lift in a flat drawing its edge is then found pixel by pixel, not by whole areas of one colour. Needs inside_outline and a plate. |
| `elbow` | `list` | `null` | Elbow [x,y] to mark on the same shoulder outline sheet. |
| `pixel_art` | `bool` | `null` | Use a hard outline snapped to whole cells on the source pixel grid. Runs without a matte model. Left out, a picture measured as pixel art is cut so by itself. false keeps the normal engine choice. |
| `shoulder` | `list` | `null` | Shoulder pivot [x,y] to mark on the original outline sheet. Use engine none to look before making a removal draft. |
| `element` | `str\|list` | `null` | Optional part name or list of part names to pick from elements (elements.json or segment parts.json). Several names are unioned into one element before matting. |
| `engine` | `str` · `"auto"`, `"vitmatte_base"`, `"feynobg"`, `"birefnet_matting"`, `"birefnet_dynamic"`, `"pixelmatte"`, `"birefnet"`, `"none"`, `"outline_cpu"`, `"trimap_cpu"`, `"plate_cpu"`, `"hard"`, `"given"` | `"auto"` | Use auto, or select an engine. outline_cpu suits drawings, trimap_cpu soft edges. For a whole figure with loose hair or fur take birefnet_dynamic (photo) or feynobg (drawing), or pixelmatte (check each result). given uses supplied alpha. hard preserves binary pixels. plate_cpu requires a plate. |
| `band_px` | `int` · at least 0 | `null` | Half-width of the unknown band in pixels when deriving a trimap. |
| `clean_haze` | `bool` | `true` | Clear loose haze with an opacity of 1 to 8 of 255 that a matting model leaves. false keeps the model's alpha, for smoke, glow or sparks that are meant to be that faint. edges.json counts it in haze_cleared_px. |
| `blend_space` | `str` · `"srgb"`, `"linear"` | `"srgb"` | Compositing space of the source and plate. Output PNG RGB is sRGB. |
| `foreground_rgb` | `list` | `null` | Known constant foreground sRGB [r, g, b] for translucent material. Requires trimap_cpu and plate. |

## Outputs

Primary file `elements.json` via `python`.

| File | Type | Bundle eligible |
| --- | --- | --- |
| `elements.json` | `layerelements` | Yes |
| `masks` | `directory` | Yes |
| `alpha` | `directory` | Yes |
| `edges.json` | `json` | Yes |

## Requirements

| Requirement | Value |
| --- | --- |
| Packages | `PIL`, `numpy`, `scipy`, `cv2` |

## Resource estimates

| VRAM (MiB) | RAM (MiB) | Disk (MiB) | Seconds |
| --- | --- | --- | --- |
| 4000 | 4096 | 16 | 10 |

Measured on the following device classes.

| Vendor | Type | VRAM (GiB) | Architecture | Shared memory |
| --- | --- | --- | --- | --- |
| nvidia | cuda | 16 | sm_120 | No |

## Review

Check hair and fine edges at 100%: no background fringe, no lost strands.

Use `./art describe layeredge --full` for integrity overrides.
