# cutout

Separate visible parts of a source image into straight-alpha RGBA.

Start with the [cutout workflow](../../../../docs/artpipe/kinds/cutout.md). The primary image is pass-01.png, also copied to cutout.png. mask.png stores the alpha channel and cutout.json records the method and edge statistics.

- `flat` floods from the border on a plain backdrop. Inspect enclosed pockets before dropping them.
- `feynobg` is the standard matte. Try `birefnet` or `birefnet_matting` when it makes a firm part unexpectedly transparent. `pixelmatte` can help on soft edges, and `ben2` is another option for glass. Compare the edge in the intended setting.
- `named` uses SAM 3 to find each named object, compares the combined outline with a matte and refines the soft edge with ViTMatte. It can miss thin features or fail to find a requested object. Inspect `finder/preview.png` and the numbered review sheet. Use a follow-up alpha step for strokes and other adjustments.
- `backdrop` draws contrasting drafts and transfers the selected edge to the source. Use `backdrop_drafts` to reuse one or two saved flat-colour drafts. `backdrop_edge: source` refines the outline from source pixels. Use `draft` for an aligned, hard outline.
- `alpha` starts from existing transparency. An imported image needs its original as `opinion_source` for a comparison or an edge-colour correction.

A cutout contains only the visible part of the subject. The [layer workflow](../../../../docs/artpipe/LAYERS.md) covers completing covered parts. When the cut writes a review sheet, inspect it before accepting the cutout. Use the resulting numbered places to guide a follow-up alpha step.

## Example brief

```json
{"goal": "cutout", "input": "$image"}
```

Bind each `$name` slot with `./art plan BRIEF --inputs '{"name":"relative/path"}'`, using the slot name without `$` and a path relative to the checkout.

## Options

See `./art describe cutout --full` for the full contract.

| Field | Accepts | Default or requirement | Notes |
| --- | --- | --- | --- |
| `input` | `image` | Required |  |
| `backdrop_drafts` | list of `image` | Optional | Reuse one or two flat-colour drafts without Klein. |
| `opinion_source` | `image` | Optional | Original picture for reviewing imported alpha, such as layeredge foreground/000.png. |
| `correction` | `image` | Optional | Source-sized grayscale alpha or RGBA strokes. White foreground, black background, transparent leaves the estimate. |
| `engine` | `str` · `"birefnet"`, `"birefnet_matting"`, `"birefnet_dynamic"`, `"lucida"`, `"ben2"`, `"feynobg"`, `"pixelmatte"`, `"flat"`, `"named"`, `"backdrop"`, `"alpha"` | `"feynobg"` | Cutout backend: neural matting (feynobg by default, birefnet, birefnet_matting, birefnet_dynamic, lucida, ben2, pixelmatte), CPU flat flood-fill (flat), the things you name (named, taken by itself when things is set), Klein flat-colour drafts (backdrop), or source alpha (alpha). A step with a non-default ComfyUI profile setting (model, variant or offload) and no engine takes birefnet. |
| `things` | `list` | `null` | List everything to retain, one word string or object per item, for example ["ship", "anchor", "chain"]. An object can give prompt, box, points or within. Failure to find a required item stops the step. |
| `without` | `list` | `null` | List neighbours to exclude. Put in_front: true on an entry that should cut through an overlap regardless of size. See the named-mask guide for the default overlap rule. |
| `within` | `list` | `null` | [x0,y0,x1,y1]: only look for things and without in this part of the picture. |
| `subject` | `str` | `null` | Required for new backdrop drafts. With saved drafts this is a review label. |
| `omit` | `str` | `null` | Things to leave out of the backdrop draft, such as a prop or a shadow. With saved drafts it changes nothing. |
| `backdrop_colour` | `str` · `"magenta"`, `"cyan"`, `"lime green"`, `"ultramarine blue"`, `"red"`, `"yellow"` | `null` | Override the measured key colour, or identify the flat colour of a saved draft. |
| `backdrop_edge` | `str` · `"source"`, `"draft"` | `null` | Refine the aligned edge on the source (default), or use the keyed draft edge directly. |
| `draft_pick` | `int` · 1 to 2 | `null` | Which backdrop cutout to publish as the primary. Both candidates are saved for inspection. |
| `first_matte` | `str` · `"feynobg"`, `"birefnet_dynamic"` | `null` | For engine=pixelmatte: the engine that separates inside from outside first. feynobg (the default) for drawings, birefnet_dynamic for photos. |
| `variant` | `str` | `null` | Registered BiRefNet variant ID. For engine=birefnet through ComfyUI. |
| `offload` | `object` | `null` | Placement {"method": ..., "flags"?: [...]}, see docs/artpipe/OFFLOAD.md. For engine=birefnet through ComfyUI. |
| `model` | `str` | `"cutout"` | Custom cutout profiles require engine=birefnet through ComfyUI, without device=cpu. |
| `min_coverage` | `num` · 0 to 1 | `null` | Minimum fraction of pixels with nonzero alpha. |
| `matting` | `str` · `"birefnet"`, `"feynobg"` | `null` | Deprecated alias for engine (birefnet or feynobg). |
| `device` | `str` · `"auto"`, `"cuda"`, `"cpu"` | `"auto"` | Execution device for direct neural engines. The deprecated matting=feynobg alias with device=auto selects CPU for FeyNobg. |
| `resolution` | `int` · 256 to 4096 | `null` | Optional square inference resolution (multiple of 32) overriding the engine default; model engines only, not flat or alpha. |
| `despill` | `bool\|str` · `true`, `false`, `"strands"`, `"rims"`, `"cells"` | `null` | True uses local edge unmixing. False keeps the source colours. Strands uses multi-level foreground estimation on the existing soft matte. Rims, on a follow-up engine=alpha step, fits opacity and colour together at the outer 3 px and on parts up to 8 px wide where ground shines through. Opacity only falls there, after places, and what keep, other or a wand set in the same step stays. As a place with a box, rims works only there, and despill:false with a box leaves that box out. Leave out glass, veils, dark ink before dark ground and rims that have the colour of the ground by nature. A solid stretch it takes gets a number, and keep puts it back. A line beside the cut that may be an outline or a shadow stays and gets a number too. With hard_alpha=true it is for pixel art and other hard edges: pale cells outside the outline go whole, a mixed cell takes the colour beside it, and nothing becomes half clear. That breaks thin ink lines into dashes, so leave hard_alpha off for a drawing. Without it, lines 1 or 2 px wide such as spokes can still come out uneven, dark in one stretch and pale in the next: look at them on dark and pale, and use lines for them. Cells is an opt-in whole-cell edge cleanup with hard_alpha=true, applied after places. |
| `lines` | `str` · `"ink"` | `null` | On a follow-up engine=alpha step, ink gives thin dark or light lines of firm ink, such as spokes, rigging or wires, their own colour and as much opacity as they cover, so that no paper shines through on another ground. It works on lines up to about 5 px on even ground whose own colour lies far from the ground. A line that would come apart stays whole as it was, what is opaque stays opaque, and pixel art stays untouched. Leave it off for hair, fur and feathers, or keep them out with places [{"despill":false,"box":[...]}]. |
| `rim_walk` | `bool` | `false` | Write review pages, never changing the cutout. rim-walk.png shows first the up to twelve places where the edge, solved once more from the source, or a saved second cutout differs most, each with a number to answer in places. Up to six pages at 200% follow with the whole outline: the source, the cut drawn on it with its dark tones lifted, and the cutout on pale, dark and magenta. It solves the edge with ViTMatte, 3500 MiB VRAM. |
| `hard_alpha` | `bool` | `null` | Threshold output alpha to 0 or 255. Backdrop defaults to hard alpha on a measured pixel grid. |
| `clean_haze` | `bool` | `true` | Clear loose haze at alpha values 1 to 8 of 255 in ordinary initial mattes. False preserves faint smoke, glow and shadows on paths that support this setting. Alpha, backdrop and hard-alpha paths skip the ordinary haze pass. |
| `refine` | `bool` | `false` | PyMatting 56 kB MIT. CPU closed-form Laplacian alpha and multi-level foreground recovery. |
| `radius` | `int` · at least 1 | `2` | Unknown trimap band radius in pixels for refine=true. |
| `edge_radius` | `int` · at least 0 | `0` | Radius for local foreground and background color estimation in pixels. Zero keeps the initial edges. |
| `spill` | `str` | `null` | Known background #rrggbb to remove from fractional edges. |
| `second_opinion` | `str` | `"off"` | Another matte engine (auto, ben2, feynobg, lucida, birefnet_dynamic) or an RGBA cutout of this picture, as an image path or @reference. |
| `places` | `object\|list` | `null` | Answer numbered places with a dictionary or mix numbered dictionaries with named entries in a list. A named entry uses SAM 3 to find the outline. drop:true with points is a magic wand for ground left in small openings: the colour at each point goes up to the first edge, and one point with a box also takes up to 48 enclosed patches of that colour in it. Several points each open only their own place. With a box, a large place in a colour that the clear ground does not have stays shut unless second_opinion is given. Without a box it opens at most 1/400 of the picture or 1000 pixels, whichever is more, and at most 12% of the subject. To take a whole pointed thing away, name it: drop:"gate" with points uses SAM 3. Use box_mode="box" with a box to apply drop, keep or other to the rectangle directly. Soft drop and keep fit the source edge inside the box. For a thin stroke use keep:true or drop:true with line:[[x,y],[x,y],...] and a positive integer width in source pixels. For a traced region use keep:true or drop:true with area:[[x,y],[x,y],[x,y],...] in source pixels. The soft fit can change the edge on either side of the traced border. Other asks: is the second cutout better at this place? If yes, answer other: its version replaces this one there, also where it leaves something out or brings ground in. If no, answer keep and nothing changes. For a colour-only place use places: [{"despill":"strands","element":"loose hair"}] or give a box instead of element. |

## Outputs

Primary file `pass-01.png` via `comfy`.

| File | Type | Bundle eligible |
| --- | --- | --- |
| `pass-01.png` | `image` | Yes |
| `25d.json` | `asset25d` | Yes |
| `cutout.png` | `image` | No |
| `mask.png` | `image` | No |
| `cutout.json` | `json` | No |

## Checks

| Check | Requirement |
| --- | --- |
| `has_alpha` | Structural |
| `coverage` | >= `min_coverage` |

## Requirements

| Requirement | Value |
| --- | --- |
| Packages | `PIL`, `numpy` |
| Nodes | `LoadImage`, `LoadBackgroundRemovalModel`, `RemoveBackground`, `InvertMask`, `JoinImageWithAlpha`, `SaveImage` |

## Resource estimates

| VRAM (MiB) | RAM (MiB) | Disk (MiB) | Seconds |
| --- | --- | --- | --- |
| 4000 | 4096 | 8 | 4 |

Measured on the following device classes.

| Vendor | Type | VRAM (GiB) | Architecture | Shared memory |
| --- | --- | --- | --- | --- |
| nvidia | cuda | 16 | sm_120 | No |

Models cutout

## Review

Inspect matte edges against light and dark backgrounds.

Use `./art describe cutout --full` for integrity overrides.
