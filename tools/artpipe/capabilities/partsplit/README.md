# partsplit

Split one figure into whole parts that can move without leaving rims behind, and say what moves with what and where it turns.

See docs/artpipe/LAYERS.md for the staged workflow. Optional second-opinion people models (See-through body parser and Sapiens2) are installed manually (not by `./art install`; see `./art licenses`); without them SAM 3 still runs alone. Every pixel of the figure gets one owner. Loose part masks are cleaned: rims and specks go to the part they touch and match, a solid area that touches one part only goes to that part, and borders move to the nearest colour edge within 0.6% of the figure's diagonal. Fine strands and whiskers outside the masks are picked up. Hair, manes, capes and scarves that pass behind and in front of the body become NAME_back and NAME_front with the same parent. elements.json lists the figure and its parts for layeredge and layerorder. tree.json lists for each part its parent, all parts that move with it, its joint (x, y in canvas pixels) and stratum; layerexport takes it as pivots. With body, points holds the pose model's body points as [x, y, confidence]. Where the mask holds several people, only the main one is split; report.crowd gives the boxes of those left out, and figures takes more of them, each with parts of its own (NAME_2_head) and its report in others. Before the cut, tears in the figure's mask are closed where the picture goes on in the figure's colours, and specks beside it are dropped (report.mended has the pixels). What a person holds becomes a part of its own, held, and a bag on a strap worn, also where the mask left it out; the figure's mask grows by it. In one hand it moves with that hand; in both hands, or on a strap, with the body. tree.json names the hands in held_by. A weak find at a hand is not cut but told in the findings. held=false turns this off. report.parts says for each asked part of a person whether it was found, is not_visible, or was missed, by the pose model, which is used where it is installed. An arm or leg that begins well below the pose's shoulder or hip gets the sleeve or trousers above it, cut from the body where the segmenter names that cloth; under a skirt, long coat, cape or a held thing it stays short (report.short says completed or what hides it), and what is neither is told in the findings with the limb and the place. An arm the pose is sure of that is in no part is made from its sleeve and takes its hand. report.findings, also shown as warnings, names what looks wrong: a visible part in no piece, a head without its face, a limb covering little of its length, a piece scattered or far smaller than its sibling. Nothing hidden is filled: use layerfill. Limits: works partly on people (arms and shoulders are hardest; crossed arms fail; legs under wide shorts start at the hem), while the splits are less reliable on robots and animals. Whiskers, claws and horn tips over busy backdrops can stay behind, loose hair can pull backdrop or skin lines of similar colour, borders across uniform textures can be uneven, and a part mask containing a neighbour's piece keeps it. With body and detail, a piece is cut only when two signs agree and otherwise stays on its parent; elbows and knees of animals, some robot feet, toes in fur, whiskers and parts under 10 px across are not cut, and fingers are cut only on confident pose hands. report names duplicates dropped (doubles), parts not found (missing), parts folded into another (folded) and names in parents or sides that match no part (unmatched).

## Example brief

```json
{"goal": "partsplit", "input": "$picture", "mask": "$figure_mask", "parts": ["head", "arm", "leg"]}
```

Bind each `$name` slot with `./art plan BRIEF --inputs '{"name":"relative/path"}'`, using the slot name without `$` and a path relative to the checkout.

## Options

See `./art describe partsplit --full` for the full contract.

| Field | Accepts | Default or requirement | Notes |
| --- | --- | --- | --- |
| `input` | `image` | Required | The picture. |
| `elements` | `layerelements` or `json` | Optional | elements.json holding the figure (layerfind, or parts.json from segment, or your own). Supply exactly one of elements or mask. Its part rows are used as they are when parts and body are not given. |
| `keypoints` | `json` | Optional | Optional keypoints.json on the source canvas for body=person. Covered joints remain in the report and do not drive the cut. |
| `mask` | `image` | Optional | Instead of elements: the figure's mask, white on black or alpha, same size as the picture. Supply exactly one of elements or mask; needs parts or body. |
| `element` | `str` | `null` | The figure's name in elements; needed when there are several. |
| `body` | `str` · `"person"`, `"quadruped"`, `"bird"`, `"robot"`, `"generic"` | `null` | Use the ready part tree of this body type instead of naming parts. parts then trims the tree to these names and what they hang from. Cannot be combined with parents or head_things=false. |
| `detail` | `str` · `"limbs"`, `"joints"`, `"fine"` | `null` | Requires body. How deep to cut: limbs (default: head, arms, legs), joints (also elbow, wrist, knee, ankle) or fine (also face parts, fingers and toes). Only pieces two signs agree on are cut; report.parts lists the others with the reason. |
| `parts` | `list` | `null` | Part names to find inside the figure, for example ["head", "arm", "wing"]. Without parts or body nothing is segmented and the part rows of elements are cleaned on the CPU. |
| `phrases` | `object` | `null` | Nonempty {part name: phrase} map (requires parts or body; keys must be in parts/tree or head things), for example {"arm": "arm with shoulder armor"} or {"crown": "leaf crown"}. |
| `figures` | `int` · 1 to 12 | `1` | How many people to split where the mask or element holds several (values > 1 need parts or body and cannot be combined with sides): the main one by default. More come as NAME_2, NAME_3 with parts of their own. |
| `head_things` | `bool` | `true` | When a head is among parts, also look for ears, horns, hair, crown, hat and whiskers. They become part of the head; hair keeps its own row. Cannot be set to false with body. |
| `held` | `bool` | `true` | With a person whose pose is seen, also look for what the hands hold (pot, lantern, tool, instrument) and for a bag on a strap. Each becomes a part, held or worn, also where it lies outside the mask. One hand: it moves with that hand; both hands or a strap: with the body. One more model load per figure. |
| `parents` | `object` | `null` | {part name or word: parent name, or null for the body}. Cannot be combined with body. Default: ears, horns, hair and the like hang from the head, hands from their arm, everything else from the body. |
| `sides` | `object` | `null` | {"hair": {"front": [[x, y]], "back": [[x, y]]}}: points where a hair or cloth part meets a neighbour and passes in front of it or behind it. Overrides tree.json report.strata; requires figures=1. |
| `depth` | `bool` | `false` | Use a Depth Anything V2 Small map as extra evidence for the front and back split (GPU). |
| `engine` | `str` · `"sam3"` | `"sam3"` | Segmentation engine. |

## Outputs

Primary file `elements.json` via `python`.

| File | Type | Bundle eligible |
| --- | --- | --- |
| `elements.json` | `layerelements` | Yes |
| `masks` | `directory` | Yes |
| `tree.json` | `json` | Yes |
| `preview.png` | `image` | Yes |

## Requirements

| Requirement | Value |
| --- | --- |
| Packages | `PIL`, `numpy`, `scipy`, `cv2` |

## Resource estimates

| VRAM (MiB) | RAM (MiB) | Disk (MiB) | Seconds |
| --- | --- | --- | --- |
| 6000 | 8192 | 16 | 15 |

Measured on the following device classes.

| Vendor | Type | VRAM (GiB) | Architecture | Shared memory |
| --- | --- | --- | --- | --- |
| nvidia | cuda | 16 | sm_120 | No |

## Review

Turn each part of tree.json about its joint: nothing of it may stay on a neighbour. Check report.strata where hair or cloth meets the body.

Use `./art describe partsplit --full` for integrity overrides.
