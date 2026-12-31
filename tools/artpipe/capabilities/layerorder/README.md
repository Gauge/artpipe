# layerorder

Order elements front to back from occlusion evidence where they overlap and split the picture into visible layers.

See docs/artpipe/LAYERS.md for the staged workflow. Each overlapping pair is ordered from evidence in the regions the two elements share: by default (cue both) the element whose surface runs on into a region is in front and the one meeting an occlusion edge there is behind, with colour deciding where the edge cannot; a depth map, when on (off by default), gives the starting order. An element shown both in front of and behind another (a band around a figure) is split into NAME and NAME_front (strata) from the region cue, because a depth map cannot see both sides of a band. Figure parts follow their figure in the order of their `rank` field (back to front, any scale; parts this tool finds itself bring one). Without it the picture decides and names never do: a part inside another lies on it, else the side whose surface runs on. Pairs left open are `questions` in order.json (three at most, `open_pairs` counts all); answer by setting `rank` in elements.json. From the front back, each layer takes its share of what is still unclaimed and the background takes the rest; alpha is chosen so the stack recomposites to the picture exactly. No hidden pixels are filled yet: open gaps with layerwork (do=gaps) before running layerfill, and run layershadow and layerclean as needed. Two layers with one name are numbered (leg_l, leg_l_2), with a warning. Check order.json.
For each independently moving member, take one thing off with edit and operation=remove, front to back, and lift it with layeredge against the next accepted picture as plate. Keep a hand and tool together if they always move together. Use layeredge with shoulder and engine none to check the sleeve outline before drafting. Set input to P0, behind to the last accepted picture and layerset to the set split from that picture. List front_group back to front with each member’s RGBA image, name, and optional parent, pivot [x,y] and round_root. The result keeps P1 intact and marks likely missing source paint outside the named outlines in front-group.png and order.json. Add unasked paint as a separately parented member, or correct the arm outline if the paint goes with it.
Mark shoulder and elbow on one layeredge sheet. Set root_under to the covering piece found on the accepted picture. The upper arm and cap sit beneath it and the forearm sits above it as the upper arm’s child. An optional forearm mask follows a curved elbow cut. Review the group with front_review, then answer every numbered place. For missing paint drop leaves it on the ground where it is, keep lets it stand on the body, and a member’s name adds it to that member’s outline. Detached pieces take keep or drop. Give the sign of the sheet along, {"sheet": "1a2b3c4d", "P1": "drop"}, and answers for an older sheet stop. Closed holes containing changed source paint are restored.

Shade that a hand casts on the clothes leaves with the group when goes_too holds its box. places/clothes.png of front_review shows where to look. For people and limbs inside a whole scene, see docs/artpipe/LAYERS.md#4-people-and-joints. When an arm lies in front of a held thing, list the thing first and the arms after it. With round_root the paint above the pivot stays on the body as NAME_root, a piece of the body in every later step. round_root "whole" keeps the corners of a short wide sleeve.

## Example brief

```json
{"goal": "layerorder", "input": "$picture", "elements": "$elements"}
```

Bind each `$name` slot with `./art plan BRIEF --inputs '{"name":"relative/path"}'`, using the slot name without `$` and a path relative to the checkout.

## Options

See `./art describe layerorder --full` for the full contract.

| Field | Accepts | Default or requirement | Notes |
| --- | --- | --- | --- |
| `input` | `image` | Required | The picture. |
| `behind` | `image` | Optional | Accepted P1, the picture with the front group gone. |
| `layerset` | `layerset` | Optional | The set split from P1. Its composite and all its layers are kept. |
| `figure` | `image` | Optional | With front_group: the whole figure cut out of `input`, arms and all, as cutout.png of layeredge. Its outline then says what of the body the picture shows. Without it the colours beside the arm have to tell. |
| `elements` | `layerelements` or `json` | Optional | elements.json from layerfind, layeredge or partsplit, or parts.json from segment. |
| `places` | `object` | `null` | Answers to the numbered places of front_review, {"ALL": "drop", "P1": "arm_left"}, with "sheet": the sign on the sheet, so that answers for an older sheet stop. For missing paint drop leaves it on the ground where it is, keep lets it stand on the body, a member's name gives it to that member, and draft takes it off as shade of that member. Detached pieces take keep or drop, places drawn differently draft or drop, shade on the clothes draft or keep. Where a line of the clothes may break there, the place says why, and ALL does not answer it. |
| `goes_too` | `list` | `null` | Boxes [x0, y0, x1, y1] of what leaves with the front group though no member holds it, as the shade a hand casts on the clothes. There `behind` is right and `input` counts only at rest. Read them off places/clothes.png of front_review. |
| `front_review` | `bool` | `false` | Review the numbered front group on P0. The primary set is the unchanged P1 set. |
| `front_group` | `list` | `null` | Members back to front, each with name and image (full-canvas RGBA), optional parent, pivot [x,y], round_root, root_under, elbow [x,y], forearm mask, and bend [[x,y],[x,y]] or false. |
| `pixel_art` | `bool` | `null` | Leave out: the picture itself says whether it is pixel art and how large a cell is. true or false wins over that. In pixel art every cell of a layer is one colour, and is there or is not. |
| `profile` | `str` · `"coarse"`, `"rig"` | `"coarse"` | Part naming and order schema. |
| `depth` | `bool` | `false` | Start from a Depth Anything V2 Small depth map before the region votes (GPU). Off by default because region cues alone are more reliable on overlapping strata. |
| `cue` | `str` · `"both"`, `"edge"`, `"colour"`, `"none"` | `"both"` | Evidence from each region two elements share: edge (the front element's surface runs on into it, the back one meets an occlusion edge), colour (it matches one element's nearby colours) or both (edge, with colour where the edge cannot decide); none keeps the depth or segment order. |
| `strata` | `bool` | `true` | Split an element shown both in front of and behind another (a band around a figure) into NAME and NAME_front (NAME_front2 for a second one). |

## Outputs

Primary file `layerset.json` via `python`.

| File | Type | Bundle eligible |
| --- | --- | --- |
| `layerset.json` | `layerset` | Yes |
| `layers` | `directory` | Yes |
| `masks` | `directory` | Yes |
| `composite.png` | `image` | Yes |
| `order.json` | `json` | Yes |

## Requirements

| Requirement | Value |
| --- | --- |
| Packages | `PIL`, `numpy`, `scipy`, `cv2` |

## Resource estimates

| VRAM (MiB) | RAM (MiB) | Disk (MiB) | Seconds |
| --- | --- | --- | --- |
| 1500 | 4096 | 32 | 8 |

Measured on the following device classes.

| Vendor | Type | VRAM (GiB) | Architecture | Shared memory |
| --- | --- | --- | --- | --- |
| nvidia | cuda | 16 | sm_120 | No |

## Review

Check order.json pairs where things touch: the nearer element must be in front.

Use `./art describe layerorder --full` for integrity overrides.
