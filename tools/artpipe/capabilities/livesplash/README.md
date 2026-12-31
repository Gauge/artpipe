# livesplash

Animate named parts of one layered picture in a browser splash that opens from disk.

Results vary from one input to the next. Look at each one before you use it.

For a Live2D-style browser splash, living picture or layered animated splash, start with a layered picture. When layerset.json carries tree.json with part motions (turn, hinge, swing, slide, bend, flow, scale_from), omit motions to animate directly from the tree, with perspective, carriers and back faces. Every part keeps its own pace: seconds in its tree motion, or your play. Parts that sit on a bending part move at its pace. What neither names stays still, so a parked cart does not roll. For a first look at everything use {"*": true}. review.json says under still why a part rests or moves less than its range, and under shadows which cast shadow stays while its thing moves. Without a tree set motions by exact layer name (wave, drift, glow or breathe). Unnamed layers stay still.
Before export, hide each moving cutout and check that the item is gone from the background and any other cutout. Remove baked copies from those layers and complete the revealed surface before export. If drift would uncover a gap or a visible outline in the backing, the exporter holds the edge and shortens the interior drift. Inspect both motion extremes even when the report is clear.
Keep the splash folder together and double-click index.html. The page reads the sibling PNGs without a server and offers pause and still comparison. parts.json records positions, draw order and tree metadata. review.json names limited drift, possible baked copies, and significant detached pieces.

## Part trees

Keep `tree.json` beside `layerset.json` and set the stack's `tree` to that filename. Each part uses its layer's name. Set `parent` to the part that carries it. Set `moves_with` for separate paint that should follow a part without merging with it.

Give the part a `motion` with its `kind` and `range`. At zero it stands as drawn. `turn` and `swing` use the part's `joint`, `hinge` turns along an edge, `slide` goes towards a point and `bend` follows a line. `flow` runs texture along a line in pixels per second. Degrees run clockwise as seen. A positive hinge angle brings the part nearer. `seconds` is the length of one loop. A negative value reverses it.

For a part drawn in perspective, `plane` gives the four ordered corners of a rectangle and `size` gives its true proportions. Use the square round a wheel rim. A hinge lies on corners 1 and 2. If a flat part turns past edge-on, give it the hidden side in `faces`.

A shadow row names its caster with `of`. A `rest_only` shadow switches off on motion. A moving shadow can slide with its caster. For a changing projection on turns, give the light direction and planes for the caster and receiver. A `match` below 0.4 points to a mismatch in the light or plane. Reflections and painted light through an opening generally belong to the resting picture. Leave a door open if its painted strip of light would otherwise remain when it shuts.

### Setting small motions by hand

- After editing `tree.json`, remove `tree_sha256` from `layerset.json`. Otherwise the set is refused.
- For a part that bends, add an entry to `bend_groups` in `tree.json`, even if it bends alone: `{"driver": "cloth", "members": ["cloth"], "pivot": [x, y], "zone": [[x1, y1], [x2, y2]]}`. Without it, single light dots can show on the cloth. `pivot` is the start of the bend line, `zone` its start and end.
- A part that touches the picture's edge opens a gap there when it bends or turns. Use `scale_from` with `line` along that edge.
- Every loop starts at rest. To keep parts out of step, give them different `seconds` and uneven ranges. The whole picture repeats only when all loops fit into one common length.
- Expect thin jagged lines at 200% where two parts meet and move apart. Overlapping the lower part's mask by about 24 pixels beneath the upper one makes them smaller but does not remove them all.
- A part has one bend. A wave that runs along a cloth, light that travels over it and dust are not possible with a part tree. `glow` works only through `motions`, without a tree.

## Example brief

```json
{"goal": "livesplash", "layerset": "$layerset", "motions": {"cloth": "wave", "clouds": "drift", "light": "glow", "figure": "breathe"}}
```

Bind each `$name` slot with `./art plan BRIEF --inputs '{"name":"relative/path"}'`, using the slot name without `$` and a path relative to the checkout.

## Options

See `./art describe livesplash --full` for the full contract.

| Field | Accepts | Default or requirement | Notes |
| --- | --- | --- | --- |
| `layerset` | `layerset` | Required | An aligned sRGB stack from layerise or layerfill. |
| `still` | `image` | Optional | Original registered picture for comparison; defaults to the rest composite. |
| `motions` | `object` | `null` | Optional map of exact layer name to wave, drift, glow or breathe. When omitted, motions come from tree.json beside layerset.json. |
| `play` | `object` | `null` | Pace of the tree's motions: part name to seconds a loop (below 0 the other way round), true for a usual pace, false for still. * speaks for all others. |

## Outputs

Primary file `splash` via `python`.

| File | Type | Bundle eligible |
| --- | --- | --- |
| `splash` | `directory` | Yes |
| `splash/index.html` | `html` | No |
| `splash/still.png` | `image` | No |
| `splash/review.json` | `json` | No |

## Requirements

| Requirement | Value |
| --- | --- |
| Packages | `PIL`, `numpy`, `scipy`, `cv2` |

## Resource estimates

| VRAM (MiB) | RAM (MiB) | Disk (MiB) | Seconds |
| --- | --- | --- | --- |
| 0 | 228 | 6 | 4 |

Measured on the following device classes.

| Vendor | Type | VRAM (GiB) | Architecture | Shared memory |
| --- | --- | --- | --- | --- |
| amd | cpu | Unknown | x86_64 | Yes |

## Review

Open index.html directly from disk. Compare the still and check each moving part at its extremes for a second copy, a hole or scraps of other objects.

Use `./art describe livesplash --full` for integrity overrides.
