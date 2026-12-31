# objectviews

Crop pictures of one object from two to four sides to one shared scale for a mesh, and record the way back.

Use it before mesh with front, left, back and right. All pictures must come from one camera distance, or from one enlargement.

## Example brief

```json
{"goal": "objectviews", "front": "$front", "left": "$left", "back": "$back", "right": "$right", "pair": true}
```

Bind each `$name` slot with `./art plan BRIEF --inputs '{"name":"relative/path"}'`, using the slot name without `$` and a path relative to the checkout.

## Options

See `./art describe objectviews --full` for the full contract.

| Field | Accepts | Default or requirement | Notes |
| --- | --- | --- | --- |
| `front` | `image` | Required | The object alone on transparency, seen from the front. |
| `left` | `image` | Optional | The figure's own left side: it looks to the left edge. |
| `back` | `image` | Optional | Seen from behind. |
| `right` | `image` | Optional | The figure's own right side: it looks to the right edge. |
| `pair` | `bool` | `false` | The pictures show two mirrored things, such as boots. Take the figure's own left one. |
| `tolerance` | `num` · 0 to 30 | `8` | Largest difference in height between the views, in percent. |
| `straight` | `bool` | `false` | The object stands in its own straight position, turned by exactly 90 degrees each time. Opposite views must then mirror each other. |
| `lift` | `bool` | `false` | Also write light_*.png with lifted shadows, for the shape only. Take colours from the plain crops. |

## Outputs

Primary file `front.png` via `python`.

| File | Type | Bundle eligible |
| --- | --- | --- |
| `front.png` | `image` | No |
| `views.json` | `json` | Yes |

## Requirements

| Requirement | Value |
| --- | --- |
| Packages | `numpy`, `scipy`, `PIL` |

## Resource estimates

| VRAM (MiB) | RAM (MiB) | Disk (MiB) | Seconds |
| --- | --- | --- | --- |
| 0 | 400 | 10 | 2 |

Measured on the following device classes.

| Vendor | Type | VRAM (GiB) | Architecture | Shared memory |
| --- | --- | --- | --- | --- |
| amd | cpu | Unknown | x86_64 | Yes |

## Review

Look at the four crops: same object, same height, nothing cut off, only one of a pair.

Use `./art describe objectviews --full` for integrity overrides.
