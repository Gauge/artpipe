# modsprite

Export swappable sprite layers, socket previews and palette tables.

Index images and optional matching tint masks from zero. Each item assigns a slot and aligns its local anchor (default [0,0]) with a canvas socket.
Order slots back to front. Each look selects at most one item per slot. character.json records the resolved stack.
A grayscale mask controls color one. RGB channels mix up to three palette colors by coverage. Channel sums above one normalize. Alpha stays unchanged. Folds and highlights stay: each pixel is the mixed color times its own brightness over the median brightness of the part, which character.json records as tint_light.
Read original layers and RGB masks in layers/, 1-row sRGB tables in palettes/ and composites plus marked sockets in previews/.
Bind project PNGs for `body`, `arm`, `glove` and `arm_mask` with `--inputs`. Use the example’s canvas, or adjust its sockets and anchors to suit your source sizes.

## Example brief

```json
{"goal": "modsprite", "images": ["$body", "$arm", "$glove"], "masks": ["$arm_mask"], "size": [256, 256], "sockets": {"root": [100, 150], "shoulder": [147, 110]}, "order": ["body", "sleeve", "cover"], "items": {"base": {"image": 0, "slot": "body", "socket": "root", "anchor": [100, 150]}, "plain": {"image": 1, "slot": "sleeve", "socket": "shoulder", "anchor": [147, 110], "mask": 0}, "padded": {"image": 2, "slot": "cover", "socket": "shoulder", "anchor": [147, 110]}}, "palettes": {"blue": ["#246fad"], "green": ["#4b9582"]}, "looks": {"day": {"items": ["base", "plain"], "palette": "blue"}, "night": {"items": ["base", "plain"], "palette": "green"}, "covered": {"items": ["base", "plain", "padded"]}}}
```

Bind each `$name` slot with `./art plan BRIEF --inputs '{"name":"relative/path"}'`, using the slot name without `$` and a path relative to the checkout.

## Options

See `./art describe modsprite --full` for the full contract.

| Field | Accepts | Default or requirement | Notes |
| --- | --- | --- | --- |
| `images` | list of `image` | Required |  |
| `masks` | list of `image` | Optional |  |
| `size` | `list` | Required | Positive integer canvas size [width, height]. |
| `sockets` | `object` | Required | Nonempty map of lowercase socket IDs to integer [x, y] positions inside the canvas. |
| `order` | `list` | Required | Unique lowercase slot IDs ordered back to front. |
| `items` | `object` | Required | Nonempty map of lowercase item IDs to {slot, socket, image, mask?, anchor?}. |
| `palettes` | `object` | `{}` | Map of lowercase palette IDs to 1..3 #rrggbb hex colors. |
| `looks` | `object` | Required | Nonempty map of lowercase look IDs to {items, palette?} with at most one item per slot. |

## Outputs

Primary file `character.json` via `python`.

| File | Type | Bundle eligible |
| --- | --- | --- |
| `character.json` | `json` | Yes |
| `layers` | `directory` | Yes |
| `previews` | `directory` | Yes |
| `25d.json` | `asset25d` | Yes |

## Requirements

| Requirement | Value |
| --- | --- |
| Packages | `PIL`, `numpy` |

## Resource estimates

| VRAM (MiB) | RAM (MiB) | Disk (MiB) | Seconds |
| --- | --- | --- | --- |
| 0 | 256 | 4 | 1 |

Measured on the following device classes.

| Vendor | Type | VRAM (GiB) | Architecture | Shared memory |
| --- | --- | --- | --- | --- |
| amd | cpu | Unknown | x86_64 | Yes |

## Review

Check socket placement, layer order and palette bleed on each look.

Use `./art describe modsprite --full` for integrity overrides.

## Results

- 3/3 showcase examples marked `works` and 0 marked `limitation` on 2026-12-16 (`output/showcase/modsprite/showcase.json`).
