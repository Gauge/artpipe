# inkpaint

Transfer flat colors from a painted key to closed regions under unchanged ink.

`./art run workflows/artpipe/inkpaint.json` paints a second drawing from a painted key. Repeat per drawing with its nearest approved key and corresponding outlines. Use transparent lines or opaque lines on solid paper. Every nonzero alpha or non-paper pixel is ink. `bounds` registers ink rectangles, `canvas` registers whole frames.

Four-connected regions touching the border stay open. Maximum-overlap assignment transfers the main colour of each key region: the one RGBA most of its pixels have, or the middle one when most lie within 16 levels of it, as in generated and JPEG paint. Split children can share it. Parts without a main colour, transparent keys and weak matches stay empty in the fill layer and white in `holes.png`. `ids.png` gives each closed region a 16-bit ID (zero outside). Each unpainted region has a `hole_reason` in `paint.json`. New regions without a matching key are left for manual fill. Edit by ID with `paint.json` or open `layers.ora`. Inspect gaps and large deformations manually.
Use `"extract":{"ink_min":140,"paper_tolerance":12,"gap_px":2}` with or without a painted key pair. Contrast is the largest channel difference from paper, or alpha on transparent drawings. Intermediate pixels go to tone.png. The ink layer retains original colors. Inspect corrections.png for short bridges along rows, columns or diagonals. Check thin lines and downsampled tone for loss or moiré. Without keys all closed fills remain unresolved.

## Example brief

```json
{"goal": "inkpaint", "input": "$drawing", "key_ink": "$lines", "key_paint": "$colors"}
```

Bind each `$name` slot with `./art plan BRIEF --inputs '{"name":"relative/path"}'`, using the slot name without `$` and a path relative to the checkout.

## Options

See `./art describe inkpaint --full` for the full contract.

| Field | Accepts | Default or requirement | Notes |
| --- | --- | --- | --- |
| `input` | `image` | Required |  |
| `key_ink` | `image` | Optional | Supply together with key_paint (required unless extract is set). |
| `key_paint` | `image` | Optional | Supply together with key_ink (required unless extract is set). |
| `paper` | `list` | `[255, 255, 255]` | Exact RGB byte triplet (0..255) for opaque drawings. |
| `align` | `str` · `"bounds"`, `"canvas"` | `"bounds"` |  |
| `min_overlap` | `num` · 0 to 1 | `null` | Optional minimum fraction of target region covered by assigned key. |
| `max_holes` | `int` · at least 0 | `null` |  |
| `extract` | `object` | `null` | Required when key_ink/key_paint are omitted. Integer ink_min, optional paper_tolerance (default 0; 0 <= paper_tolerance < ink_min <= 255) and gap_px (0..64, default 0). |

## Outputs

Primary file `composite.png` via `python`.

| File | Type | Bundle eligible |
| --- | --- | --- |
| `composite.png` | `image` | Yes |
| `ink.png` | `image` | Yes |
| `ids.png` | `image` | Yes |
| `holes.png` | `image` | Yes |
| `paint.json` | `inkpaint` | Yes |
| `layers.ora` | `ora` | Yes |
| `layout.json` | `metadata` | No |
| `25d.json` | `asset25d` | Yes |

## Checks

| Check | Requirement |
| --- | --- |
| `ink_preserved` | Structural |
| `holes` | <= `max_holes` |

## Requirements

| Requirement | Value |
| --- | --- |
| Packages | `PIL`, `numpy`, `scipy` |

## Resource estimates

| VRAM (MiB) | RAM (MiB) | Disk (MiB) | Seconds |
| --- | --- | --- | --- |
| 0 | Unknown | Unknown | Unknown |

## Review

Inspect split colors, new holes and ink at native size.

Use `./art describe inkpaint --full` for integrity overrides.

## Results

- 5/7 showcase examples marked `works` and 2 marked `limitation` on 2026-12-16 (`output/showcase/inkpaint/showcase.json`).
- “A new open mouth has no painted match and stays transparent.” (`output/showcase/inkpaint/showcase.json`, `inksurprise`)
- “Paint the white area shown in the unresolved mask.” (`output/showcase/inkpaint/showcase.json`, `inksurprise`)

## Known issues

- “The new circle stays unpainted and appears in white on the holes map.” (`output/showcase/inkpaint/showcase.json`, `sweet`)
