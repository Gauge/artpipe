# splat

Package a Gaussian scan, a collision GLB and a short orbit preview.

Bind scan to a binary little-endian Gaussian PLY (float32 or Adobe half) or 32-byte SPLAT. NumPy renders depth-sorted ellipses on CPU.
Use ./art plan workflows/artpipe/splat.json --inputs '{"scan":"packages/splat-fixtures/measuring-tape.ply"}' --save sample from the main checkout, then ./art run data/artpipe/jobs/sample.json.
Scan bytes are unchanged. Set up for the source axis. The collision GLB uses +Y up and encloses retained centers in an axis-aligned or principal-axis box.
Angles are degrees. Set target and distance for interior cameras. The WebP uses base colors and a ping-pong orbit.
The preview uses one background for the whole orbit. Auto uses grey (#a0a0a0) if the retained points have an average brightness below 80 on a 0–255 scale, and black otherwise. Each point contributes in proportion to its opacity. Set background to #000000 to force black or supply another #rrggbb colour. The background field in backdrop.json records the colour used. Only the space behind the scan changes.

## Example brief

```json
{"goal": "splat", "input": "$scan", "arc": 16, "frames": 6, "size": 192}
```

Bind each `$name` slot with `./art plan BRIEF --inputs '{"name":"relative/path"}'`, using the slot name without `$` and a path relative to the checkout.

## Options

See `./art describe splat --full` for the full contract.

| Field | Accepts | Default or requirement | Notes |
| --- | --- | --- | --- |
| `input` | `splat` | Required |  |
| `background` | `str` | `"auto"` | Preview only. Use auto for grey behind dark scans and black otherwise, or set #rrggbb. |
| `size` | `int` · 64 to 2048 | `256` |  |
| `frames` | `int` · at least 2 | `8` |  |
| `fps` | `int` · 1 to 1000 | `8` |  |
| `arc` | `num` · 0 to 360 | `12` |  |
| `yaw` | `num` | `0` |  |
| `pitch` | `num` · -89 to 89 | `0` |  |
| `fov` | `num` · 1 to 179 | `40` |  |
| `target` | `list` | `null` | Center in GLB space [x,y,z]. Defaults to bounds center. |
| `distance` | `num` · above 0 | `null` |  |
| `proxy` | `str` · `"box"`, `"oriented"` | `"box"` |  |
| `min_opacity` | `num` · 0 to 1 | `0` |  |
| `up` | `str` · `"y"`, `"z"`, `"-y"` | `"y"` |  |

## Outputs

Primary file `backdrop.json` via `python`.

| File | Type | Bundle eligible |
| --- | --- | --- |
| `backdrop.json` | `json` | Yes |
| `collision.glb` | `glb` | Yes |
| `preview.webp` | `animation` | Yes |
| `scan` | `directory` | Yes |

## Requirements

| Requirement | Value |
| --- | --- |
| Packages | `numpy`, `PIL` |
| Solid | Yes |

## Resource estimates

| VRAM (MiB) | RAM (MiB) | Disk (MiB) | Seconds |
| --- | --- | --- | --- |
| 0 | 4000 | 16 | Unknown |

Measured on the following device classes.

| Vendor | Type | VRAM (GiB) | Architecture | Shared memory |
| --- | --- | --- | --- | --- |
| amd | cpu | Unknown | x86_64 | Yes |

## Review

Check visibility, motion, proxy fit and orientation in the target viewer. A single box can close walkable gaps.

Use `./art describe splat --full` for integrity overrides.

## Known issues

- Single-box collision proxies close openings such as arches; inspect colliders separately.
