# animmeta

Round-trip animation metadata across sheet edits and formats.

Attach, transfer and round-trip frame tags, durations, events, sockets, hitboxes and root motion across atlas, flipbook, dirsprite and animexport sheets.
Supply target to project metadata onto an edited, repacked, trimmed, rescaled or mirrored sheet using optional frame_map entries.
Sockets and hitboxes normalize to untrimmed frame [0..1] coordinates and transform accurately under rescale, offset and horizontal flip.
Outputs emit animmeta.json, sheet.png, atlas.json, flipbook.json, animexport.json and 25d.json with structural round-trip verification.
Use `"indexed":{"transparent":0,"reserved":{"7":"#FFA020"}}` for editable cels and tagged frame ranges. See [indexed cels](../../../../docs/artpipe/kinds/pixelize.md#indexed-cels).

## Example brief

```json
{"goal": "animmeta", "input": "$atlas", "frame_tags": [{"name": "cycle", "from": 0, "to": 3, "direction": "forward", "loop": true}], "events": [{"frame": 1, "tag": "contact"}]}
```

Bind each `$name` slot with `./art plan BRIEF --inputs '{"name":"relative/path"}'`, using the slot name without `$` and a path relative to the checkout.

## Options

See `./art describe animmeta --full` for the full contract.

| Field | Accepts | Default or requirement | Notes |
| --- | --- | --- | --- |
| `input` | `atlas` or `flipbook` or `dirsprite` or `animexport` or `animmeta` | Required | Source sheet or animation metadata JSON. |
| `target` | `atlas` or `flipbook` or `dirsprite` or `animexport` or `animmeta` | Optional | Optional edited target sheet JSON onto which metadata is transferred. |
| `metadata` | `animmeta` | Optional | Optional external animmeta.json to merge before inline overrides. |
| `image` | `image` | Optional | Optional explicit sheet PNG override. |
| `name` | `str` | `"animation"` | Clip or asset identifier. |
| `frame_map` | `list` | `null` | Optional per-target-frame source index, null, or {source?,flip_x?,offset?,scale?}; source may be null. |
| `frame_tags` | `list` | `null` | Optional [{name,from,to,direction?,loop?}] frame tags. |
| `durations_ms` | `list` | `null` | Optional per-frame positive integer durations in milliseconds. |
| `events` | `list` | `null` | Optional [{frame,tag,data?}] frame events. |
| `sockets` | `object` | `null` | Optional {name:[{x,y,angle?,visible?}\|null,...]} attachment points per frame. |
| `hitboxes` | `object` | `null` | Optional {name:[{x,y,w,h,kind?,active?}\|null,...]} boxes per frame. |
| `root_motion` | `list` | `null` | Optional per-frame [dx,dy,dz,dyaw] root deltas in metres and radians. |
| `coord_space` | `str` · `"normalized"`, `"pixels"` | `"normalized"` | Coordinate space for supplied sockets and hitboxes. |
| `keep_target_durations` | `bool` | `false` | When transferring to target, keep target frame durations instead of source durations. |
| `pixels_per_unit` | `num` · at least 0.001 | `null` | Optional pixels per metre for 25d.json and animexport.json. |
| `indexed` | `object` | `null` | Export cels/*.png and cels/timeline.json with shared indexed slots. Set transparent and reserved. For lossy conversion supply colors and alpha_threshold. |

## Outputs

Primary file `animmeta.json` via `python`.

| File | Type | Bundle eligible |
| --- | --- | --- |
| `animmeta.json` | `animmeta` | Yes |
| `sheet.png` | `image` | Yes |
| `atlas.json` | `atlas` | Yes |
| `flipbook.json` | `flipbook` | Yes |
| `animexport.json` | `animexport` | Yes |
| `25d.json` | `asset25d` | Yes |

## Checks

| Check | Requirement |
| --- | --- |
| `metadata_valid` | Structural |
| `roundtrip_preserved` | Structural |

## Requirements

| Requirement | Value |
| --- | --- |
| Packages | `PIL` |

## Resource estimates

| VRAM (MiB) | RAM (MiB) | Disk (MiB) | Seconds |
| --- | --- | --- | --- |
| 0 | 128 | 4 | 1 |

Measured on the following device classes.

| Vendor | Type | VRAM (GiB) | Architecture | Shared memory |
| --- | --- | --- | --- | --- |
| amd | cpu | Unknown | x86_64 | Yes |

## Review

Verify tag spans, event timestamps, socket/hitbox alignment and root deltas after sheet edits.

Use `./art describe animmeta --full` for integrity overrides.

## Results

- 5/6 showcase examples marked `works` and 1 marked `limitation` on 2026-12-16 (`output/showcase/animmeta/showcase.json`).
- “The timing survives the indexed conversion. Binary alpha hardens the edges of the tentacles.” (`output/showcase/animmeta/showcase.json`, `holdjelly`)
- “Keep the original sheet for translucent edges.” (`output/showcase/animmeta/showcase.json`, `holdjelly`)
