# tpjson

Export TexturePacker JSON hash and array metadata from an atlas or animation record.

Converts Artpipe atlas, flipbook, animexport or 25d.json metadata to TexturePacker JSON Hash and/or JSON Array with frames, rotated, trimmed, spriteSourceSize, sourceSize, pivot, meta and animations. When layout is both, writes texturepacker.json (hash) and texturepacker-array.json (array).

## Example brief

```json
{"goal": "tpjson", "input": "$atlas", "layout": "hash"}
```

Bind each `$name` slot with `./art plan BRIEF --inputs '{"name":"relative/path"}'`, using the slot name without `$` and a path relative to the checkout.

## Options

See `./art describe tpjson --full` for the full contract.

| Field | Accepts | Default or requirement | Notes |
| --- | --- | --- | --- |
| `input` | `atlas` or `flipbook` or `dirsprite` or `animexport` or `asset25d` | Required | Artpipe atlas.json, flipbook.json, animexport.json, or 25d.json. |
| `layout` | `str` · `"hash"`, `"array"`, `"both"` | `"hash"` | TexturePacker frames layout: hash object, array list, or both files. |
| `image` | `str` | `null` | Optional sibling image filename without directory separators for meta.image (e.g. atlas.webp or atlas.ktx2). |
| `name` | `str` | `null` | Default animation name when source metadata has no clip or frameTag entries. |

## Outputs

Primary file `texturepacker.json` via `python`.

| File | Type | Bundle eligible |
| --- | --- | --- |
| `texturepacker.json` | `texturepacker` | Yes |

## Checks

| Check | Requirement |
| --- | --- |
| `valid_spec` | Structural |

## Requirements

| Requirement | Value |
| --- | --- |
| Packages |  |

## Resource estimates

| VRAM (MiB) | RAM (MiB) | Disk (MiB) | Seconds |
| --- | --- | --- | --- |
| 0 | 128 | 2 | 1 |

Measured on the following device classes.

| Vendor | Type | VRAM (GiB) | Architecture | Shared memory |
| --- | --- | --- | --- | --- |
| amd | cpu | Unknown | x86_64 | Yes |

## Review

Verify frame rectangles, trim offsets, rotation flags, pivots and animation sequences in a 2D loader.

Use `./art describe tpjson --full` for integrity overrides.

## Results

- 4/4 showcase examples marked `works` and 0 marked `limitation` on 2026-12-16 (`output/showcase/tpjson/showcase.json`).
