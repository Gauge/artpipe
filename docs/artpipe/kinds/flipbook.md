---
audience: caller
covers: [tools/artpipe/flipbook*.py, tools/artpipe/vfx3d*.py]
verified: ffb0f4dad
---
# flipbook: timing and UVs for an engine
Read when: exporting a sprite sheet's timing and UV coordinates, or baking Blender effect sheets.

`flipbook` reads `atlas.json`, verifies its sibling PNGs on the processor, writes engine-neutral `flipbook.json` (`artpipe.flipbook.v1`) and copies the verified PNG pages beside it.

## Usage

```sh
./art plan workflows/artpipe/flipbook.json
./art run workflows/artpipe/flipbook.json
./art make flipbook '{"input":"path/to/atlas.json","origin":"bottom-left"}'
```

Pass an `atlas.json` path or `@id/atlas.json` from `particles`, `vfx3d`, `animate`, `atlas`, `atlaspack` or `dirsprite` (optional `name` defaults to the atlas folder name).

- `origin` defaults to `top-left` (Godot, Web, Phaser); `bottom-left` (Unity, OpenGL) flips V and the vertical pivot. Read normalized `uvs[i]` as `[u0, v0, u1, v1]`.
- `blend` (`normal`, `additive-src-alpha`, `additive`, `premultiplied`, `multiply`, `screen`) and boolean `loop` inherit from the atlas, defaulting to `normal` and `true`.
- `timeline` stores `count`, `fps`, `duration_ms`, `duration_s`, `uniform`, `durations_ms`, `starts_ms` and `ends_ms`; use per-frame `pivots` and `frame_sizes` when present.
- Verifies PNG paths, sizes, bounds, durations and pivots. Trimmed or rotated frames require packed metadata (`meta.packer` or `meta.pages`).

## Which sheet block to choose

| Need | Block |
| --- | --- |
| Engine-neutral UVs and timeline (`flipbook.json`) | `flipbook` |
| TexturePacker JSON (`hash`/`array`) | `tpjson` or `atlaspack` (`texturepacker`) |
| Multi-state / multi-facing sprites with events and root deltas | `animexport` or `animmeta` with plain sheets or packed sheets with source metadata and companion pages |
| Packed power-of-two atlas + `.ktx2` | `atlaspack` + `ktx2` |
| 9-slice interface widgets | `uikit` |

## Blender VFX flipbooks

The `fx` goal defaults to `particles`. Set `engine: "vfx3d"` for Blender effects (`smoke` default, `fire`, `explosion` via Mantaflow gas; `magic_ring`, `sparks` via Geometry Nodes; `preset` is a deprecated alias for `effect`).

```sh
./art plan '{"goal":"fx","engine":"vfx3d","effect":"magic_ring","palette":["#6556ff","#14d9ff","#e6ffff"],"samples":32,"glow":1.6,"blend":"additive-src-alpha","loop":true,"seed":17,"motion_vectors":true}'
```

`vfx3d` uses `frames` (default `8`, `2..256`), square `resolution` (default `64`, `32..2048`), `fps: 12`, `front` camera, `samples: 16` (`1..256`), `blend: "normal"`, `loop: false`, and gas defaults `sim_resolution: 32`, `density: 0.8`. Supply `color` or a dark-to-bright 3-colour `palette` (for example `["#8a1c04","#ff7a18","#ffe9a3"]` for fire); without either, effects render grey for later tinting.

`motion_vectors: true` writes `motion_vectors.png` using atlas UVs. Decode linear RG bytes as `(RG - 128) * meta.motion_vectors.pixels_per_unit` for forward pixel motion right and down (negate Y for `bottom-left`). Inspect fast motion, repeated frames and loop crossfades for ghosting at playback size.
