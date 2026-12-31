---
audience: caller
covers: [tools/artpipe/flipbook*.py, tools/artpipe/vfx3d*.py]
verified: 4f35f1ff4
---
# flipbook: timing and UVs for an engine
Read when: exporting a sheet, or baking Blender effects

`flipbook` reads `atlas.json` and verifies its sibling PNGs on the CPU. It writes engine-neutral `flipbook.json` (`artpipe.flipbook.v1`) and copies the verified PNG pages beside it.

## Usage

```sh
./art plan workflows/artpipe/flipbook.json
./art run workflows/artpipe/flipbook.json
./art make flipbook '{"input":"path/to/atlas.json","origin":"bottom-left"}'
```

Set `input` to a local atlas JSON path or `@id/atlas.json` from `particles`, `vfx3d`, `animate`, `atlas`, `atlaspack` or `dirsprite`. The optional nonempty `name` defaults to the atlas directory name.

- `origin` defaults to `top-left`. Switching between `top-left` and `bottom-left` flips V and the vertical pivot. Read normalized `uvs[i]` as `[u0, v0, u1, v1]`. A grid ignores padding.
- `blend` and the Boolean `loop` inherit the atlas values, falling back to `normal` and `true`. Blends include `normal`, `additive-src-alpha`, `additive`, `premultiplied`, `multiply` and `screen`.
- `timeline` stores `count`, `fps`, `duration_ms`, `duration_s`, `uniform`, `durations_ms`, `starts_ms` and `ends_ms`. Use per-frame `pivots` and `frame_sizes` when present.
- The step checks sibling PNG paths, sizes, bounds, durations and pivots. Rotated and trimmed frames need packed metadata (`meta.packer` or `meta.pages`). Read the page indices, source offsets and rotation flags when present.

## Which engine, which sheet block

| Target / need | Block | Notes |
| --- | --- | --- |
| Engine-neutral UVs & timeline (`flipbook.json`) | `flipbook` | Set `origin` (`top-left` Godot/Web/Phaser, `bottom-left` Unity/OpenGL) |
| TexturePacker JSON (`hash`/`array`) for Godot, Unity, Phaser, Pixi | `tpjson` (or `atlaspack` with `texturepacker`) | Packed or grid sheets with trimmed frames |
| Multi-state / multi-facing sprites with events & root deltas | `animexport` / `animmeta` | One untrimmed, unrotated sheet per state |
| Packed atlas + GPU-compressed textures (`.ktx2`) | `atlaspack` + `ktx2` | Power-of-two pages, trim, gutter padding |
| 9-slice HUD widgets & interactive states | `uikit` | Normal/hover/pressed/disabled + nine-slice UVs |

## Blender VFX flipbooks

Review repeated frames, ghosting and detail at playback size.

```sh
./art plan '{"goal":"fx","engine":"vfx3d","effect":"magic_ring","palette":["#6556ff","#14d9ff","#e6ffff"],"samples":32,"glow":1.6,"blend":"additive-src-alpha","loop":true,"seed":17,"motion_vectors":true}'
```

The `fx` goal defaults to `particles`. With `engine` set to `vfx3d`, `effect` defaults to `smoke`. Smoke, `fire` and `explosion` bake Mantaflow gas. `magic_ring` and `sparks` use Geometry Nodes. `preset` is a deprecated alias for `effect`.

`vfx3d` takes `frames` (default 8, 2–256) and a square `resolution` (default 64, 32–2048) where `particles` takes `count` and `size`. It defaults to 12 fps, `front` camera, 16 samples (1–256), zero blur and glow, `normal` blend and `loop=false`. Gas effects default to `sim_resolution=32` and `density=0.8`. Choose a `color` or a three-color `palette` to replace the neutral ramp. Without either, every effect is grey, to be tinted later. For a fire in its own colors pass them from dark to bright, for example `"palette":["#8a1c04","#ff7a18","#ffe9a3"]`.

`motion_vectors=true` writes `motion_vectors.png` using the atlas UVs. Decode linear RG bytes as `(RG - 128) * meta.motion_vectors.pixels_per_unit` for forward motion in pixels, right and down. Negate Y for bottom-left coordinates. Inspect fast motion and loop crossfades for ghosting.
