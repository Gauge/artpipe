# damage

Stamp approved decals into cumulative intact, worn and broken maps across facings.

Read when: stamping cumulative `intact`, `worn` and `broken` decal states across registered facing maps on CPU.

## Usage

Supply 8-bit `images` flattened in `roles` order (starting with `albedo`, plus optional `normal`/`height`/`ao`/`roughness`/`orm`/`emissive`/`rim`; set `normal_y: "up"|"down"` whenever `normal` is listed), `decals`, and `stamps` (`state`: `worn`|`broken`, top-left normalized `uv: [u, v, w, h]`, and either `paint: {role: decal_idx}` or `erase: decal_idx`). Optional `parts` and `pivots` track per-facing bounds.

```sh
./art plan '{"goal":"damage","images":["input/wall.png"],"decals":["input/chip.png"],"stamps":[{"state":"worn","uv":[0.2,0.2,0.5,0.4],"paint":{"albedo":0}},{"state":"broken","uv":[0.4,0.4,0.6,0.6],"erase":0}]}' --save wall-damage
./art doctor --job wall-damage
```

Or run `./art run workflows/artpipe/damage.json`. `worn` stamps apply first and persist into `broken`; `paint` blends inside visible pixels and `erase` lowers alpha across all maps. Writes straight-RGBA `{intact,worn,broken}/<facing>/<role>.png`, `mask.png`, `damage.json` and `25d.json`.

## Review

Check decal registration, erased edges and untouched pixel counts for each facing.

Run `./art describe damage --full` for fields, defaults, outputs and requirements.
