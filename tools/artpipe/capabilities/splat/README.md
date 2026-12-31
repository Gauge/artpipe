# splat

Package a Gaussian scan, a collision GLB and a short orbit preview.

Supply a binary little-endian Gaussian PLY file or 32-byte SPLAT. Set `up` to match the scan. Use `up: "-y"` for a [splatgen](../splatgen/README.md) output. The scan bytes stay unchanged. `collision.glb` is a +Y-up box proxy and can block walkable gaps.

```sh
./art plan workflows/artpipe/splat.json --inputs '{"scan":"input/scan.ply"}' --save backdrop
```

Use `target` and `distance` for interior views. Check the single orbit background and recorded orientation in `backdrop.json`. Inspect the collision proxy separately in the target viewer.

## Review

Check visibility, motion, proxy fit and orientation in the target viewer. A single box can close walkable gaps.

Run `./art describe splat --full` for fields, defaults, outputs and requirements.

## Known issues

- Single-box collision proxies close openings such as arches; inspect colliders separately.
