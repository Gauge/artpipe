---
audience: caller
covers: [tools/artpipe/atlaspack.py]
verified: eac92cad8
---
# atlaspack: trimmed atlases with pages
Read when: packing trimmed sprites or interface parts tightly

Use `atlaspack` for trimmed, extruded, padded MaxRects packing with optional rotation, power-of-two sizing, and multi-page splitting. For a plain grid use [atlas](atlas.md).

```sh
./art run workflows/artpipe/atlaspack.json
./art make atlaspack '{"input":"path/to/frames","trim":true,"extrude":1,"padding":2,"max_size":[1024,1024],"power_of_two":true}'
```

- Requires exactly one of `input` (PNG directory, `@id/frames`, or `vid2sheet` `frames.json`) or an ordered `frames` list. Run `./art describe atlaspack` for all options and neutral defaults.
- Trims borders with alpha `<= trim_alpha` (default `0`) while recording `sourceSize`, `sourceOffset`, `spriteSourceSize`, and normalized `pivot` in `atlas.json`.
- Extrudes outer edge pixels by `extrude` (default `1`) outside each UV `frame` rect and separates extruded boxes and page edges by `padding` (default `2`).
- Splits across `atlas-00.png`, `atlas-01.png`, … (`atlas.png` for one page) when `max_size` is exceeded, and rejects any single frame larger than `max_size` after trim, extrude, and padding.
- Set `power_of_two: true` for power-of-two pages (requires power-of-two `max_size`) and `allow_rotation: true` for 90° clockwise rotation. Chain `@id/atlas.json` into `flipbook` for normalized UVs and page indices.
