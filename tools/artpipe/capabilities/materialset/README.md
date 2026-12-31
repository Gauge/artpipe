# materialset

Generate procedural tileable PBR maps, architectural trim sheets or decal atlases with stated UV conventions, reusing tile and normalmap.

Read when: generating processor-only physically based rendering (PBR) map sets (`albedo`, `normal`, `height`, `roughness`, `metallic`, ambient occlusion `ao`, and glTF packed occlusion-roughness-metallic `orm` with red=ambient occlusion, green=roughness, blue=metallic), horizontal trim sheets or straight red-green-blue-alpha decal atlases.

## Modes and layouts

- **`pbr`:** tileable surface from procedural `pattern`, optional `input`, [periodic `field`](../../../../docs/artpipe/kinds/tile.md#periodic-fields), or masked `layers` (`tileable: false` disables periodic seam correction and wrapping).
- **`trim` and `decal`:** automatic strips/decals or explicit `parts` rectangles (`[x,y,w,h]` leaving room for `padding`, using zero-based `sources` indices; cannot combine with `input`, `field`, `layers`, `strip_count` or `decal_count`). `uv_layout.json` records `uv_origin`, `normal_convention`, colour spaces and metre-scaled texture-coordinate (UV) bounds.

```sh
./art plan '{"goal":"materialset","mode":"pbr","size":512,"pattern":"bricks","scale":4,"normal_convention":"opengl","uv_origin":"bottom-left","seed":17}' --save brick-mat
./art doctor --job brick-mat
```

Pass `kit` (`@tileSet` or `@RUN:tileSet`) to inherit `texels_per_meter` and exact `palette` across a set (cannot combine with `palette`, `texels_per_meter` or `lights`). Use `pack` to pack 8-bit source channels into `packed.png` (prefix `!` to invert, or use a constant `0..1`).

## Parts, layers and photometric capture

- **Reuse or recolour a trim/decal part:** point `sources` at `@sheet/parts/ID` and set `reuse: 0` with a new hex `albedo`, keeping `size` and `normal_convention`.
- **Terrain/layer blends (`pbr`):** pass opaque tiles and matching full-size masks in `sources` and `layers`; set `tileable: false` for non-periodic masks. `layers/ID/` keeps source tiles and masks for swapping one source later.
- **Photometric capture (`pbr`):** pass the first opaque equal-power sRGB shot as `input`, the rest in `views`, at least three light directions in `lights` (`+X` right, `+Y` up, `+Z` toward camera), optional `parallel` shots for `specular.png`, and optional zero-based `holdout` (with ≥4 views) for `relit.png` and `residual.png`. Check `known.png` and `confidence.png`; shadows, motion and interreflection bias the solve, and measurements skip seam correction.

Inspect the assembled material in a repeating grid under the intended lighting.

## Review

Inspect preview.png for 2x2 repeat seams (pbr), horizontal wrap and strip bevel alignment (trim), or alpha halo and padding clearance (decal), plus normal/ORM consistency.

Run `./art describe materialset --full` for fields, defaults, outputs and requirements.

## Known issues

- Procedural surfaces are calculated without a model and can look synthetic; inspect preview.png before use.
- Clipped bright areas in photometric capture stay unknown and must be masked out.
