---
audience: caller
covers: [tools/artpipe/voxstack*.py]
verified: 4f35f1ff4
---
# voxstack: stacked slices and voxels
Read when: slicing a GLB or a .vox file for sprite stacking

Fields and defaults: `./art describe voxstack`.

Use `voxstack` to voxelize and Z-slice a self-contained GLB (headless Blender) or slice a MagicaVoxel `.vox` file (CPU) into a horizontal strip (`strip.png`), per-slice PNGs (`slices/`), metadata (`stack.json` with `pitch`, `pivot`, and `slice_count`), and rotated Pillow previews (`preview.png` and `previews/`).

```sh
./art run workflows/artpipe/voxstack.json
./art make voxstack '{"input":"input/prop.glb","size":32,"slices":16,"pitch":1,"colors":16,"export_vox":true}'
./art make voxstack '{"input":"input/model.vox","pitch":1.5,"palette":["#1b1b2f","#e43f5a","#f4f4f4"]}'
```

- Set `size` (`N` or `[w, h]` in `4..256`), `slices` (`1..256`), `pitch` (vertical pixels per slice), `pivot` (`[0..1, 0..1]`), `margin`, and `fit` (`fill` spans all slices with uniform XY; `cubic` enforces equal XYZ voxel scale).
- `fill_interior` (`true` by default) fills closed mesh interiors; `shading` accepts `auto` (`lit` for GLB and one-coloured `.vox`, else `unlit`), `lit`, or `unlit`.
- Pass `palette` (hex list, palette file, or `@step/pixelize.json`) or `colors` (`1..256`) to lock one shared Oklab palette across all slices through `pixelize`, plus optional 1px per-slice `outline`.
- Set `export_vox: true` to emit a MagicaVoxel v150 `model.vox` (max 256 per axis, <=255 colors), and configure previews with `preview`, `preview_angles`, `preview_scale`, and `preview_squash`.
