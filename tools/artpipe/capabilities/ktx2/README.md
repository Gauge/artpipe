# ktx2

Encode a texture or sprite atlas to Khronos KTX2 with Basis Universal (ETC1S or UASTC).

Read when: encoding a raster texture or sprite atlas to validated Khronos KTX2 on CPU with pinned KTX-Software (Apache-2.0).

## Usage

Choose `codec: "etc1s"` (default, smaller BasisLZ) or `"uastc"` (higher fidelity, optional `zstd` 0–22 and `uastc_rdo`). Set `color_space: "srgb"` for colour/albedo or `"linear"` for normals/data maps (`normal_mode: true` requires `linear` and cannot combine with `premultiply_alpha: true`).

```sh
./art plan '{"goal":"ktx2","input":"input/sheet.png","codec":"uastc","zstd":9,"mipmaps":true}' --save sheet-ktx2
./art doctor --job sheet-ktx2
```

- **Channel packing:** supply extra 8-bit images in `sources` (`src1`, `src2`, … after `input` as `src0`) with `pack` (e.g. `["src0.r","!src1.g","src2.b",1]`, `color_space: "linear"`); `packed.png` saves the exact encoder input.
- **Outputs & verification:** writes `texture.ktx2` (checked with `ktx validate`) and `ktx2.json`. Set `verify_mips: true` to decode every level to `decoded/<level>.png` and record channel MAE, alpha coverage or normal angular error.

## Review

Inspect transcoded GPU texture quality on target hardware, especially alpha fringes, gradients and fine sprite edges.

Run `./art describe ktx2 --full` for fields, defaults, outputs and requirements.
