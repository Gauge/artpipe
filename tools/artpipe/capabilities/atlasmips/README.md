# atlasmips

Generate coverage-preserving mip levels from atlas, atlaspack or one image.

Read when: generating alpha-coverage-preserving mipmap chains on CPU for a single image or single/multi-page atlas.

## Usage

Supply `input` (`atlas.json` from `atlas`/`atlaspack`, or an image), optional ordered tangent-space `normal` pages matching each albedo page, `cutoff` (`1..255`, default `128`, alpha byte visibility threshold) and optional `levels` cap.

```sh
./art plan '{"goal":"atlasmips","input":"input/atlas.json","cutoff":128,"levels":3}' --save atlas-mips
./art doctor --job atlas-mips
```

- Colour filters in premultiplied space and preserves alpha coverage per page without altering base images; supply enough atlas padding for the lowest mip level.
- Writes `levels/` PNGs and `mips.json` (dimensions, measured coverage, and `mixed_frames` naming the first mip level where neighbouring frames bleed together).

## Review

Inspect fine features, atlas gutters, alpha coverage and normal direction at the smallest usable level.

Run `./art describe atlasmips --full` for fields, defaults, outputs and requirements.
