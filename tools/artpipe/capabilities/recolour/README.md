# recolour

Change colours inside an optional mask by perceptual shift, palette mapping, palette lock or painted colour key.

Read when: changing colours deterministically on the CPU inside an optional `mask` or `protect` mask without regenerating pixels.

## Guarantees and masks

Pixels where `mask` is `0` or `protect` is `255` stay byte-identical. In `shift` and `map`, grey mask values blend smoothly; `lock` and `quantise` treat any nonzero mask pixel as selected. Source alpha stays unchanged unless `alpha_threshold` binarises alpha (in `lock` or `quantise`) or `mode` is `key`.

```sh
./art plan '{"goal":"recolour","input":"input/cloak.png","mask":"input/cloak-mask.png","mode":"shift","hue":30}' --save cloak-hue
./art doctor --job cloak-hue
```

## Modes

- **`shift` (default):** perceptual shift in CIE Lab (`space: "lab"`, default) or Oklab (`space: "oklab"`, rejects `srgb`) via `shift: [dL, da, db]` or `hue`, `chroma`, `chroma_scale` and `lightness`.
- **`map`:** remap to `color` or `palette` (up to 256 colours; 1–3 with `weights_mask`), optional 1-to-1 `source_palette`, monochrome `tint`, or `match_image` + `match_mask` colour transfer; `keep_shading: true` keeps relative luminance.
- **`lock` / `quantise`:** snap active pixels to `palette` or `colors` centroids (`dither`: `none`, `ordered`, `floyd_steinberg`), with optional `defringe: true`, `alpha_threshold`, `indexed: true` (`indexed.png`, max 255 colours) and `max_out_of_palette`.
- **`key`:** fill closed 4-connected line-art regions from `key` or `key_ink` + `key_paint` (never both), preserving ink lines and also writing `ids.png`, `holes.png` and `paint.json`.

Inspect `recoloured.png` and `palette.json`: `outside_changed` is `0`; `alpha_changed` is `0` except with `alpha_threshold` or `mode: "key"`; `leftover_share` measures source-visible filled-hole target pixels whose max RGB delta is at most `2` (`null` if no target pixels), with `largest_leftover_patch` box `[left, top, right, bottom]`.

## Review

Inspect mask boundaries, anti-aliased edges, shading gradients and palette adherence at target resolution.

Run `./art describe recolour --full` for fields, defaults, outputs and requirements.
