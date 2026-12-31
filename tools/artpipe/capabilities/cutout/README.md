# cutout

Separate visible parts of a source image into straight-alpha RGBA.

Read when: isolating visible subjects onto a transparent straight-alpha RGBA canvas. Start with the [cutout workflow](../../../../docs/artpipe/kinds/cutout.md); for completing hidden areas behind foreground elements, use the [layer workflow](../../../../docs/artpipe/LAYERS.md).

## Engines and planning

Primary output is `pass-01.png` (also copied to `cutout.png`), with `mask.png` for alpha and `cutout.json` for statistics.

```sh
./art plan '{"goal":"cutout","input":"input/subject.png","rim_walk":true,"seed":17}' --save subject-cut
./art doctor --job subject-cut
```

- **`feynobg` (default, Apache-2.0):** general matte on GPU or CPU. Try `birefnet`, `birefnet_matting` or `lucida` (MIT) if firm parts turn transparent, `pixelmatte` (Apache-2.0) for fine hair and fur, or `ben2` (MIT) for glass.
- **`flat` (CPU):** border flood-fill for even backdrops; inspect enclosed pockets before dropping them.
- **`named` (SAM License, conditional commercial use):** selected automatically when `things` is set (optional `without` with `in_front: true`, and `within`). Stops if a required item is missed; inspect `finder/preview.png`.
- **`backdrop` (Apache-2.0):** generates contrasting Klein drafts for `subject` (excluding `omit`) and transfers the aligned edge to source pixels (`backdrop_edge: "source"` or `"draft"`). Reuse saved drafts with `backdrop_drafts` and pick via `draft_pick`.
- **`alpha` (CPU):** refines existing transparency. Supply the original image as `opinion_source` for imported cutouts when comparing or removing colour spill.

## Review sheets and follow-up edits

Inspect `pockets-preview.png`, `backdrop-preview.png` or `rim-walk.png` (`rim_walk: true`, 3500 MiB VRAM via ViTMatte) against dark and light backgrounds before accepting. Feed `@RUN:asset` into a follow-up `engine: "alpha"` step using `places` to answer numbered regions (`keep`, `drop`, `other`), remove enclosed ground with wand `points` (optional `box`), or trace `area` / `line` with `width`.

Compare another cutout with `second_opinion`. Set `hard_alpha: true` for binary edges, `clean_haze: false` to keep faint smoke or shadows, `despill` (`"strands"` for hair/fur, `"rims"` on follow-up `alpha`, or `"cells"` with `hard_alpha: true`), and `lines: "ink"` for thin firm ink lines on even ground.

## Review

Inspect matte edges against light and dark backgrounds.

Run `./art describe cutout --full` for fields, defaults, outputs and requirements.
