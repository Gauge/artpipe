# inkpaint

Transfer flat colors from a painted key to closed regions under unchanged ink.

Read when: transferring flat colours from a painted key cel onto closed line-art regions on CPU while preserving ink pixels byte-identically.

## Usage

Supply `input` line art (transparent or on solid `paper` RGB) plus either `key_ink` + `key_paint` or `extract` (`{"ink_min":140,"paper_tolerance":12,"gap_px":2}` to separate ink, intermediate `tone.png` and gap bridges `corrections.png`), or both. Set `align` to `bounds` (ink rectangles, default) or `canvas`.

```sh
./art plan '{"goal":"inkpaint","input":"input/frame02.png","key_ink":"input/key-ink.png","key_paint":"input/key-paint.png"}' --save paint-cel
./art doctor --job paint-cel
```

Or run `./art run workflows/artpipe/inkpaint.json`. Four-connected border-touching regions stay open; matched closed regions receive their key's dominant colour while unmatched regions appear white in `holes.png` with `hole_reason` in `paint.json`. Writes `composite.png`, `ink.png`, 16-bit `ids.png`, `holes.png`, `paint.json`, `layers.ora` and `25d.json`.

## Review

Inspect split colors, new holes and ink at native size.

Run `./art describe inkpaint --full` for fields, defaults, outputs and requirements.

## Known issues

- New closed regions with no matching painted key remain unfilled and appear white in holes.png.
