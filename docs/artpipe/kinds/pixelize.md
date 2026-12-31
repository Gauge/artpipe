---
audience: caller
covers: [tools/artpipe/pixelize.py, tools/artpipe/pixel_lines.py, tools/artpipe/uneven_grid.py]
verified: eac92cad8
---
# pixelize: pixel art
Read when: putting a picture on a pixel grid with a fixed palette

Fields and defaults: `./art describe pixelize`.

Use `pixelize` directly on an existing image. The `pixel` goal generates only the draft so you can inspect it before `cutout` and `pixelize` (`workflows/artpipe/pixel.json` chains all three):

```sh
./art plan '{"goal":"pixel","prompt":"A brass lantern","engine":"klein","steps":12,"sampler":"euler","scheduler":"normal","size":[1024,1024],"seed":17}' --save lantern-draft
./art make pixelize '{"input":"input/sprite.png","size":32,"palette":["#1b1b2f","#e43f5a","#f4f4f4"],"upscale":4}'
```

Snaps RGBA artwork to a detected grid or explicit `size` (`N` longest side or `[w, h]`) using `mode` (default) or `median` sampling, quantizes opaque pixels in Oklab to a `#rrggbb` `palette` (list or `.hex`/`.txt`/`.gpl`/`.json`/`.png`) or `colors` via seeded k-means, binarizes alpha at `alpha_threshold` (`1..255`, default `128`), optionally defringes (`defringe: true`) and adds a 1 px 4-connected `outline` (on opaque images only over a plain backdrop, else warns and skips), writing `pixel.png`, `pixelize.json` and nearest-neighbor `preview.png` (`upscale > 1`).

## Choosing a grid method

| Need | Way |
|---|---|
| Words -> ~40–65 cells longest side | Goal `pixel` on `klein` asking for true low-resolution square pixels, hard edges, flat colours, no antialiasing, plain light-grey background; then `cutout` and `pixelize` **without `size`** to detect cells. |
| Exact size or existing image | `cutout`, then `pixelize` with explicit `size`. |
| Fine 8 px cells (128 on 1024 px) | SDXL + `pixel-art-xl` LoRA (weight `1`, check non-commercial licence terms; follows words less closely than `klein` and adds a cast shadow) then `pixelize` with `size: 128` on the uncropped picture. |
| Words -> 32×32 icon | [`pixelicon`](../../../tools/artpipe/capabilities/pixelicon/README.md) (`engine: nyx`, CPU, review output rights). |

Without `size`, `pixelize` detects an even grid or fits cell boundaries (`x_edges`, `y_edges` in `pixelize.json`, 8–48 px/cell, >= 6 cells per axis). If `grid.detected: false`, it fits the longest side to 64 pixels and keeps the source size when already smaller. Pass `size` explicitly when the fallback or detected grid is wrong, such as stripes or plaid mistaken for pixel art, oblong cells under 8 px, sparse sprites or `score < 0.65`.

## The outline

- **Existing dark outline** (`source_outline` in `pixelize.json` lists up to four detected colours): omit `outline` so cells snap cleanly to the line without adding a doubled border (which warns). Bright/white outlines are voted per cell (`source_outline: null`).
- **No outline:** set `outline` (adds one cell per side), or when generating art to shrink, request a bold black outline (lines thinner than ~1/3 cell are dropped; limbs under 3 cells wide keep interior colour — raise `size`).
- `sampler: median` skips the line rule (keeping `source_outline` and double-outline warnings). Inspect the cutout first: white eyes or glass on light backgrounds can leave holes `pixelize` cannot fill.

## Indexed cels

Add `"indexed": {"transparent": 0, "reserved": {"7": "#FF8040"}}` on `pixelize`, `layers` or `animmeta` (default transparent slot `0`, max 256 RGBA slots; exact reserved RGB matches keep their slot). Use `@step/cels/0000.png` or edit `cels/timeline.json` with the numbered PNGs so every cel shares one palette.

- `pixelize` fills free slots with its palette. On `pixelize` and `pixelanim` set `colors` and `alpha_threshold` at the top level. `layers` and `animmeta` keep exact visible colours unless both fields are set inside `indexed` for lossy conversion.
- `layers` preserves order, offsets, opacity and visibility on pack/unpack (only indexed cels bundle). `animmeta` unrotates trimmed frames and preserves offsets, durations and inclusive `frameTags`; `pixelanim` records view and mirror flag.
