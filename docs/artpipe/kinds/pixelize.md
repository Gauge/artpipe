---
audience: caller
covers: [tools/artpipe/pixelize.py, tools/artpipe/pixel_lines.py, tools/artpipe/uneven_grid.py]
verified: 4f35f1ff4
---
# pixelize: pixel art
Read when: putting a picture on a pixel grid with a fixed palette

Fields and defaults: `./art describe pixelize`.

Use `pixelize` on its own for an existing image. Pixel art from words often needs background removal. The `pixel` goal generates only the draft, for you to look at before `cutout` and `pixelize`. The recipe `workflows/artpipe/pixel.json` runs all three.

```sh
./art plan '{"goal":"pixel","prompt":"A brass lantern","engine":"klein","steps":12,"sampler":"euler","scheduler":"normal","size":[1024,1024]}'
./art make pixelize '{"input":"path/to/sprite.png","size":32,"palette":["#1b1b2f","#e43f5a","#f4f4f4"],"upscale":4}'
```

- Snaps a cutout or raster RGBA sprite to a detected pixel grid or explicit `size` (`N` longest side, or `[w, h]`) using per-cell `mode` (default) or `median` sampling.
- Quantizes opaque pixels in Oklab space to a fixed `#rrggbb` `palette` list/file (`.hex`, `.txt`, `.gpl`, `.json`, `.png`) or automatic `colors` via seeded k-means (`seed`).
- Binarizes alpha at `alpha_threshold` (`1..255`, default `128`), defringes semi-transparent halos (`defringe: true`), adds an optional 1px 4-connected `outline` (on an opaque picture around the subject on its plain backdrop; without one it draws none and warns), and writes `pixel.png`, `pixelize.json`, plus nearest-neighbor `preview.png` when `upscale > 1`.

## Two ways to a small thing in pixels

| You have or want | Way |
|---|---|
| Only words, and about 40 to 65 cells on the longest side | **Draw it as pixel art, then read its cells.** Goal `pixel`, `engine: klein`, and in the prompt: "Pixel art game sprite of …, true low resolution 48x48 pixel sprite shown enlarged, big square pixels, hard edges, few flat colours, no antialiasing, plain flat light grey background". Then `cutout`, then `pixelize` **without `size`**. |
| An exact size, or a picture you already have | **Make it small.** `cutout`, then `pixelize` with `size`. |
| Fine 8 px cells (128 on a 1024 px picture) | SDXL with the LoRA `pixel-art-xl` (weight 1), then `pixelize` with `size: 128` on the uncropped picture, if it is installed and its licence allows your use: no commercial use is listed. It follows the words less closely than klein and adds a cast shadow. |
| Only words, and a 32×32 icon | [`pixelicon`](../../../tools/artpipe/capabilities/pixelicon/README.md) with `engine: nyx`, on the processor in seconds. It reads better than a painting shrunk to 32, but drops small extras such as a label. The rights in its output need your own review. |

Drawn pixel art keeps small things a shrunk painting loses: eyes, a label's frame, a mouth. The model chooses the cell count, not you:
cells can vary in count and size. Leave `size` out when you want to detect the drawn grid. Without `size`,
`pixelize` reads an even grid, else fits the boundaries to the drawn cells (`x_edges` and `y_edges` in `pixelize.json`), from 8 to 48 px a cell,
square ones in doubt, with at least six cells along each axis.
`grid.detected: false` in `pixelize.json` means that it found no cells and took 64 on the longest side. Then name the `size` yourself.
Whenever it read a grid, a note names the cell size: if it is wrong, or stripes, tiles or a plaid were taken for pixel art, name `size` in cells, which sets the grid and switches the reading off.
Name it yourself for oblong cells under 8 px and for very sparse sprites, which are often read wrong. A `score` under 0.55 means faint signs: compare the result with the source.

## The outline

- **The source has a drawn outline** (`source_outline` in `pixelize.json` names its colour, or up to four such as `#121c46, #412010` for things with lines of their own): leave `outline` out. Each cell the line runs
  through goes to the line or to what is beside it, so it closes in one colour and nothing mixes. With `outline` you get a second
  line around the first, and a warning.
- **The source has none** and should stand out from any ground: set `outline`. It adds a cell on every side.
- **You generate the source to shrink it:** ask for a "bold black drawn outline". A line thinner than about a third of a cell inside the thing is left out as a whole.
- Limbs and handles under three cells wide keep their own colour where they can, so their outline may stay open. Take a larger `size`.
- Only an outline darker than the thing counts as drawn. A white or bright one is voted cell by cell, and `source_outline` stays null.
- `sampler: median` leaves the line rule out. `source_outline` and the warning about a second line stay.

Look at the cutout first: white eyes or glass on a light ground can come out as holes, and `pixelize` cannot fill them.

## Indexed cels

Add `"indexed":{"transparent":0,"reserved":{"7":"#FF8040"}}` to pixelize, layers or animmeta.
The default transparent slot is 0. Other slots are available unless reserved. Exact reserved RGB matches use the assigned slot.
Use `@step/cels/0000.png` or edit `cels/timeline.json` alongside the numbered PNGs. Every cel reopens against the same palette.
The index table contains RGBA bytes. Fully transparent pixels share one index. More than 256 slots fails the step.
Pixelize keeps the requested or fitted palette in free slots. Use its ordinary color and alpha options.
Layers and animmeta keep exact visible colors unless both `colors` and `alpha_threshold` are set inside indexed for lossy conversion.
Layers preserves order, offsets, opacity and visibility on pack or unpack. Only indexed cels are bundled from this editing step.
Animmeta unrotates trimmed frames and retains their offsets, durations and inclusive frameTags. Pixelanim records the view and mirror flag.
