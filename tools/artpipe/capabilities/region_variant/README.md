# region_variant

Generate one region anew of a picture or layer from a text, N times, as registered swap parts with everything outside unchanged.

Read when: generating `count` (1–16) registered swap variants of one region while keeping every pixel outside the region byte-identical.

## Usage

Supply `input`, `prompt` (an instruction for `klein`/`qwenedit`, or a description for `klein_inpaint`/`sdxl`/`anime`/`zimage`), and one region selector: `mask`, `box` (`[x0, y0, x1, y1]`) or `part` (named via SAM 3, automatically grown by ~0.66% of the longer side unless `grow` is set). Optional `protect` keeps pixels unchanged, and `plate` provides a clean background for transparent layers or `cut: "object"`.

```sh
./art plan '{"goal":"region_variant","input":"input/room.png","mask":"input/door-mask.png","prompt":"Open the door","count":2,"seed":17}' --save door-variants
./art doctor --job door-variants
```

Each variant `k` uses `seed + k - 1` and writes full-canvas transparent `NN.part.png` and `NN.composite.png`. `variants.json` records `outside_changed`, `recomposite_max`, `changed_share`, `seam_band`, `registration` and `boundary` (`touch` and `spill`). Note: `anime` is non-commercial, non-production only.

## Review

Compare each NN.composite.png with the picture at full size: the region shows what was asked, the style matches and the edge does not show. With klein or qwenedit, boundary.spill above about 0.1 usually means the new thing was cut off: rerun with a larger grow. A light that shines past the region also raises it, and there a larger grow only makes a larger visible patch. A cut=object part has a hard edge: soften or matte it where that shows. A changed_share near 0 means the request was ignored. No check tells whether the picture shows what was asked.

Run `./art describe region_variant --full` for fields, defaults, outputs and requirements.

## Known issues

- Its bench covers registration, pasting and cutting only, with a stand-in renderer. Judged by eye, klein showed what was asked in 14 of 16 tries, klein_inpaint in 9 and sdxl in 8; qwenedit, anime and zimage are untested.
- A cut=object part has a hard edge.
- plate and recipe have only been tested with the stand-in renderer.
