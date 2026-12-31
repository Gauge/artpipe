# line_split

Split a picture or layer into a transparent line-art layer and a line-free colour layer that stack back to the input.

Read when: separating dark or light ink strokes (`lines.png`) from a filled line-free colour layer (`color.png`) that stacks back to the input.

## Separate lines and colour

Pass `input` (RGB or RGBA; transparency is preserved). Runs on the processor with no weights.

```sh
./art plan '{"steps":[{"id":"lines","kind":"line_split","input":"input/drawing.png","lines":"dark","solids":"color"}]}' --save split-lines
```

- Normal stacking of `lines.png` over `color.png` reproduces the input exactly at 8 bits.
- `lines.json` reports `has_line_art`, reasons, `stroke_width`, `coverage`, ink colours and recomposite error. When `has_line_art` is `false`, `lines.png` is empty and `color.png` equals the input; set `force: true` to split anyway.
- **Options:** set `lines: "light"` for chalk or blueprint strokes; pass a same-size white-on-lines `support` mask to skip automatic line search while still solving colours and coverage; use `max_width` (`1..200`) to cap stroke width, `solids: "line"` to put large ink-coloured areas (such as solid black hair) on the line layer instead of `color`, and `fill` (`auto`, `nearest`, `pushpull`, `telea`, `ns`) for colour fill under strokes.
- **Chaining:** send `lines.png` to `vectorise` (`mode: "lineart"`), `color.png` to `recolour` or [light_split](../light_split/README.md), and restack with `compose`.

## Review

Compare the three panels of preview.png: strokes complete and in their own colour, no dark rims left in the colour layer.

Run `./art describe line_split --full` for fields, defaults, outputs and requirements.

## Known issues

- Works best on flat and line art; inspect the split on photographs.
- Photo texture under or beside drawn lines is taken as line art.
- One-pixel outlines against a dark fill can come out dashed.
- has_line_art can miss line art whose ink colour changes per region, and can accept flat art with many thin dark parts, such as spokes and laces.
- Pixel art whose cells are not on an exact whole-number grid is split as an ordinary picture, so the filled colour layer loses the cell edges.
