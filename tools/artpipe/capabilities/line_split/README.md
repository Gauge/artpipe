# line_split

Split a picture or layer into a transparent line-art layer and a line-free colour layer that stack back to the input.

lines.png holds each stroke in its own colour with soft edges. color.png is the picture without strokes, with the pixels under them filled from both sides. Normal stacking of lines.png over color.png gives the input back exactly at 8 bits. lines.json reports has_line_art with reasons, stroke_width, coverage, the ink colours and the recomposite error. When has_line_art is false, lines.png is empty and color.png equals the input; force=true splits anyway. Thin dark shading in photographs and paintings can look like strokes. Feed lines.png to vectorise (mode lineart), color.png to recolour or a light split, and stack them again with compose.

## Example brief

```json
{"goal": "line_split", "input": "$picture"}
```

Bind each `$name` slot with `./art plan BRIEF --inputs '{"name":"relative/path"}'`, using the slot name without `$` and a path relative to the checkout.

## Options

See `./art describe line_split --full` for the full contract.

| Field | Accepts | Default or requirement | Notes |
| --- | --- | --- | --- |
| `input` | `image` | Required | Picture or layer (RGB or RGBA; transparency is kept). |
| `support` | `image` | Optional | Your own line mask, same size, white on lines. Replaces the line search; colours and coverage are still solved. |
| `lines` | `str` · `"dark"`, `"light"` | `"dark"` | Strokes darker than their surroundings, or lighter (chalk, blueprint). |
| `max_width` | `int` · 1 to 200 | `null` | Widest stroke in pixels. Measured from the picture when omitted. |
| `solids` | `str` · `"color"`, `"line"` | `"color"` | Where large ink-coloured areas go, such as solid black hair. |
| `fill` | `str` · `"auto"`, `"nearest"`, `"pushpull"`, `"telea"`, `"ns"` | `"auto"` | How pixels under the lines are filled. auto takes the nearest line-free colour on each side. |
| `force` | `bool` | `false` | Split even when has_line_art is false. |

## Outputs

Primary file `lines.png` via `python`.

| File | Type | Bundle eligible |
| --- | --- | --- |
| `lines.png` | `image` | Yes |
| `color.png` | `image` | Yes |
| `lines.json` | `json` | Yes |
| `preview.png` | `image` | Yes |

## Requirements

| Requirement | Value |
| --- | --- |
| Packages | `PIL`, `numpy`, `scipy`, `cv2` |

## Resource estimates

| VRAM (MiB) | RAM (MiB) | Disk (MiB) | Seconds |
| --- | --- | --- | --- |
| 0 | 2048 | 32 | 5 |

Measured on the following device classes.

| Vendor | Type | VRAM (GiB) | Architecture | Shared memory |
| --- | --- | --- | --- | --- |
| amd | cpu | Unknown | x86_64 | Yes |

## Review

Compare the three panels of preview.png: strokes complete and in their own colour, no dark rims left in the colour layer.

Use `./art describe line_split --full` for integrity overrides.

## Known issues

- Works best on flat and line art; inspect the split on photographs.
- Photo texture under or beside drawn lines is taken as line art.
- One-pixel outlines against a dark fill can come out dashed.
- has_line_art can miss line art whose ink colour changes per region, and can accept flat art with many thin dark parts, such as spokes and laces.
- Pixel art whose cells are not on an exact whole-number grid is split as an ordinary picture, so the filled colour layer loses the cell edges.
