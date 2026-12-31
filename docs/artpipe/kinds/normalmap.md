---
audience: caller
covers: [tools/artpipe/normalmap*.py]
verified: 4f35f1ff4
---
# normalmap: relief from a picture
Read when: making a normal map

CPU `normalmap` step converting a height image or a picture of one subject to a tangent-space normal map.

## Usage

```sh
./art plan workflows/artpipe/normalmap.json
./art make normalmap '{"input":"input/height.png","strength":2.0,"convention":"opengl"}'
```

Supply `input` with at least 3 × 3 pixels. Grayscale PNGs, including 16-bit images, supply linear height. RGB uses Rec.709 luminance. Painted shadows and dark pigments can create false slopes.

A colour picture with alpha, or of a subject on a plain ground, also gets a rounded body from its outline, so light moves across the whole subject. Add `depth` from the `depth` step for its real relief:

```sh
./art run '{"steps":[{"id":"d","kind":"depth","input":"input/prop.png"},{"id":"n","kind":"normalmap","input":"input/prop.png","depth":"@d"}]}'
```

The depth is smoothed so that its 8-bit steps leave no terraces. The outline alone makes everything a cushion. Boxes, walls and other flat subjects need `depth` or `form: 0`. Grayscale images, pictures filled to the edge and an explicit `tileable: true` get no body.

| Option | Default | Effect |
|---|---|---|
| `strength` | `2.0` | Finite, nonnegative slope multiplier |
| `form` | `1.0` | Roundness of the body, 0–4. Zero uses brightness only |
| `depth` | none | Depth image of the same size as `input`, bright is near |
| `convention` | `opengl` | +Y up. Use `directx` for +Y down |
| `kernel` | `scharr` | 3 × 3 gradients, also supports `sobel` |
| `invert` | `false` | Invert the height field |
| `tileable` | `true` | Wrap gradients across edges |
| `preview` | `true` | Write a 2 × 2 `repeat-check.png` when `tileable` is also true |
| `quantize` | `0` | Zero disables snapping. Integers 1–127 set signed component steps per unit before renormalization |

Read `normal.png` as linear RGB8 data. Flat pixels encode as `(128, 128, 255)`. `normalmap.json` records settings, dimensions and where the body came from (`form`). Use `tile` first for mismatched edges. For sprite alpha and masks see [litsprite](litsprite.md).
