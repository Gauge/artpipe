---
audience: caller
covers: [tools/artpipe/normalmap*.py]
verified: 573d3c586
---
# normalmap: relief from a picture
Read when: converting height or apparent depth to a tangent-space normal map

```sh
./art make normalmap '{"input":"input/height.png","strength":2.0,"convention":"opengl"}'
```

Supply an image at least 3 × 3 pixels. Grayscale supports linear height, including 16-bit input. Colour height uses Rec.709 luminance, so shadows or dark pigment can look like recesses. A cutout or plain background can supply an outline-based rounded form. Set `form: 0` on flat objects or feed a same-size `depth` image with bright pixels near the camera. In a job use `"depth":"@d"` after a depth step named `d`. Grayscale, edge-filling images and explicit `tileable: true` suppress the outline form.

Read `normal.png` as linear RGB channels, with flat pixels near (128, 128, 255). `convention: "opengl"` uses +Y up. Set `"directx"` for +Y down. See `normalmap.json` for settings and form and `./art describe normalmap --full` for fields. Look at `repeat-check.png` for tile seams when `preview` and `tileable` are on. Use `tile` first if the source edges do not match. For sprite alpha see [litsprite](litsprite.md).
