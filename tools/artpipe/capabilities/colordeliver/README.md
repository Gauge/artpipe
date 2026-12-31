# colordeliver

Bake OpenColorIO display frames and a matching look LUT.

Read when: baking OpenColorIO display frames, linear EXR masters, a `.cube` look LUT or print-ready TIFF proofs on CPU. Install tools first with `./art setup --tools colordeliver` (Linux x86-64 CPython 3.12).

## Usage

Supply `input` (image, EXR or sorted PNG folder) plus explicit `source`, linear `working`, `display` and `view` names (input ICC tags never override `source`). List non-colour data maps in `maps` for byte-identical copies.

```sh
./art plan '{"goal":"colordeliver","input":"input/frame.png","source":"sRGB Encoded Rec.709 (sRGB)","working":"ACEScg","display":"sRGB - Display","view":"Un-tone-mapped"}' --save deliver-ocio
./art doctor --job deliver-ocio
```

- Writes `frames/` (straight alpha), red-fast `look.cube`, `comparison.png` and `clipping.json` (8-bit RGB clamp counts).
- **Linear EXR masters:** set `master: "half"|"float"` to save premultiplied linear EXRs in `masters/` before exposure/display; reload via `@id/masters/000000.exr` with `source` set to `working` and `alpha: "premultiplied"` for RGBA.
- **Print export:** pass `print: {"trim_mm":[120,180],"dpi":300,"bleed_mm":3,"safe_mm":5,"intent":"relative","matte":"#ffffff"}` (plus optional RGB/CMYK `icc`) on a single image with an sRGB display transform to write `print.tif`, `proof.png` (estimated sRGB round-trip only), `guides.png` and `print.json`.

## Review

Check the display and view, transparency, clipping counts and LUT interpolation near black.

Run `./art describe colordeliver --full` for fields, defaults, outputs and requirements.
