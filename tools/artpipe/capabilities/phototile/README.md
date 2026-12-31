# phototile

Rectify a measured surface and make a repeating texture.

Read when: rectifying an opaque standard red-green-blue (sRGB) photograph of a measured flat surface into a repeating texture.

## Single-shot and crossed-polarized capture

Measure four convex source pixel `corners` clockwise (top left, top right, bottom right, bottom left), `metres` (`[width, height]`) and `ppm` (pixels per metre; `metres * ppm` must be at least 3x3 pixels). Bind your photo path with `--inputs`:

```sh
./art plan '{"goal":"phototile","input":"$photo","corners":[[8,6],[118,10],[124,88],[3,90]],"metres":[0.24,0.16],"ppm":500,"glare":245,"seed":17}' --inputs '{"photo":"input/surface.png"}' --save surface-tile
```

Supply `crossed` (plus `crossed_corners` if the camera moved) to replace glare pixels instead of flagging them in `glare.png`; omit `glare` to flag only clipped whites and take the whole crop from `crossed`. Set `even_light: false` when a surface intentionally shifts colour from side to side.

## Multi-light photometric capture

Provide at least three nonzero light directions in `lights` (`+X` right, `+Y` up, `+Z` toward camera; cannot combine with `crossed` or `glare`), with the first opaque equal-power shot in `input` and the rest in `views` (plus optional `parallel` shots for `specular.png` and zero-based `holdout` with ≥4 views for `relit.png` and `residual.png`). The same `corners` rectify every shot; `normal.png` (+Y up) and response maps align with `crop.png`, only `albedo.png` gets repeat correction, and `glare.png` marks unknown samples. Shadows, motion and interreflection bias the solve.

## Review

Inspect seams, highlighted pixels and low-frequency shading across repeats.

Run `./art describe phototile --full` for fields, defaults, outputs and requirements.

## Known issues

- Regular patterns such as bricks and boards do not line up when made to repeat.
- Clipped bright areas stay unknown and must be masked out.
