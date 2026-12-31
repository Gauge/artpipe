# trace

Trace raster icon silhouettes and lettering into editable SVG paths with VTracer and render target-scale previews.

Read when: tracing raster icons, silhouettes or lettering into editable SVG paths on CPU with VTracer (MIT OR Apache-2.0), or applying Manifold boolean contour offsets.

## Tracing modes

```sh
./art plan '{"goal":"trace","input":"input/icon.png","clustering":"color-cluster","mode":"spline","preview_sizes":[32,64,128,256]}' --save icon-svg
./art doctor --job icon-svg
```

- **Monochrome silhouettes:** `clustering: "bw"` with `input_mode: "alpha_mask"` (alpha) or `"luma_white"` (dark lettering), with optional `fill_color` (`#RRGGBB`, requires `clustering: "bw"` unless `contours` is set).
- **Multi-colour flat graphics:** `clustering: "color-cluster"` (default) or `"watershed"`, `hierarchical: "stacked"` or `"cutout"`, `mode: "spline"` / `"polygon"` / `"pixel"`, with `simplify`, `max_colors` and `max_paths` gate.
- **Outputs:** `vector.svg` (explicit `viewBox`), `trace.json`, `previews/` PNGs at `preview_sizes` and light/dark sheet `preview.png`. Use `optical_sizes` (with optional `optical_inputs`) for registered PNGs under `optical/` (see [optical sizes](../../../../docs/artpipe/kinds/icon.md)).

## Manifold contours

Set `contours` (`offset_px` or `offset_mm` + `dpi > 0`, optional `stroke_px` and `fill_rule`: `nonzero`/`evenodd`; requires optional Manifold library) with raster input or polygon JSON (`{"size":[w,h],"paths":[...]}`; top-left origin, opposite winding for holes under `nonzero`). VTracer options are ignored; positive offsets pad the canvas. Writes `contours.json` and reports contacts, changed area, ring counts and proof IoU in `trace.json`.

## Review

Inspect editable paths in vector.svg and check silhouette fidelity, curve corners and small-size legibility in preview.png.

Run `./art describe trace --full` for fields, defaults, outputs and requirements.

## Known issues

- Small lettering and tight counters can close at small preview sizes (such as 16 px); inspect previews/ at the smallest target size.
