# vectorise

Convert raster artwork into silhouette, layered (N-colour) or lineart SVGs with target-scale previews and vector geometry facts.

Read when: converting flat artwork, logos, line art or pixel sprites into editable SVGs on CPU. Fine engraved lines and photographic textures can break into noisy shapes.

## Modes and usage

```sh
./art plan '{"goal":"vectorise","input":"input/logo.png","mode":"layered","colors":6,"layering":"stacked","curve_mode":"spline","preview_sizes":[32,64,128,256]}' --save logo-svg
./art doctor --job logo-svg
```

- **`layered` (default):** fits `colors` (1–256; auto 8–32 when omitted) or explicit `palette` in `oklab` (`space`), unmixes anti-aliased fringes (`defringe_aa: true`), drops speckles under `min_area`, and outputs `stacked` (gap-free) or `cutout` (disjoint) layers.
- **`silhouette`:** extracts monochrome closed shapes via `input_source` (`auto`, `alpha`, `luma`, `luma_inv`), `threshold` and `adaptive`. Without alpha, it selects only dark (`luma`) or bright (`luma_inv`) pixels — cut subjects out first. Optional `contours` runs Manifold polygon offsets/stroke bands and writes `contours.json`.
- **`lineart`:** extracts dark ink strokes from transparent or paper-backed line art (`paper`, `threshold`, `adaptive: true`), preserving thin lines and counters.

## Curves, outputs and gates

Choose `curve_mode` (`spline`, `polygon` or `pixel`), `smoothing`, `corner_threshold` and `subpixel`, plus optional `optical_sizes` (with `optical_inputs`) and `max_paths` / `max_nodes` gates.

Writes `out.svg` (native `viewBox`), `previews/` PNGs (rendered via pinned `resvg-py` 0.5.0), light/dark `preview.png` and `vector.json` (path/node/hole/colour counts, per-colour IoU, shared-edge gaps and `gradient_status`).

## Review

Inspect editable paths, corners, letter counters and shared boundaries in out.svg, and verify target-scale legibility on dark and light checkerboards in preview.png.

Run `./art describe vectorise --full` for fields, defaults, outputs and requirements.
