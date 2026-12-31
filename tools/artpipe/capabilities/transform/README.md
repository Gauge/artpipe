# transform

Crop, pad, scale, rotate, flip, fit to a canvas, snap to a pixel grid or wrap a tile, with the matrix recorded (CPU, exact).

Read when: applying exact CPU geometric edits to an image (and optional `mask` -> `mask.png`) while tracking the full 3×3 coordinate transform, `points` and `boxes`.

## Usage

Supply `input` and a nonempty ordered `ops` list. Writes `transformed.png` and `transform.json` (total `matrix`, `inverse`, `lossless`, mapped `points`/`boxes` and wrap seam metrics).

```sh
./art make transform '{"input":"input/sprite.png","ops":[{"op":"crop","to":"content","margin":4},{"op":"fit","canvas":[256,256],"margin":8}]}'
```

## Operations

- **`crop` / `pad` / `fit`:** crop by `box` or `to: "content"` (alpha or `mask`, with `margin`/`context`/`square`/`clamp`); pad by sides or `to` + `align` with `fill` (`transparent`, hex, `edge`, `reflect`, `wrap`, `border_median`, `border_mode`); fit content (`alpha`, `mask`, `image` or box) onto `canvas` with `mode`, `ground`, `axis`/`at_x`, `clamp` and pixel-grid `cell`.
- **`scale` / `rotate` / `flip` / `affine`:** exact integer `nearest` scaling, exact quarter turns, axis flips (`x`/`y`), or general 2×3 `affine` matrix.
- **`grid`:** snap to a pixel grid (`cell: "detect"` or explicit size/step, `sampler`, `alpha_threshold`, `defringe`, integer `upscale`). Heavy blur (> ~0.15 cell) returns `detected: false` rather than inventing a grid; 16-bit inputs snap on 8-bit values.
- **`wrap` / `trim_alpha`:** `wrap` rolls (`mode: "shift"`) or makes edges periodic (`mode: "periodic"`, `when: "seam"` default or `"always"`). Check `transform.json` `seam_band.needs_repaint` for content mismatches that still require a seam repaint. `trim_alpha` clears faint alpha past `reach` px from `core`.

Resampling uses premultiplied alpha (`alpha: "straight"` opts out) and sRGB (`space: "linear"` for linear light). Output keeps mode and bit depth unless blending converts indexed palettes to RGBA.

## Review

Check transform.json notes, output size and lossless; inspect edges at target size when resampling.

Run `./art describe transform --full` for fields, defaults, outputs and requirements.
