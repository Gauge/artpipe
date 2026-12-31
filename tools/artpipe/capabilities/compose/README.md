# compose

Stack layers with masks, positions, z-order, groups, blend modes and protected pixels into composite.png, layers.ora and layout.json (CPU, exact).

Read when: stacking transparent images or unpacking/re-compositing `.ora` or `layout.json` stacks deterministically on CPU.

## Usage

Supply `layers` (or an existing `.ora` / `layout.json` in `input`). Layers sort stably back-to-front by `(z, index)` and blend in float64 W3C Compositing and Blending Level 1 arithmetic, writing `composite.png`, `layers.ora` (OpenRaster 0.0.3 with reversible masks) and `layout.json`.

```sh
./art make compose '{"layers":[{"image":"input/bg.png"},{"image":"input/fg.png","x":16,"y":24,"z":1,"blend":"multiply","opacity":0.85}]}'
```

## Key options

- **Groups & blend modes:** Consecutive layers sharing `group` / `groups` form isolated groups. Supported `blend` modes: `normal`, `multiply`, `screen`, `overlay`, `add`, `darken`, `lighten`, `color_dodge`, `color_burn`, `hard_light`, `soft_light`, `difference`, `exclusion`.
- **Colour & alpha:** `space` (`srgb` default, or `linear`), `alpha` / `output_alpha` (`straight` or `premultiplied`), `bits` (`auto`, `8`, `16`), `keep_base_alpha` and `keep_palette`.
- **Protection & pre-transforms:** Full-strength pixels in canvas or per-layer `protect` stay byte-identical to `base`/backdrop. Per-layer `ops` runs `transform` ops (such as scaling a 256×256 `shadowproxy/contact_shadow.png` to the footprint before placing at `x`, `y`; see `workflows/artpipe/flat-shadow.json`).
- **Extraction:** `resplit: true` writes per-layer visible contributions under `contributions/`; `unpack: true` on `.ora` extracts PNGs to `layers/` and `roundtrip.json`.

## Review

Check layer z-order, alpha edges, blend interactions, canvas clipping and protected regions at target resolution.

Run `./art describe compose --full` for fields, defaults, outputs and requirements.
