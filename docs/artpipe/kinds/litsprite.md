---
audience: caller
covers: [tools/artpipe/litsprite*.py]
verified: ffb0f4dad
---
# litsprite: light maps for a sprite
Read when: generating normal, height and shading maps for a flat sprite.

Estimated slopes can differ from the intended surface. Look at each one before you use it. Run `./art describe litsprite` for all options.

Plan `{"goal":"litsprite","input":"input/prop.png"}` on a transparent RGBA sprite, a naturally sorted PNG directory (`@walk/frames`), or a `vid2sheet` `frames.json` (aligned canvases, at least 3×3). Set `preview: true` to inspect a Blender left/right lit quad. Without `method`, `litsprite` uses `depth` (on the processor by default); setting `bevel` selects `method: "bevel"`.

```sh
./art run workflows/artpipe/litsprite.json
./art make litsprite '{"input":"input/item.png","method":"bevel","bevel":6,"strength":5,"quantize":2}'
./art make litsprite '{"input":"input/walk","method":"luminance","blur":1,"strength":12,"stability":0.75}'
```

- **`bevel`:** rounds the silhouette inward by `bevel` pixels (`null`: whole body) without any model, ignoring painted outlines. `strength` sets roundness independent of sprite size (`4` = half ball, `1` = faint). Opaque rectangles without transparency round as a box (cut out first with [cutout](cutout.md)); warns when left/right light looks nearly identical.
- **`luminance`:** treats bright pixels as high (`strength` default `4`, `blur` Gaussian sigma in pixels).
- **`depth`:** defaults to Depth Anything V2 Small (`engine: "da2_small"`, processor). `engine: "da3"` (DA3 Base; also selected when `model`, `resolution`, or `multiview` is set) and `engine: "da3_mono"` require ComfyUI and a graphics card. `multiview: true` accepts 2–24 views (`32..2048` px per side; more views/resolution need more GPU memory). Default `strength` is `0.4 * width`; when both `strength` and `blur` are omitted, `blur` defaults to `width / 320` (set `blur: 0` to keep automatic strength without smoothing).
- **`photometric`:** requires at least three nonzero, linearly independent `lights` vectors (one per PNG, equal-power diffuse renders, identical alpha) supplied as a PNG directory or ordered list of paths. Recovers albedo and normals; inspect `fit.json`, `residual.png` and `poor.png` (`tolerance` default `0.05`, optional `max_poor_fraction`).
- **Temporal and output options:** `stability` in `[0, 1)` blends heights via backward DIS optical flow (start near `0.6`, inspect trails/seams). `quantize` (`1..127`, `0` off) snaps normal components before normalization. `litsprite.json` lists same-size straight-alpha PNGs (`@lit/normal.png`, or `@lit/normal` for `atlas`); load only albedo as sRGB. `convention` is `opengl` (+Y up) or `directx` (+Y down). Single-view albedo keeps painted lighting.
- **Extra maps:** `ao_radius`/`ao_strength` estimate valleys; `roughness_luma` smooths bright areas; `emissive_threshold` isolates highlights (`1` disables); for back lighting, add `rim.png` (`rim_width` 6–12 at 1024 px) times the lamp's colour on the side where the normal turns to the lamp.
