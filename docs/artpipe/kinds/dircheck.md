---
audience: caller
covers: [tools/artpipe/dircheck.py, tools/artpipe/refcheck.py]
verified: ffb0f4dad
---
# dircheck: do the directions match
Read when: checking a 4, 8 or 16-direction sheet or a character reference set.

`dircheck` inspects 4/8/16-direction sheets (`atlas.json`, `frames/`, manifest JSON, subdirectories, or grid PNGs) and writes `dircheck.json` without editing source assets. For character reference inventories, `fix_passes` also writes deterministic passes under `refcheck/`.

```sh
./art run workflows/artpipe/dircheck.json
./art make dircheck '{"input":"path/to/atlas.json","normals":"path/to/normals","directions":8,"max_pivot_drift_px":4}'
./art make dircheck '{"input":"path/to/sheet.png","columns":4,"directions":8,"mirror_pairs":[],"identity_check":true}'
```

- **View agreement (always checked):** opposite views must match in width (within 10%) with mirrored centres; under a level camera no single view differs in height or ground line; distinct directions cannot reuse identical frames unless symmetric. Naming directions (`front`, `ne`, `90`) catches swapped views; a single mirrored view can go unseen.
- **Shape drift (notes until limits are set):** height drift, pivot drift (`anchor`: `bottom-center`, `centroid`, `bbox-center`) and `mirror_pairs` overlap only emit notes unless you set `max_height_drift_ratio` (for example `0.08`), `max_pivot_drift_px` (`4`), or `min_mirror_iou` (`0.8`). Pass `mirror_pairs: []` to skip mirroring checks.
- **Colour, normals and timing:** foreground Oklab drift is reported and only fails when `max_palette_drift` is set. Optional normal maps check unit length (`normal_unit_tol` default `0.15`) and `nz > 0` (`max_bad_normal_ratio` default `0.02`). Frame counts and timing must match across directions (`max_timing_drift_ms` default `1.0`).
- **Identity and strict mode:** `"identity_check": true` (`min_identity_similarity` default `0.6`) scores cross-view cosine similarity using installed DINOv3 ViT-L/16 weights (`dino_v3_vit_l.safetensors` under `models/clip_vision/`; DINOv3 License). Set `"strict": true` to fail the run on hard errors.

## Character reference sets

When `input` is an element inventory (`artpipe.char3d.inventory/1`: views with `yaw`, elements with per-view masks, `layer`, `pair`), `dircheck` checks framing, landmarks, front/back mirror, visual hull, left/right pairs, CIEDE2000 palette drift, part counts and image faults (specks, halos, banding, blur, background, paste seams). `fix_passes` (`0..8`) writes deterministic fixes into `refcheck/pass-N/` and keeps a fix only when failures drop with zero new ones; remaining issues emit repair masks, prompts and `breakdown*-layout.json` for `./art sheet`. Options include `checks`, `tolerances`, `accept` (`ELEMENT:CHECK:VIEW`), `removal` (`…{view}…{element}…` images), `masks` (`inventory`, `sam3`, `vlmsam`; defaults to `sam3` when mask files are absent), `mask_threshold` and `mask_min_threshold`. See [REFCHECK.md](../REFCHECK.md).

```sh
./art make dircheck '{"input":"path/to/inventory.json","fix_passes":3}'
```
