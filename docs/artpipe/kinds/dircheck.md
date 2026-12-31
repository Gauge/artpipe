---
audience: caller
covers: [tools/artpipe/dircheck.py, tools/artpipe/refcheck.py]
verified: 4f35f1ff4
---
# dircheck: do the directions match
Read when: checking a 4, 8 or 16-direction sheet or a character reference set

`dircheck` is a QA step for 4/8/16-direction sheets from 3D bakes (`atlas.json` or `frames/`) or AI multi-view renders (manifest JSON, subdirectories, or grid PNGs). It writes `dircheck.json` and never edits or promotes assets. Reference-set `fix_passes` also write deterministic outputs under `refcheck/`.

`workflows/artpipe/dircheck.json` checks four drawn sides of a lantern.

```sh
./art run workflows/artpipe/dircheck.json
./art make dircheck '{"input":"path/to/atlas.json","normals":"path/to/normals","directions":8,"max_pivot_drift_px":4}'
./art make dircheck '{"input":"path/to/sheet.png","columns":4,"directions":8,"mirror_pairs":[],"identity_check":true}'
```

- **Do the views agree**: these rules hold for every solid shape and always count. Opposite views are equally wide (within 10%) and their centres mirror each other. Under a level camera no single view differs in height or ground line. No picture serves two directions, unless the thing looks alike after that turn. Four unnamed rows may be in any order; names such as `front`, `ne` or `90` let it find two swapped views. A single mirrored view can go unseen.
- **Shape drift**: height drift between directions, pivot drift (`anchor`: `bottom-center`, `centroid` or `bbox-center`) and the overlap of `mirror_pairs`. A long animal really is taller seen from the front, so these only fill `notes` until you set `max_height_drift_ratio` (try `0.08`), `max_pivot_drift_px` (`4`) or `min_mirror_iou` (`0.8`); `mirror_pairs: []` skips the last.
- **Color, normals & timing** — foreground Oklab mean drift is always reported. Only an explicit `max_palette_drift` limit can flag it. Optional normal maps are checked for unit length (`normal_unit_tol` defaults to `0.15`) and `nz > 0` (`max_bad_normal_ratio` defaults to `0.02`). Frame counts and timing must match across directions (`max_timing_drift_ms` defaults to `1.0`).
- **Optional identity check**: set `"identity_check": true` (`min_identity_similarity`: `0.6`) to score cross-view cosine similarity with the already-installed DINOv3 ViT-L/16 weights (`comfyui/models/clip_vision/dino_v3_vit_l.safetensors`, or `models/clip_vision/dino_v3_vit_l.safetensors` in the shared model store; DINOv3 License; read-only, 0 MB download). Set `"strict": true` to fail the run on hard failures.

## Character reference sets

When `input` is an element inventory(`artpipe.char3d.inventory/1`: views with `yaw`, elements with a mask per view, `layer`, `pair`), it measures framing, landmark and element rows, front/back mirror, visual hull, left/right pairs, CIEDE2000 palette drift, part counts and image faults (specks, halos, banding, blur, background, paste seams). Each failure names the view, element, value, limit, highlight mask and sheet cell. `fix_passes` (0–8) writes guarded deterministic fixes into `refcheck/pass-N/` (reframe, clear specks, recolour inside a mask, mirror the passing side of a pair). A fix is kept only if measuring again shows fewer failures and no new one. What is left gets repair masks and prompts. Other options: `checks`, `tolerances`, `accept` (`ELEMENT:CHECK:VIEW`), `removal` (`…{view}…{element}…` images), `masks` (`inventory`, `sam3` or `vlmsam`; `sam3` is the default when an inventory carries no mask files), `mask_threshold` and `mask_min_threshold`. Each pass writes sheet layouts (`breakdown*-layout.json`) for `./art sheet`. See [REFCHECK.md](../REFCHECK.md).

```sh
./art make dircheck '{"input":"path/to/inventory.json","fix_passes":3}'
```
