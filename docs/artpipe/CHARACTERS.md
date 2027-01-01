---
audience: caller
covers: [tools/artpipe/capabilities/charfit/, tools/artpipe/capabilities/charlook/, tools/artpipe/capabilities/charpaint/, tools/artpipe/capabilities/garmentextract/, tools/artpipe/capabilities/meshparts/, tools/artpipe/capabilities/motionlayer/, tools/artpipe/capabilities/portraitset/, tools/artpipe/multiview.py, tools/artpipe/design_views.py, tools/artpipe/dress_weights.py]
verified: 430b0bc1e
---
# Character chain
Read when: building a 3D character across multiple steps.

`character`, `portrait` and `mesh` render through ComfyUI on the GPU; steps from `rig` onward run on the processor. Set `./art config --set three_d=false` to hide 3D steps. Chain outputs with `@id` ([CHAINING.md](CHAINING.md)).

For an original character, start from words and pass the first generated image to `mesh` (`./art route chain_3d_character`). When supplied images establish identity, start with Stage 0:

Stage 0 comes first: reference images, the roles taken from each and the owner-approved intake board are in [REFERENCES.md](REFERENCES.md) (`./art brief`). <!-- policy -->

Multi-step jobs name each step with `kind` (`goal` works only for single-brief expansion).

## Order and required work fields

| # | Step | Adds | Primary output |
|---|---|---|---|
| 1 | `character`, `portrait` or `mesh` | Design or base mesh | `pass-01.png`, `pass-01.glb` |
| 2 | `rig` | Skeleton and skin weights | `rigged.glb` |
| 3 | `meshparts` | Named surfaces, edits and region masks (`parts` required) | `parts.glb`, `parts.json` |
| 4 | `charfit` | Garment bound to rig | `fitted.glb`, `fit.json` |
| 5 | `charlook` | Materials, atlases, expressions, toon depth (`materials`, `atlases`, `expressions`, `vrm` or `preview` required) | `look.glb` |
| 6 | `motionlayer` | Joint, expression and spring clips (`layers`, `retime`, `attachments` or `vrma` required) | `animated.glb` |
| 7 | `faceanim`, `lipsync` | Face and mouth keys on WAV timeline | `face.glb`, `mouth.json` |
| 8 | `glbpack` | Packed GLB, VRM and exchange formats (`input` alone plans) | `packed.glb` |

Add new `meshparts` surfaces before `rig` binds the mesh, or bind a new garment with `charfit`; on a rigged GLB, `meshparts` edits only existing named parts.

## Chained example and per-step plans

Replace paths, part/material names (`Body`, `Vest`), joint names (`hand.l`, `foot.l`) and morph names (`Blink`) with your file's names. Run `./art describe KIND --full` for nested schemas. Rotation keys are `[seconds, x, y, z]` in local degrees; `contacts` use inclusive frames at layer `fps` (default 30).

```json
{"steps":[
  {"id":"fit","kind":"charfit","input":"input/rigged.glb","garment":"input/vest.glb","body":"Body","allow_open":true,"clearance":0.006},
  {"id":"parts","kind":"meshparts","input":"@fit","parts":{"Vest":{"color":"#6E4987"}}},
  {"id":"look","kind":"charlook","input":"@parts","materials":{"Vest":{"shade":"#4A2F5C"}}},
  {"id":"anim","kind":"motionlayer","input":"@look","layers":[{"name":"Wave","rotations":{"hand.l":[[0,0,0,0],[1,0,0,30],[2,0,0,0]]},"contacts":[{"joint":"foot.l","start":0,"end":60}]}]},
  {"id":"out","kind":"glbpack","input":"@anim","exchange":["vrm"],"vrm":{"name":"Example","authors":["Creator"],"licenseUrl":"https://vrm.dev/licenses/1.0/"}}
]}
```

Keep the fitted, uncompressed GLB when region masks matter (`gltfpack` drops custom region masks).

## Toon face depth parts (`charlook`)

On any GLB/VRM facing `+Z` (VRM 1.0), `charlook` adds per-material depth controls: `normal_proxy`, `nose_shadow`, `cheek_shadow`, `threshold_map` (project shader), `shade_shift` (MToon), `hair_shadow`, inverted-hull `hull_width` (`hull_creases: true` skips mouth/nostril/ear creases; `false` keeps them), and `palette` (image index + `palette_box` deriving shade, rim, outline, matcap and ramp).

```sh
./art plan '{"goal":"charlook","input":"input/look.glb","images":["input/design.png"],"materials":{"Face":{"normal_proxy":1,"nose_shadow":0.5,"threshold_map":"bake","hull_width":0.002,"palette":0,"palette_box":[0.2,0.2,0.8,0.8],"hair_shadow":{"casters":["Hair"],"drop":0.01}}}}'
```

## Turnarounds, consistency, base reuse and expressions

`character`, `image` and `pose` take `views` (and `multiview` takes a reference image). Allowed view keys only: `name`, `yaw`, `pitch` (`-89..89`), `prompt`, `pose` (`tools/artpipe/pose_lib.py`), `keypoints` (18 `[x, y, confidence]` triples), `figure_scale`, `size`, `normalize` (`false` marks a callout crop; no separate `callout` key), `seed`. Yaw is a **counter-clockwise orbit** around `+Y` (`yaw=90` shows anatomical left facing viewer-left; `artpipe.views.v1` records `camera.orbit="ccw"`).

```sh
./art plan '{"goal":"character","prompt":"a courier","engine":"klein","steps":12,"sampler":"euler","scheduler":"normal","size":[832,1216],"views":[{"name":"front","yaw":0},{"name":"back","yaw":180}],"consistency":{"max_height_drift":0.08,"max_palette_drift":0.125,"max_appendage_drift":0.30}}'
```

- **Consistency thresholds:** `min_similarity` (0.62), `min_back_similarity` (0.52), `min_callout_similarity` (0.28), `min_face_similarity` (0.58), `max_height_drift` (0.08), `max_raw_height_drift` (off), `max_palette_drift` (0.125), `max_appendage_drift` (0.30); `baked_backdrop` flags studio panels.
- **Base reuse and recolour:** pass a prior `views.json` or `frames.json` as `base` paired with **either** `views` (or `only` on `multiview`) **or** `recolor` (`source_color`/`mask`, `color`/`palette`, `preserve_luminance`), never both or neither:

```sh
./art plan '{"goal":"character","prompt":"a courier","base":"output/artpipe/RUN/views.json","recolor":[{"name":"coat","source_color":"#c89664","color":"#3680bc"}]}'
```

- **Expression sheets:** see [portraitset](../../tools/artpipe/capabilities/portraitset/README.md) (`expressions`, `sheet: true`, `consistency: true`, `blink`, `face`/`face_box`, `eyes`/`eyes_box`).

## Garment weights and limits

`python tools/artpipe/dress_weights.py FIGURE.blend OUT.blend --body Body --garments Trousers,Shirt,Boots,Coat` transfers up to 4 bone weights per vertex inside-out (`--skirts` for ankle-length garments; `--chains Coat=8x4` for physics-swinging waist chains). Hide body faces beneath clothes; wide sleeves, capes and narrow robes need corrective shapes or cloth bakes.

Limits: inspect `pose`, `multiview` and `portraitset` takes (hand/shape/face drift); check `fit.json` intersections in `charfit`; `charlook` stretches under jaw/neck and MToon lacks a specular mask; `motionlayer` springs only check collisions with supplied spheres; `mocap` jitters on small/stylised video; `haircards` shows gaps without a scalp mesh.

## More

- [charpaint](../../tools/artpipe/capabilities/charpaint/README.md), [garmentextract](../../tools/artpipe/capabilities/garmentextract/README.md), [basemesh](../../tools/artpipe/capabilities/basemesh/README.md), [charrig](../../tools/artpipe/capabilities/charrig/README.md), [objectfit](../../tools/artpipe/capabilities/objectfit/README.md), [dress_stack](../../tools/artpipe/capabilities/dress_stack/README.md), [dresslook](../../tools/artpipe/capabilities/dresslook/README.md)
- [One character in six steps](SIX-STEPS.md) | [Labelled sheets](SHEETS.md)
