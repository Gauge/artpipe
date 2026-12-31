---
audience: caller
covers: [tools/artpipe/capabilities/charfit/, tools/artpipe/capabilities/charlook/, tools/artpipe/capabilities/charpaint/, tools/artpipe/capabilities/garmentextract/, tools/artpipe/capabilities/meshparts/, tools/artpipe/capabilities/motionlayer/, tools/artpipe/capabilities/portraitset/, tools/artpipe/multiview.py, tools/artpipe/design_views.py, tools/artpipe/dress_weights.py]
verified: 3134dfa20
---
# Character chain
Read when: building a 3D character over several steps

Build a character from a design, edit its parts, fit garments, author surfaces and expressions, add motion, then export. Set `./art config --set three_d=false` to hide 3D steps. `character`, `portrait` and `mesh` render through ComfyUI on the GPU. The steps from `rig` onward run on CPU. Chain steps with `@id` as described in [CHAINING.md](CHAINING.md).

For an original character, start with the written design and use the first generated picture as the mesh input. `./art route chain_3d_character` shows that route. Use the reference intake below when supplied images establish the character's identity.

Stage 0 comes first: reference images, the roles taken from each and the owner-approved intake board are in [REFERENCES.md](REFERENCES.md) (`./art brief`). <!-- policy -->

A multi-step plan names each step with `kind`. The `goal` key expands a single brief and does not work inside `steps`.

## Order

| # | Step | Adds | Primary output |
| --- | --- | --- | --- |
| 1 | `character`, `portrait` or `mesh` | The design or the base mesh | `pass-01.png`, `pass-01.glb` |
| 2 | `rig` | A skeleton and skin weights | `rigged.glb` |
| 3 | `meshparts` | Named surfaces, part edits and region masks | `parts.glb`, `parts.json` |
| 4 | `charfit` | A garment bound to the rig | `fitted.glb`, `fit.json` |
| 5 | `charlook` | Material, atlas and expression edits | `look.glb` |
| 6 | `motionlayer` | Joint, expression and spring clips | `animated.glb` |
| 7 | `faceanim`, `lipsync` | Face and mouth keys on a WAV timeline | `face.glb`, `mouth.json` |
| 8 | `glbpack` | Packed GLB, VRM and other exchange formats | `packed.glb` |

`meshparts`, `charlook` and `motionlayer` need at least one work instruction beyond `input`, so a bare `input` does not plan. `meshparts` requires a nonempty `parts` mapping. `charlook` requires `materials`, `atlases`, `expressions`, `vrm` or `preview`. `motionlayer` requires `layers`, `retime`, `attachments` or `vrma`. `glbpack` plans with `input` alone.

Add new `meshparts` surfaces before `rig` binds the mesh, or bind a new garment with `charfit`. On a rigged GLB, `meshparts` edits, recolours or replaces existing named parts. A new part name fails at run time with “No part Badge. Add new surfaces before binding or use charfit”.

## Shortest working plan per step

Each snippet plans and runs. `input/rigged.glb` stands for an unanimated rig from `rig` and `input/vest.glb` for an unskinned garment in the same rest frame. `input/fitted.glb` stands for a `charfit` result with a `Vest` node and material and a `hand.l` and `foot.l` joint. `input/look.glb` stands for a GLB with a `Blink` morph target. Substitute your own paths and the part, material, joint and morph names from your file.

```sh
./art plan '{"goal":"charfit","input":"input/rigged.glb","garment":"input/vest.glb","body":"Body","allow_open":true,"clearance":0.006}'
./art plan '{"goal":"meshparts","input":"input/fitted.glb","parts":{"Vest":{"color":"#6E4987"}}}'
./art plan '{"goal":"charlook","input":"input/fitted.glb","materials":{"Vest":{"shade":"#4A2F5C"}}}'
./art plan '{"goal":"charlook","input":"input/look.glb","expressions":{"blink":{"morphs":{"Blink":1.0}}}}'
./art plan '{"goal":"motionlayer","input":"input/fitted.glb","layers":[{"name":"Wave","rotations":{"hand.l":[[0,0,0,0],[1,0,0,30],[2,0,0,0]]},"contacts":[{"joint":"foot.l","start":0,"end":60}]}]}'
./art plan '{"goal":"glbpack","input":"input/fitted.glb","exchange":["vrm"],"vrm":{"name":"Example","authors":["Creator"],"licenseUrl":"https://vrm.dev/licenses/1.0/"}}'
```

Run `./art describe KIND --full` for the nested shapes. `charlook.materials` keys are unique material names, and `charlook.expressions` entries take `morphs` or `tiles`. `motionlayer.layers` entries need `name`, then any of `rotations`, `translations`, `weights`, `contacts`, `root`, `driver`, `springs` and `settle`. Rotation keys are `[seconds,x,y,z]` in local degrees from rest. Joint names must match nodes in the file. Artpipe rigs use names such as `hand.l`, and a missing name fails at run time with “Missing or ambiguous joint”. `contacts` use inclusive frames at the layer `fps`, which defaults to 30.

## Depth parts for toon faces

`charlook` material options add independent depth data on any GLB/VRM with named materials (faces toward +Z, as in VRM 1.0): `normal_proxy`, `nose_shadow` and `cheek_shadow` store custom normals; `threshold_map` writes a light threshold map (needs a project shader); `shade_shift` sets the MToon shading shift; `hair_shadow` bakes a hair shade mask. `hull_width` adds an inverted-hull outline (`hull_creases: true` default skips mouth bags, nostrils and ear folds; set `false` to keep them). `palette` derives shade, rim, outline, matcap and ramp from an `images` index (ramp needs a project shader; other options work in any MToon renderer).

```sh
./art plan '{"goal":"charlook","input":"input/look.glb","materials":{"Face":{"normal_proxy":1,"nose_shadow":0.5,"threshold_map":"bake","hull_width":0.002,"hair_shadow":{"casters":["Hair"],"drop":0.01}}}}'
```

Keep the crease hull triangles and drive shade from a design view:

```sh
./art plan '{"goal":"charlook","input":"input/look.glb","images":["input/design.png"],"materials":{"Face":{"hull_width":0.002,"hull_creases":false,"palette":0,"palette_box":[0.2,0.2,0.8,0.8]}}}'
```

## Turnarounds, callouts and consistency

`character`, `image` and `pose` take `views` for a multi-view turnaround, and `multiview` builds the
same set from a reference image. A view is an object, and only these keys are accepted: `name`, `yaw`,
`pitch`, `prompt`, `pose`, `keypoints`, `figure_scale`, `size`, `normalize` and `seed`. An unknown
key fails the plan.

```sh
./art plan '{"goal":"character","prompt":"a courier","engine":"klein","steps":12,"sampler":"euler","scheduler":"normal","size":[832,1216],"views":[{"name":"front","yaw":0},{"name":"side","yaw":90}]}'
./art plan '{"goal":"character","prompt":"a courier","engine":"klein","steps":12,"sampler":"euler","scheduler":"normal","size":[832,1216],"views":[{"name":"front","yaw":0,"pitch":10,"pose":"wave","normalize":true}]}'
```

`pitch` is in −89..89 degrees. `keypoints` needs 18 normalized `[x,y,confidence]` triples, so a
short list is rejected. `pose` names a rig from `tools/artpipe/pose_lib.py`.

Yaw is a **counter-clockwise camera orbit** around +Y, so `yaw=45` and `yaw=90` show the subject's
anatomical left side facing viewer-left. This matches `multiview` and the eye and ear occlusion
normals. The record says so: `artpipe.views.v1` carries `camera.orbit="ccw"` and
`camera.yaw_90_side="left"`. Check handedness before you mirror a sheet.

`normalize` scales a view to a common silhouette height. Setting it to `false` on a view marks that
view as a callout, which is how a detail crop enters the sheet; the record derives `is_callout` from
it, and a callout key of its own is not accepted.

### Consistency

`consistency` accepts `true` or a threshold object, and reports height drift, palette coverage,
outfit swaps and appendage drift.

```sh
./art plan '{"goal":"character","prompt":"a courier","engine":"klein","steps":12,"sampler":"euler","scheduler":"normal","size":[832,1216],"views":[{"name":"front","yaw":0},{"name":"back","yaw":180}],"consistency":{"max_height_drift":0.08,"max_palette_drift":0.125,"max_appendage_drift":0.30}}'
```

The thresholds are `min_similarity` (0.62), `min_back_similarity` (0.52),
`min_callout_similarity` (0.28) and `min_face_similarity` (0.58), each in −1..1, plus
`max_height_drift` (0.08), `max_raw_height_drift` (off), `max_palette_drift` (0.125) and
`max_appendage_drift` (0.30). A `baked_backdrop` flag marks a view where a flat studio panel was
detected behind the figure, and `max_appendage_drift` flags stray neck or hair lobes in profile.

### Base reuse and recolor

`base` points at a previous run's `views.json` or `frames.json`, not at a bare image. Use it with
`views` to regenerate selected views, or with `recolor` to repaint parts. Supplying `base` together
with both, or neither, fails the plan.

```sh
./art plan '{"goal":"character","prompt":"a courier","base":"output/artpipe/RUN/views.json","engine":"klein","steps":12,"sampler":"euler","scheduler":"normal","size":[832,1216],"views":[{"name":"front","yaw":0}]}'
./art plan '{"goal":"character","prompt":"a courier","base":"output/artpipe/RUN/views.json","recolor":[{"name":"coat","source_color":"#c89664","color":"#3680bc"}]}'
```

A `recolor` entry needs `source_color` or a `mask` to find the part, then `color` or `palette`.
`preserve_luminance` keeps the source shading. `multiview` follows the same rule, and its `base`
must pair with `only` or `recolor`.

### Named expression sheets

`portraitset` takes named expressions and can assemble them into one sheet. It finds the
face and the eyes itself. `face` or `face_box`, and for a `blink` `eyes` or `eyes_box`, overrule that. Supplying both of either pair fails.

```sh
./art plan '{"goal":"portraitset","input":"input/portrait.png","expressions":[{"name":"smile","prompt":"a gentle smile"}],"sheet":true}'
./art plan '{"goal":"portraitset","input":"input/portrait.png","expressions":["smile","angry"],"consistency":true}'
```

`expressions` entries are prompt strings or `{name, prompt}` objects. `sheet` assembles the set into
`sheet.png`, and `consistency` adds DINOv3 face checks with `min_similarity` and
`max_outside_mae`. Incremental reuse keeps the prior expression and blink PNGs byte-identical.

## Weights for clothes

`python tools/artpipe/dress_weights.py FIGURE.blend OUT.blend --body Body --garments Trousers,Shirt,Boots,Coat` weights
separate garments from a weighted body, named from the inside out, with at most four bones per point. Name ankle-length ones in `--skirts` too.
`--chains Coat=8x4` adds bones that hang from the waist, only for an engine that swings them. Weights cannot make cloth
slide or fold: raised arms still stretch wide sleeves and capes, and a long stride a narrow robe. Those need corrective
shapes or a cloth bake. Hide body parts that lie under clothes.

## Chaining

```json
{"steps":[
  {"id":"fit","kind":"charfit","input":"input/rigged.glb","garment":"input/vest.glb","body":"Body","allow_open":true,"clearance":0.006},
  {"id":"parts","kind":"meshparts","input":"@fit","parts":{"Vest":{"color":"#6E4987"}}},
  {"id":"look","kind":"charlook","input":"@parts","materials":{"Vest":{"shade":"#4A2F5C"}}},
  {"id":"anim","kind":"motionlayer","input":"@look","layers":[{"name":"Wave","rotations":{"hand.l":[[0,0,0,0],[1,0,0,30],[2,0,0,0]]}}]},
  {"id":"out","kind":"glbpack","input":"@anim","exchange":["vrm"],"vrm":{"name":"Example","authors":["Creator"],"licenseUrl":"https://vrm.dev/licenses/1.0/"}}
]}
```

Keep the fitted, uncompressed GLB for delivery where face masks matter. The optional gltfpack copy drops custom region masks.

## Known limits

- `pose`, `multiview` and `portraitset`: poses often have faults in hands or shape, turning views are unreliable, and expression edits can distort the face or hair. Inspect every take.
- `charfit`: a wide or thick garment can cut through the body, especially at full expression weight. Check intersection counts in `fit.json`.
- `charlook`: projected textures stretch under the jaw and along the neck, and drawing panels can show light specks at glancing angles. MToon has no mask for highlights.
- `motionlayer`: springs move rigid panels and do not collide with the body or each other.
- `mocap`: small or stylised video gives jittery hands and sliding feet.
- `haircards`: gaps between cards show without a scalp mesh.

## More

- [charpaint](../../tools/artpipe/capabilities/charpaint/README.md): transfer colours and face details from four drawings onto a textured GLB on CPU
- [garmentextract](../../tools/artpipe/capabilities/garmentextract/README.md): cut named clothing from dressed and take-off shapes and line the pieces
- [One character in six steps](SIX-STEPS.md): folder-based character workflow from drawings to dressed 3D
- [Labelled sheets with `./art sheet`](SHEETS.md): laying pictures out side by side for review
