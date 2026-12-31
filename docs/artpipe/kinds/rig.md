---
audience: caller
covers: [tools/artpipe/rigging.py, tools/artpipe/rig_scene.py]
verified: 573d3c586
---
# rig: bind a model to joints
Read when: binding a static character or adding shapes to a rest skin

Supply a self-contained binary glTF file (`.glb`) without skins, animation or morph targets for binding. Check `./art describe rig --full` for fields. `rigged.glb` or its step reference feeds [retarget](retarget.md).

```sh
./art make rig '{"input":"input/body.glb","seed":17,"skinning":"heat","max_fallback_fraction":0.05}'
```

UniRig predicts joints and Blender binds the mesh. Heat binding can fall back on a voxel proxy for a partly covered mesh. Choose `skinning: "proxy"` to use a proxy for every vertex. `proxy_resolution` is measured along its longest axis. A higher resolution can help separate touching sleeves and skirts. Check `binding` and `bend` in `skeleton.json`. `max_fallback_fraction` can reject excessive distance fallback under heat or proxy binding. The bend check warns if more than 3% of a joint’s affected skin comes apart in a 30-degree bend. Review seams, feet and the front and side of a walk. A sleeve can tear even with no warning.

For separately moving shells, `skinning: "island"` binds each connected shell to one nearby bone. A welded body would follow one bone. For explicit attachments use `rigid_parts`, for example `{"Badge":"chest"}`. Split a panel that spans a moving joint first with [meshparts](../../../tools/artpipe/capabilities/meshparts/README.md). Separate pieces above both shoulders can lose arm weights to keep them still in an arms-down pose. Long hair or collars reaching the shoulders can retain arm weights. Check `binding.free_of_arms` and inspect the motion. If binding fails, read `skeleton.json` before trying another method.

## UniRig

Default prediction uses `device: "cuda"`. An unavailable or failed graphics worker stops the step. Select `device: "cpu"` explicitly for processor prediction. Use `./art setup rig`, or install the worker with `./art setup --tools --stage unirig` for the processor or `./art setup --tools --stage unirig-cuda` for a graphics processor (Linux x86-64, 6.6 GB on disk, about 6.7 GB of card memory). Install weights with `./art install rig`. Use doctor to check requirements.

For binding without prediction weights, use `skeleton: "humanoid"` for a T-pose facing Blender’s −Y, or provide ordered `template` landmarks instead of `skeleton`. Review any out-of-body joints.

## Registered shapes

```json
{"goal":"rig","input":"input/neutral.glb","skeleton":"existing","morph_targets":[{"name":"Close","input":"input/closed.glb","pairs":[[18,27]]}]}
```

Use `skeleton: "existing"` on a neutral with an existing rest skin and no clips or morphs. Supply `morph_targets` and omit binding options. This appends position deltas without changing existing indices, weights or materials. A static neutral can receive normal binding as well, and Blender can reorder or split vertices on export.

Target files must be static and registered to the neutral in the same rest frame. Use one binary buffer, dense float positions, triangle primitives, one node per mesh, matching transforms and matching mesh, primitive, vertex and index order. Matching indices cannot detect swapped landmarks. Each target starts at zero. Optional `pairs` use zero-based input indices concatenated by mesh and primitive. Check pair distances, displacement, reconstruction error and intersection counts in `skeleton.json`. Inspect mixed expressions, shading and extreme joint poses separately. For fitting a separate surface, see `./art describe charfit --full` for `transfer_morphs`.
