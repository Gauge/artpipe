---
audience: caller
covers: [tools/artpipe/rigging.py, tools/artpipe/rig_scene.py]
verified: 4f35f1ff4
---
# rig: bones in a 3D model
Read when: binding a static character or prop to a skeleton

Fields and defaults: `./art describe rig`.

Use a static, self-contained GLB without a skin or clips from `mesh`, `meshprep` or another tool.

```sh
./art make rig '{"input":"input/body.glb","seed":17,"skinning":"heat","max_influences":4,"proxy_resolution":96,"max_fallback_fraction":0.05}'
```

Pass the returned `rigged.glb` or `@step` to [retarget](retarget.md). UniRig predicts joints. Blender binds each mesh with heat weights. A mesh that heat covers only in part, such as hollow trousers, takes all its weights from the nearest face of a watertight voxel copy.
Set `skinning` to `proxy` for all vertices. `proxy_resolution` counts voxels along the longest axis. Raise it to 128 when wide sleeves or skirts stick to what they touch. The inside of a wide sleeve can still tear a little without a warning when the arm swings back, so look at a walk from the front and the side. Heat and proxy binding report the fraction of vertices that needed distance weights. Set `max_fallback_fraction` to reject a result above your limit. The example chooses 5%. Selecting `distance` or `rigid` directly bypasses heat.
For offline binding without weights, set `skeleton` to `humanoid` for a T-pose facing −Y in Blender (a warning names template bones that lie outside the figure), or supply ordered `template` landmarks as in `./art describe rig`.
The step also bends every joint by 30 degrees. If more than 3% of the skin that a joint moves comes apart, it follows the wrong limb, and a warning names the joints and another `skinning` to try (`bend` in `skeleton.json`). Review method counts and fractions in `skeleton.json` under `binding`, then inspect `glbcheck.json`, bends, seams and foot contact at game size. For multipart meshes, `"skinning":"island"` binds each connected shell to the bone segment nearest its bounding-box centre. This keeps wide parts together and counts them under `rigid`. Seams sharing a two-sided edge are joined for this decision. Check adjacent shells such as badges and helmets. A single welded body would follow one bone.

Use `rigid_parts` such as `{"Badge":"chest","Brow.L":"head"}` to bind named pieces to one joint each. Split pieces that cross a moving joint first, with [meshparts](../../../tools/artpipe/capabilities/meshparts/README.md).

Hair locks, hats, glasses and brows that are separate shells above the shoulders take no weight from the arms, so they stay put when the arms go down. `skeleton.json` counts them under `binding.free_of_arms`. Pieces that reach down to the shoulder joints or close around the neck, such as long hair, hoods, collars and scarves, keep their weights, as does everything on a figure without two arms. `island`, `rigid` and `rigid_parts` are not changed.

Plates that span two joints bend with both. A binding that fails stops before `rigged.glb` is written and leaves `skeleton.json`.

## UniRig

The [UniRig](https://github.com/VAST-AI-Research/UniRig) worker uses the 1.44 GB skeleton checkpoint. `"device":"cuda"` is the default. Without a card, without the CUDA installation or after an error there, the step stops and says why; name `"device":"cpu"` to use the processor. A seed draws the same random numbers on both. The model takes 5 to 20 s and 6.7 GB of card memory (measured on a 16 GiB card), whatever the size of the mesh. An idle ComfyUI is asked to free its memory first. On the processor it takes about 3 minutes with 8 threads, and about half an hour when the machine is busy. More than 8 threads hardly help, because copying memory is the limit. Neural skin prediction with Pointcept remains separate.
Install the worker and checkpoint on Linux x86_64 with `./art setup rig`, or by stage: `./art setup --tools --stage unirig` for CPU, `./art setup --tools --stage unirig-cuda` for an NVIDIA card (3.9 GB download, 6.6 GB on disk), and `./art install rig` for the weights.

## Registered shapes

```json
{"goal":"rig","input":"input/neutral.glb","skeleton":"existing","morph_targets":[{"name":"Close","input":"input/closed.glb","pairs":[[18,27]]}]}
```

Supply an unanimated neutral without targets. Choose `existing` for an already bound neutral, omitting binding options. This appends position deltas without re-exporting the original indices, skin weights or materials. For a static neutral use the usual binding options instead. Blender may then split or reorder vertices for export. Bring every expression or corrective as a static mesh in the same rest frame. Each GLB needs one binary buffer, dense float positions, triangles, one node per mesh and matching transforms, mesh order, primitive order, vertex order and indices. The tool checks topology. It cannot recognize a swapped landmark if the indices still match.

Each target starts at zero. Optional `pairs` use zero-based input vertex indices concatenated in mesh and primitive order. Use opposing lip points to check closure. `skeleton.json` reports pair distances, largest displacement, maximum float reconstruction error over registered vertices and intersecting triangle pairs at neutral and full weight. Intersection counts exclude shared corners and may include intentional overlaps between parts. These are rest-shape measurements. Inspect combinations, shading and extreme joint poses separately. To carry body motion onto a different surface, use `"transfer_morphs":["Close"]` on `charfit` with the appropriate body node.
