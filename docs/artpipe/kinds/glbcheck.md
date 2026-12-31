---
audience: caller
covers: [tools/artpipe/glbcheck*.py]
verified: 4f35f1ff4
---
# glbcheck: is this GLB sound
Read when: reading or limiting a GLB report

Read-only, offline GLB 2.0 preflight and budget check (`tools/artpipe/glbcheck.py`) that validates self-containment, container/accessor integrity, triangle budgets, bounds, draw calls, and `dirsprite` action readiness. Comparisons with USD, USDZ, Alembic, FBX and STL require Blender. VRM comparisons run in Python.

## Usage

`workflows/artpipe/glbcheck.json` uses a `$mesh` placeholder; substitute a local `.glb` path (or `@step` reference in a multi-step job), or run a single step directly:

```sh
./art make glbcheck '{"input":"input/prop.glb","max_triangles":16000,"require_animation":false}'
```

Python API: `inspect_glb(path, max_triangles=None, require_animation=False)` returns a report dict or raises actionable `ValueError`. Step fields: `input` (required `.glb` path or `@step`), optional positive integer `max_triangles` (checked against `max(mesh_triangles, instanced_triangles)`), and optional bool `require_animation` (default `false`).

The step also looks for what makes a readable file look wrong in a game. Each finding names the part and the remedy, and comes back in the result's `warnings`:

- It fails on NaN in any vertex, skin or animation value, a picture that does not decode to its end or carries the wrong type, texture, UV and joint numbers that do not exist, skin weights that do not add up to 1, and a scene that shows no mesh.
- It warns about normals against the faces or of length 0, all UVs on one point, invisible materials, a scale of 0, a size outside 1 mm to 1 km, wrong bounds, a skin that is not attached or distorts the mesh at rest, a clip that does not move, and a joint that jumps away for one key.
- The code `MESH_OPEN` means the surface ends somewhere, as cloth, leaves and undersides do. `MESH_TORN` means many small holes.
- It cannot know the intended size or pose. A model 100 times too large within these limits, one lying on its back, or swapped joint names pass. Read `bounds` and look at the model.

Outputs `dest/glbcheck.json` (including diagnostic reports on failure) and fails with `ValueError` on invalid GLB 2.0 headers/chunks/JSON/accessors, external buffer or image URIs, out-of-range indices, non-finite positions, node cycles, zero triangles, budget overflow, or `require_animation=true` without a usable positive-duration animation track.

`require_skin=true` checks active skinned meshes for a connected joint tree per skin, paired dense JOINTS_0 and WEIGHTS_0 sets, joint indices and normalized weight sums within 0.0001. The `skin` report records vertex count, peak influences and maximum sum error. Combine it with `require_animation=true` to require animation on skin joints. Decompress meshes and expand sparse skin attributes first.

## Exchange and physical dimensions

- `{"goal":"glbpack","input":"$mesh","exchange":["usd","usdz","abc","fbx","stl"],"stl_scale":0.05}` adds files from the original GLB alongside `packed.glb`. Keep the `usd/` folder and textures together. Decompress sources first.
- `{"goal":"glbcheck","input":"$mesh","compare":"input/model.stl","stl_scale":0.05}` repeats the comparison. Use any of the six formats, e.g. `@pack/usd/model.usd`. Omit `stl_scale` outside STL.
- Inspect `exchange.json` or `glbcheck.json → exchange`. Bounds deltas use right-handed +Y-up metres, after any requested scale. File axes are expected conventions. Signed per-axis ranges cannot identify every flip. Compare clip durations, missing or renamed items, shaders and image counts. Missing glTF extension names can also mean conversion to native features.
- Blender samples the first clip at 24 fps. Motion bounds compare the start, middle and end. A timeline may reopen as several actions. Alembic bakes deformation and loses shaders. USD/USDZ and FBX can change skinning and materials. Playback and texture fidelity need visual review.
- `{"goal":"vat","meshes":["$first","$second"],"fps":12,"exchange":["abc","usd","usdz"]}` also bakes geometry-only caches. The report checks indexed positions at every timestamp. The last sample time is (frames − 1) / fps.
- STL is unitless. Keep `scale.json` beside it and import as millimetres, +Z up. A positive multiplier of 1 preserves physical size. The example makes a 1/20 copy. Only the first pose is saved.
- `formats.stl.reimport.physical` counts open boundary loops and touching or crossing shell pairs. Inward rays from up to 50,000 face centres estimate the minimum wall in mm. Null means no opposing hit. Thin details, nesting and self-intersections can escape detection. Open, overlapping or reversed surfaces can give false readings. These measurements do not certify printability.
- `{"goal":"glbpack","input":"$avatar","exchange":["vrm"],"vrm":{"name":"Example","authors":["Creator"],"licenseUrl":"https://vrm.dev/licenses/1.0/","bones":{"hips":"Pelvis"}}}` needs one connected skin with the [required VRM 1.0 joints](https://github.com/vrm-c/vrm-specification/blob/master/specification/VRMC_vrm-1.0/humanoid.md) and a prepared rest pose. Names match VRM roles or Artpipe's `upperarm.l` convention. Override with `bones`.
- `glbpack` restores `VRMC_vrm`, `VRMC_springBone` and `VRMC_materials_mtoon` after gltfpack, so a packed GLB from a VRM input keeps its expression, spring and toon data, including with meshopt. Matching is by unique node and material name, so pack VRM input with `keep_nodes` and `keep_materials`; a pack that loses a bound node fails instead of dropping the data. VRM export keeps the expressions `charlook` recorded and accepts VRM input. Check the reimport.
- Confirm the [VRM terms](https://github.com/vrm-c/vrm-specification/blob/master/specification/VRMC_vrm-1.0/meta.md) before supplying metadata. When `commercialUsage` is omitted, Artpipe validates against `personalNonProfit` and leaves the field absent in the file. VRM retains the underlying mesh and morph data, drops clips and cameras, and adds no facial bindings or springs. Reimport checks the GLB, metadata and bone map, without validating avatar behaviour.

## Limits of the default inspection

- **Static inspection only**: does not render pixels or invoke Blender's glTF importer; silhouette, shading, UV distortion, normals, and material appearance still require visual inspection.
- **Compressed/sparse data**: `KHR_draco_mesh_compression` and `EXT_meshopt_compression` primitives still enforce triangle budgets from accessor counts and `min`/`max` bounds, but skip raw vertex `NaN`, index-range, and edge-topology checks. Sparse `POSITION` overrides are not applied.
- **Textures**: embedded `image/ktx2`/DDS textures report byte size only; Pillow does not decode their dimensions or alpha.
- **Animation & topology**: `action_readiness` verifies tracks, targets, skins and positive duration. Uncompressed triangle primitives of all sizes receive topology checks after welding position seams at six decimal places. The step records topology findings in `codes`. To reject open edges, set `"health":{"limits":{"open_edges":{"max":0}}}`. Use `allow_open:true` to suppress tear findings for intentional boundaries. The standalone Python `inspect_glb` function still enforces its quality checks unless called with `check_quality=False`. Coincident-face checks do not detect every geometric intersection.

## Related tools

- [Character rigs and motion](rig.md) covers UniRig, skeleton templates and Blender.
- [LOD](../../../tools/artpipe/capabilities/lod/README.md) compares static levels of detail. [Collision](../../../tools/artpipe/capabilities/collision/README.md) fits hulls and primitives.
- [Web delivery](../WEBFORMATS.md) covers packed meshes and textures.
