---
audience: caller
covers: [tools/artpipe/glbcheck*.py]
verified: 573d3c586
---
# glbcheck: validate a binary glTF model
Read when: checking a model or an exchange export before delivery

```sh
./art make glbcheck '{"input":"input/prop.glb","max_triangles":16000,"require_animation":false}'
```

Provide a self-contained `.glb` file or a step reference. `./art describe glbcheck --full` lists the limits. `max_triangles` checks the larger of raw and instanced counts. The step writes `glbcheck.json`, including diagnostics on failure, and does not provide an asset to bundle.

Check the codes, sizes, counts and warnings. Invalid containers, out-of-range indices, external resources, undecodable textures, non-finite values, node cycles and missing usable triangles can fail. Warnings identify visual risks such as reversed normals, collapsed texture coordinates, distorted rest skins, inert clips and joint jumps. The report can pass a model with the wrong pose or scale for your project. Compare bounds and inspect the asset.

Set `require_skin: true` for connected active skin joints, dense joint and weight attributes and normalized weights. Combine it with `require_animation: true` to require usable animation on skin joints. Decompress and expand sparse attributes before using these checks.

## Exchange and physical dimensions

```json
{"goal":"glbpack","input":"$mesh","exchange":["usd","usdz","abc","fbx","stl"],"stl_scale":0.05}
```

Exchange uses the original GLB alongside `packed.glb`. Decompress the source before using Blender exchange formats. Keep the USD model folder and textures together. Use `glbcheck` with a `compare` file or a step output such as `@pack/usd/model.usd` to repeat the comparison. Omit `stl_scale` for other formats. Read `exchange.json` or `exchange` in `glbcheck.json`. Bounds use right-handed, +Y-up metres after requested scaling. Compare dimensions, clip durations, missing names, materials and images. Signed ranges cannot detect every flip. Blender motion comparison samples the first clip. Alembic bakes deformation and drops shaders. USD, USDZ or FBX can change materials and skins. Inspect playback and texture fidelity. For a geometry sequence, `./art describe vat --full` covers its cache formats and timestamp check.

STL saves the first pose as a unitless mesh. Keep `scale.json`, import as millimetres with +Z up, and use `stl_scale: 1` to preserve physical size. The example makes a 1/20 copy. `formats.stl.reimport.physical` reports open boundary loops, touching or crossing shell pairs and sampled wall thickness. A null thickness means no opposing ray hit. Open or intersecting surfaces and fine detail can mislead the sampling. Review the model rather than relying on these measurements to certify printability.

For VRM 1.0, supply a prepared rest pose with one connected skin and the [required humanoid joints](https://github.com/vrm-c/vrm-specification/blob/master/specification/VRMC_vrm-1.0/humanoid.md). Set `vrm.name`, `vrm.authors` and `vrm.licenseUrl` to approved metadata. Override bone names with `vrm.bones`. When `commercialUsage` is omitted, validation uses `personalNonProfit` and export omits the field. Check the [metadata terms](https://github.com/vrm-c/vrm-specification/blob/master/specification/VRMC_vrm-1.0/meta.md). VRM export retains mesh and morphs, drops clips and cameras and adds no expressions or springs. Packing an existing VRM uses unique node and material names to restore expressions, springs and toon materials. Enable `keep_nodes` and `keep_materials` and inspect the reimport. A lost bound node fails the pack.

## Limits of the default inspection

A GLB check reads structure without rendering. Compressed geometry can count toward budgets without raw index and topology checks. Sparse position overrides are not applied. Embedded KTX2 or DDS textures are counted by bytes without image decoding. Expect topology codes after welding coincident positions. `MESH_OPEN` can describe an intentional boundary; `MESH_TORN` flags holes. Use `allow_open: true` for intentional edges and a health limit of `open_edges.max: 0` to forbid them. The separate exchange comparison can need Blender. Compare simplified static versions with [lod](../../../tools/artpipe/capabilities/lod/README.md). Use [several views](dirsprite.md) and [delivery checks](../WEBFORMATS.md) before sharing.
