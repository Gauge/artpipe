# glbpack

Pack a GLB and optionally export and reimport models or motion caches.

Supply a self-contained binary glTF file (`.glb`). Inspect `packed.glb` in a loader supporting the extensions listed in its report. Keep an uncompressed copy for editing region masks. For an existing VRM avatar, enable `keep_nodes` and `keep_materials` so unique names can restore its avatar bindings.

Set `exchange` to export from the original model. Keep the USD model beside its textures. Keep `scale.json` with STL and import as millimetres. Only the first STL pose is saved. For VRM 1.0 supply an already skinned humanoid at rest and approved author and licence metadata. Read `exchange.json` and [the delivery checks](../../../../docs/artpipe/kinds/glbcheck.md#exchange-and-physical-dimensions).

## Review

Inspect silhouette, UV seams, shading normals and animation playback in a loader supporting KHR_mesh_quantization and EXT_meshopt_compression.

Run `./art describe glbpack --full` for fields, defaults, outputs and requirements.

## Known issues

- STL wall-thickness estimates are unreliable where multiple shells overlap.
- Optional gltfpack compression omits custom region masks; keep the uncompressed GLB for further editing.
- VRM export defaults to personal non-profit metadata when commercialUsage is omitted and adds no facial or spring bindings of its own.
