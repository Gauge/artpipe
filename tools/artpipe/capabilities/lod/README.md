# lod

Build aligned static GLB levels of detail and compare their UVs and silhouettes.

Supply a static binary glTF (`.glb`) or use `meshprep` for a grounded, baked source. Ratios decrease and switch distances increase from the original at zero, measured from pivot to camera in metres. Small loose parts can prevent the reduction reaching its ratio. Read `lod.json` for actual counts, movement, bounds and texture-coordinate coverage.

Use `require_uv`, `max_flat_uv` or `min_iou` for explicit gates. For leaf cards set `preserve_materials` to uniquely named materials. The silhouette check uses geometry and ignores texture transparency. Compare all levels at their switch distances.

## Review

Check collider fit, seams and silhouette changes at the specified switches.

Run `./art describe lod --full` for fields, defaults, outputs and requirements.

## Known issues

- Far levels of detail can introduce shading marks or UV distortion even when triangle reduction is moderate; inspect each LOD.
