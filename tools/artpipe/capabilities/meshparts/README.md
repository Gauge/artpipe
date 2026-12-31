# meshparts

Build named surfaces with independent materials or edit individual meshes in a GLB.

Use glTF local xyz metres (+Y up), counterclockwise triangle or convex quad faces indexing vertices from zero, and optional per-vertex uv (top left origin). Alternatively loft open elliptical rings [x,y,z,rx,rz] bottom to top with sides (default 32). Each new name gets a node, mesh and material. color is sRGB #RRGGBB.
Supply regions such as {"MOUTH":[4,5,6]} for overlapping vertex masks. Read _REGION_MOUTH on the primitive after binding, since exporters can reorder vertices. parts.json indexes materials, region vertices and stream hashes.
With input, only listed meshes change. Try parts={"Band":{"scale":[1.1,1,1.1],"pivot":[0,0.1,0],"radius":0.35}} for smooth falloff to the radius in local metres. Omit radius for uniform influence. Recolour with color alone.
For a GLB swap set donor and parts={"Hair":{"from_node":"Braid"}}. This copies rest positions, triangle indices, first UV set and region masks in mesh-local space. It ignores donor node transforms, materials, weights and morphs.
Providing geometry again replaces that surface in place. Skin weights come from the closest old vertex in the same rest frame. Split pieces at moving joints. Use charfit to bind new garments.
Edit one dense, unique triangle primitive per named node before compression or morphing. Replacement retains the material, discards previous attributes and needs fresh UVs for textures. Old binary data stays in the file to preserve unchanged streams.

## Example brief

```json
{"goal": "meshparts", "parts": {"Band": {"rings": [[0, 0, 0, 0.3, 0.2], [0, 0.2, 0, 0.26, 0.18]], "color": "#C06628"}}}
```

## Options

See `./art describe meshparts --full` for the full contract.

| Field | Accepts | Default or requirement | Notes |
| --- | --- | --- | --- |
| `input` | `glb` | Optional | Optional existing static or skinned GLB with unique node names. |
| `donor` | `glb` | Optional | Copy geometry from named nodes in a second GLB in matching mesh-local coordinates. |
| `geometry` | `json` | Optional | External parts mapping for large vertex sets. Inline parts override fields by name. |
| `parts` | `object` | `{}` | Node name to vertices and faces or rings, optional uv, regions, color, scale, pivot and radius. |

## Outputs

Primary file `parts.glb` via `python`.

| File | Type | Bundle eligible |
| --- | --- | --- |
| `parts.glb` | `glb` | Yes |
| `parts.json` | `json` | Yes |

## Requirements

| Requirement | Value |
| --- | --- |
| Packages | `numpy`, `scipy`, `PIL` |

## Resource estimates

| VRAM (MiB) | RAM (MiB) | Disk (MiB) | Seconds |
| --- | --- | --- | --- |
| 0 | Unknown | Unknown | Unknown |

## Review

Check region borders, seam continuity, transferred weights and fit from all directions.

Use `./art describe meshparts --full` for integrity overrides.
