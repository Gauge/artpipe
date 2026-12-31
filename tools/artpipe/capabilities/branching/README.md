# branching

Grow trees, conifers, bushes and guided vines with full or bare crowns, separate branches, replaceable foliage and distant masks.

Use metres and +Y up. Pick a shape. Trees and bushes get a closed crown of clusters that differ in size, turn and tone, conifers get tiers of needle fronds. Ask for a bare or thin plant with leaves, and for a lighter one with max_triangles (a full plant has about 8,000 to 12,000). Own targets each grow a bent shoot from the nearest existing joint. Wind pivots and parent IDs in plant.json reference GLB nodes by name. Leaf clusters inherit their shoot and are vertex coloured. Branches intersect at pivots and remain separate solids. distance.png shows +Z and +X orthographic silhouettes at distance_px per view. IoU compares direct rasterization with a 4× coverage reference at half coverage. Set min_iou to gate the weaker view. Pass the GLB to impostor for view baking.
Use foliage to replace solid clusters with two crossed cards per tip. Each card is twice leaf_radius high with the source aspect ratio. Alpha cuts at 0.5. Keep the same seed and shape settings and swap just that input on one plant. Branch geometry and pivots stay fixed. The plant origin is [0,0,0] even for an offset guide.
Bark UVs repeat along each shoot and around its base circumference. Taper increases density near the tip. plant.json lists material IDs and card density. Use lod with preserve_materials:["foliage"] for card plants, then impostor for distant views. Use foliage as a standalone kind for a grass clump with its own distant quad.
Use kit and piece for a mixed index of plants and modular pieces. The snap grid applies to the origin, leaving the canopy unconstrained. Replace a piece by retaining its name and passing the latest kit index.

## Example brief

```json
{"goal": "branching", "shape": "tree", "height": 5, "spread": 1.8}
```

## Options

See `./art describe branching --full` for the full contract.

| Field | Accepts | Default or requirement | Notes |
| --- | --- | --- | --- |
| `foliage` | `image` | Optional | Straight RGBA sprig, rooted at bottom centre. Replaces solid clusters with crossed, alpha-masked cards. |
| `bark` | `image` | Optional | Optional repeating sRGB branch albedo. |
| `kit` | `meshinfo` | Optional | Previous module.json or plant.json. Keep sibling pieces by reference. |
| `shape` | `str` · `"tree"`, `"conifer"`, `"bush"` | `null` | Unset: a bush up to 1.5 m and a tree above. A bush branches at the ground. |
| `leaves` | `num` · 0 to 1 | `1` | Share of the twigs that carry leaves. 0 gives a bare dead tree, 0.3 a sparse one. |
| `max_triangles` | `int` · at least 1 | `null` | Triangle budget. Leaves, sides and then clusters are thinned out to keep it, and the fewer clusters grow to close the crown. |
| `height` | `num` · above 0 | `3` | Height of the plant in metres. |
| `spread` | `num` · above 0 | `1` | Horizontal crown radius or vine spread. |
| `radius` | `num` · above 0 | `null` | Stem radius above the foot. Unset: 2.7 % of the plant's size, 1.8 % for a bush. |
| `guide` | `list` | `null` | Ordered stem points [x,y,z] in metres, replacing height. |
| `targets` | `list` | `null` | Attraction points [x,y,z], replacing generated points. |
| `count` | `int` · at least 1 | `null` | Number of leaf clusters or twig ends. Unset: 90 for a tree or conifer, 70 for a bush, 24 along a guide. |
| `leaf_radius` | `num` · above 0 | `null` | Mean size of a leaf cluster. Unset: large enough for the count to close the crown. |
| `sides` | `int` · at least 3 | `7` |  |
| `distance_px` | `int` · at least 4 | `64` |  |
| `min_iou` | `num` · 0 to 1 | `null` |  |
| `texels_per_meter` | `num` · above 0 | `null` | Nominal bark density at the base of each segment, in pixels per metre. Defaults to the kit density or 512. |
| `grid` | `num` · above 0 | `null` | Shared pivot grid in metres, inherited or 0.001. Branch tips remain unconstrained. |
| `piece` | `str` | `null` | Kit entry name, default plant. Explicitly repeat it to replace this plant. |

## Outputs

Primary file `plant.glb` via `python`.

| File | Type | Bundle eligible |
| --- | --- | --- |
| `plant.glb` | `glb` | Yes |
| `plant.json` | `meshinfo` | Yes |
| `distance.png` | `image` | Yes |

## Checks

| Check | Requirement |
| --- | --- |
| `connected` | Structural |
| `silhouette_iou` | >= `min_iou` |
| `triangles` | <= `max_triangles` |

## Requirements

| Requirement | Value |
| --- | --- |
| Packages | `numpy`, `trimesh`, `PIL`, `scipy` |
| Solid | Yes |

## Resource estimates

| VRAM (MiB) | RAM (MiB) | Disk (MiB) | Seconds |
| --- | --- | --- | --- |
| 0 | Unknown | Unknown | Unknown |

## Review

Inspect distal leaves and thin shoots at the intended pixel size. Check that guides have no doubled-back sections.

Use `./art describe branching --full` for integrity overrides.
