# fracture

Cut closed props into seeded Voronoi fragments and bake rigid GLB motion.

Use a closed static binary glTF (`.glb`) in metres. Install tools with `./art setup --tools fracture` on supported Linux. Repair openings with [meshfix](../meshfix/README.md). Its `solid: true` path can discard non-colour material maps, so preserve the source.

Each solid breaks separately. Amber marks cut faces and `fracture.json` lists their zero-based triangle indices. Preview the rest pose and compare volume and surface error before playback. The rigid motion is ballistic and has no collision response. Inspect overlaps and thin fragments.

## Review

Inspect interior labels and the rest frame before playing the GLB at fps. Check thin slivers and intersecting pieces.

Run `./art describe fracture --full` for fields, defaults, outputs and requirements.
