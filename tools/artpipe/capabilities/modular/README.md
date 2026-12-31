# modular

Build one named, grid-aligned GLB at a time and carry a kit index between runs.

Use metres and +Y up. The default pivot is the left-front floor corner. Match the named anchors and the snap grid. Stairs climb toward +Z. Door leaves can occupy a doorway. Exclude them when clearance matters. Slopes, gables, hulls and sheets do not provide box colliders.

Carry forward the latest `kit` index, for example `@wall/module.json`, and set `piece` to replace a named part. Keep the source runs so their references and hashes still resolve. Material selection uses node name, role, then surface. If you use a decal on a sheet, match its dimensions to `texels_per_meter`.

Use [the complete modular job](../../../../workflows/artpipe/modular.json) and check `module.json` for anchors, material assignments and sizes before mounting pieces together.

## Review

Check snap planes, openings, UV seams, material IDs, hull silhouettes and card or sheet visibility at scale.

Run `./art describe modular --full` for fields, defaults, outputs and requirements.
