# splatgen

Turn one picture of an object into a Gaussian splat you can view from all sides.

Supply one picture showing the whole object. Inspect the inferred sides in `preview.webp`. `object.ply` holds Gaussian splats for display. Choose [mesh](../../../../docs/artpipe/kinds/mesh.md) for surface editing, rigging or lighting. Splat output uses Y down. Set `"up":"-y"` in [splat](../splat/README.md) when packaging with a collision proxy.

Use doctor for job fit. Near-black outlines can be lifted for model input and recoloured afterward. Read `lifted` in `splatgen.json` and check dark silhouettes in the result.

## Review

Look at preview.webp from all sides, the back most of all: it is a guess.

Run `./art describe splatgen --full` for fields, defaults, outputs and requirements.
