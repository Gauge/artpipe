---
audience: caller
covers: [tools/artpipe/workbench/separate.py, tools/artpipe/workbench/complete.py, tools/artpipe/workbench_jobs.py]
verified: unverified
---
# Review names and open rims

Read when: naming split parts by clicks or joining paired open rims.

Use `separate3d` in `propose` mode with a static GLB. Supply `parts` as names, or leave it out to get a numbered sheet and original images in `data/views/`. The coordinates in `data/views.json` use zero-based view numbers and pixels from the upper-left corner of each original image.

To identify a part by clicks, supply a row such as `{"name":"handle","points":[[0,580,412],[6,391,403]]}`. A row with only points gets a numbered part name. Add `words` to the row to also search for phrases. Use the same model and camera list when reusing points.

Read `found_in_views` in `proposal.json` and `parts.json`. A name needs visibly supporting masks from at least two different base views. A cut can still export files while its verdict is `not checked`. Use `answers` to resolve numbered questions and `changes` to correct numbered patches. Surface unseen in every view takes the nearest observed part's name. `inferred_triangles.npz` records its source triangle indices by part.

Use `complete3d` in `propose` mode to number open rims. When two already-open rims bound a gap on the same part, supply one entry such as `{"4":{"way":"bridge","with":5}}` in `holes` for `fill`. The bridge preserves both rims and continues their surrounding shape and material. Review `holes.json`, `holes.png`, and the result from both sides. The inferred surface still needs visual review.
