---
audience: dev
covers: [tools/artpipe/visual.py, tools/artpipe/choice.py, tools/artpipe/upscale.py, tools/artpipe/refine.py, tools/artpipe/flow.py, tools/artpipe/capabilities/finish/, tools/artpipe/steer.py, tools/artpipe/multi_route.py, tools/artpipe/zimage_repair.py, tools/artpipe/pixel_edits.py, tools/artpipe/edit_drafts.py, tools/artpipe/edit_recipe.py, tools/artpipe/pose_edits.py, tools/artpipe/image_inspect.py, tools/artpipe/inspect_checks.py, tools/artpipe/drawing_defaults.py, tools/artpipe/edit_memory.py, tools/artpipe/edit_unnamed.py, tools/artpipe/extend_blend.py, tools/artpipe/extend_layer.py, tools/artpipe/finer_skin.py, tools/artpipe/finishing.py, tools/artpipe/gapfill.py, tools/artpipe/hidden_drafts.py, tools/artpipe/own_model.py, tools/artpipe/paint_join.py, tools/artpipe/removal_*.py, tools/artpipe/repair_families.py, tools/artpipe/whole_edit.py]
verified: 5cb620e86
---
# Image generation and editing
Read when: changing image generation, masked editing, portrait repair, refinement or enlargement.

- `visual.py` builds generation graphs and submits them through the runtime. `choice.py` exposes model choices. The caller chooses an engine for a picture from words. Klein is the default for changing pictures. FLUX.3 is a named choice where the route offers it, with commercial use of results limited to annual revenue below $5 million.
- `steer.py` expands briefs. `flow.py` records picture stages and supports `./art next` and `./art saw`. `repaint.py` handles masked repaint and extension. `edit_recipe.py`, `edit_drafts.py`, `whole_edit.py` and `removal_*.py` prepare editing and removal requests.
- `refine.py` handles tiled refinement. `upscale.py` provides enlargement engines. `inspect_checks.py` adds measured findings. See [vision review](vision-review.md) for model-based observations.

- Anima (`engine=anime`) requires non-commercial, non-production use. <!-- policy -->
