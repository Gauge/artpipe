---
audience: caller
covers: [tools/artpipe/element_transform.py, tools/artpipe/hand_repair.py, tools/artpipe/hand_check.py, tools/artpipe/regions.py]
verified: 4f35f1ff4
---
# One element fixed, the rest untouched
Read when: repairing a hand, moving an element or matching its colour

Use a source-sized mask when you need exact protection outside the selection. Compare the edit against the source and review its edge. Local redraws can leave hand flaws in place. To create several interchangeable versions of a region, see [region_variant](../../../tools/artpipe/capabilities/region_variant/README.md).

- `"crop_context":0.5` on `edit` (Klein or `engine=qwenedit`) and on `repair` with `mode=inpaint` or `img2img`: crop the mask's bounding box plus that fraction of its larger side on every side, generate the crop anew at about 1 MP and paste it back through the mask. A masked `edit` of Klein runs at 0.25 unless the step says otherwise. `crop.json` records the box, model size, outside-mask spill (`leak`) and final-pixel `paste_check`. Add `"feather":8` (smoothstep inward) or `"ramp":16` (linear inward) to blend the paste edge; the mask never grows. With `references`, add `"reference_crops":"same"` or a per-reference list (`["same", [x0,y0,x1,y1]]` or `{"mask":..., "scale":"canvas"|"element"}`, with `box` or a named `element` in place of `mask`) so each reference is cut to the matching element at the same scale instead of passing a full-body reference into a local crop. Optional `"max_leak":0.15` rejects results whose new content spills outside the mask, and `"check_paste":true` rejects pasted seams, backdrop holes or foreign miniature content.
- `"engine":"zimage"` on `repair` (`inpaint` or `img2img`): Z-Image Turbo with the Fun ControlNet Union 2.1 inpaint channels (Apache-2.0). Use `denoise` 1.0 to redraw. Optional `"control_type":"canny"`, `"depth"` or `"gray"` keeps the source's edges, depth or shading, with `control_strength` (default 1). `"control":"pose.png"` (or `"control_type":"pose"` with `hand_repair`) uses a pose guide instead. SDXL `repair` also takes `control` with the pose ControlNet.
- `"hand_repair":true` (or an options object; `./art describe edit` lists them) on `edit` (Klein or `engine=qwenedit`) and on SDXL or Z-Image `repair` with a hand `mask`: crops around the mask, draws a target 21-point hand pose guide (`side`, `shape`, `palms`, or `keypoints`), redraws with it across `tries` or `seeds`, pastes each try back through the mask, and stops at the first one `tools/artpipe/hand_check.py` passes. The check runs on CPU: MediaPipe Hands (Apache-2.0, `models/mediapipe/hand_landmarker.task`) for finger count, lengths and spacing, plus a medial-axis digit and ghost-sliver count; limits are `hand_anatomy` in `workflows/artpipe/refset/acceptance.json`. A dark drawn outline around the hand (`hand_outline`) is reported under `advisory` and fails only with `outline_blocks: true`, since cel styles draw one. `hand_repair.json` records every try. `python tools/artpipe/hand_check.py IMAGE [--pose POSE.json]` checks an image alone.
- `transform` on `edit` (CPU, no prompt): a list of named moves. Each takes `mask` (the element in the input) or `from` plus `from_mask` (the element in another image), then `box` (fit its bounding box there) or `scale`, `offset` and `anchor`, plus `mirror`, `rotate` and `blend` (`alpha` or `poisson`). Vacated pixels are filled (`fill`: `telea` or `none`). `seam.png` marks a band `seam_width` pixels wide (default 6) around everything that moved, so a chained `repair` with `"mask":"@ID/seam"` and a low `denoise` can blend the joins.
- A `recolor` entry can take `"match":{"image":...,"mask":...}` instead of a colour. It copies the CIELAB mean and spread of that element (for example the same shoe in another view) onto the selected pixels.

```json
{"steps":[
  {"id":"bow","kind":"edit","engine":"qwenedit","input":"input/back.png","mask":"input/bow_mask.png","crop_context":0.5,"seed":17,
   "prompt":"Add a large light blue satin ribbon bow at the centre of the waist. Keep everything else exactly the same."},
  {"id":"legs","kind":"edit","input":"@bow","seed":17,"transform":[{"name":"lower_body","mask":"input/below_waist.png","scale":[1,1.019],"anchor":[416,470]}]},
  {"id":"blend","kind":"repair","mode":"inpaint","engine":"zimage","steps":9,"sampler":"euler","scheduler":"normal","input":"@legs","mask":"@legs/seam","denoise":0.35,"crop_context":0.1,"seed":17,"prompt":"ball gown skirt and legs"}
]}
```
