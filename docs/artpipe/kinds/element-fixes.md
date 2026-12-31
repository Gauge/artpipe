---
audience: caller
covers: [tools/artpipe/element_transform.py, tools/artpipe/hand_repair.py, tools/artpipe/hand_check.py, tools/artpipe/regions.py]
verified: 7752c897f
---
# One element fixed, the rest untouched
Read when: repairing a hand, moving an element or matching its colour

Use a source-sized mask for exact protection outside the selection. Compare every edit against the source and inspect its edge; local redraws can leave hand flaws behind. For several interchangeable variants of one region, see [region_variant](../../../tools/artpipe/capabilities/region_variant/README.md).

- **Local crop (`crop_context`):** On `edit` (Klein or `qwenedit`) and `repair` (`inpaint` or `img2img`), `"crop_context": 0.5` crops the mask box plus that fraction of its larger side on every side, regenerates at about 1 MP and pastes through the mask (masked Klein `edit` defaults to `0.25`; on `edit`, `"crop_context": null` turns cropping off). `crop.json` records the box, model size, outside-mask spill (`leak`) and `paste_check`. Blend edges inward without growing the mask using `"feather": 8` (smoothstep) or `"ramp": 16` (linear). With `references`, set `"reference_crops": "same"` or a per-reference list (`"same"`, `[x0, y0, x1, y1]`, or `{"mask"|"box"|"element": ..., "scale": "canvas"|"element"}`) so references match the cropped element. Optional `"max_leak": 0.15` rejects spill outside the mask, and `"check_paste": true` rejects seams, backdrop holes or foreign content.
- **Z-Image and ControlNet (`engine: "zimage"`):** On `repair` (`inpaint` or `img2img`), runs Z-Image Turbo with Fun ControlNet Union 2.1 (Apache-2.0). Set `denoise: 1.0` for a full redraw. Optional `"control_type": "canny"|"depth"|"gray"` preserves edges, depth or shading (`control_strength` default `1`); `"control": "pose.png"` (or `control_type: "pose"` with `hand_repair`) supplies a pose guide. SDXL `repair` also accepts `control` for pose.
- **Hand repair (`hand_repair`):** On `edit` (Klein or `qwenedit`) and SDXL or Z-Image `repair` with a hand `mask`, `"hand_repair": true` (or an options object; see `./art describe edit`) crops around the hand, builds a 21-point hand pose guide (`side`, `shape`, `palms` or `keypoints`), retries across `tries` or `seeds`, and stops at the first take passing `tools/artpipe/hand_check.py`. That CPU check uses MediaPipe Hands (Apache-2.0, `models/mediapipe/hand_landmarker.task`) plus medial-axis digit and sliver checks; `limits` in `hand_repair` overrides its thresholds. Drawn hand outlines (`hand_outline`) are advisory unless `outline_blocks: true`. Results are logged in `hand_repair.json`. Run standalone with `python tools/artpipe/hand_check.py IMAGE [--pose POSE.json]`.
- **Element moves (`transform` on `edit`, CPU, no prompt):** A list of named moves using `mask` (from input) or `from` plus `from_mask` (from another image), positioned via `box` or `scale`, `offset` and `anchor`, plus `mirror`, `rotate` and `blend` (`alpha` or `poisson`). Vacated pixels use `fill` (`telea` default, or `none`). `seam.png` marks a `seam_width`-pixel band (default `6`) around moved areas for a follow-up `repair` (`"mask": "@ID/seam"`, low `denoise`).
- **Colour matching (`recolor`):** Use `"match": {"image": ..., "mask": ...}` in a `recolor` entry to copy CIELAB mean and spread from a reference element onto the selection.

```json
{"steps":[
  {"id":"bow","kind":"edit","engine":"qwenedit","input":"input/back.png","mask":"input/bow_mask.png","crop_context":0.5,"seed":17,
   "prompt":"Add a large light blue satin ribbon bow at the centre of the waist. Keep everything else exactly the same."},
  {"id":"legs","kind":"edit","input":"@bow","seed":17,"transform":[{"name":"lower_body","mask":"input/below_waist.png","scale":[1,1.019],"anchor":[416,470]}]},
  {"id":"blend","kind":"repair","mode":"inpaint","engine":"zimage","steps":9,"sampler":"euler","scheduler":"normal","input":"@legs","mask":"@legs/seam","denoise":0.35,"crop_context":0.1,"seed":17,"prompt":"ball gown skirt and legs"}
]}
```
